"""Ground-truth evaluation sets on the patch grid (OFFLINE: uses OpenCV for rasterisation).

Ground truth comes from the City of Vienna's cadastral base map (FMZK, open data, CC BY 4.0):
polygons of swimming pools, water bodies, sport fields, tram tracks. They are rasterised onto the
16 px patch grid with 8x supersampling; each patch gets the fraction of its area covered by the
category:

* ``fraction >= pos_thr``                -> positive (``1``)
* ``fraction <  neg_thr``                -> negative (``0``)
* in between (object boundary)           -> ignored (``-1``): neither a clear hit nor a clear miss

The FMZK covers the whole city exhaustively, so every patch in the area is labelled (completeness).
Known noise: the map and the orthophoto differ in date, and some mapped objects are hidden (indoor pools
are filtered by a building-overlap test in the builder).

The area is split geographically into **train** (west) and **test** (east) with a gutter between them,
so quality is always measured on a place the labels/seeds were not taken from.

Categories and areas come from ``configs/eval/<name>.yaml`` (:func:`load_eval_config`); every area is
its own :class:`EvalSet` in ``<data>/eval/<area>/``. Its **completeness mask** marks the patches the
labels are exhaustive for (inside the area *and* on extracted tiles, i.e. inside the city boundary);
outside it every label is ``-1`` and train/test exclude it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import yaml
from pydantic import BaseModel

from satfinder.config import PATCH_SIZE, REPO_ROOT, BBox, data_dir
from satfinder.imagery.geo import lonlat_to_global_px

Ring = Sequence[tuple[float, float]]  # (lon, lat)
Polygon = Sequence[Ring]  # exterior ring first, then holes
SUPERSAMPLE = 8
POS_THR, NEG_THR = 0.3, 0.05


@dataclass(frozen=True)
class PatchGrid:
    """A rectangle of global patches: columns ``px0 .. px0+w-1``, rows ``py0 .. py0+h-1``."""

    px0: int
    py0: int
    w: int
    h: int
    zoom: int = 18

    def flat(self, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
        return ys * self.w + xs


def _ring_xy(ring: Ring, grid: PatchGrid) -> np.ndarray:
    """Ring -> ``(n, 2)`` float coordinates in patch units relative to the grid origin."""
    out = np.empty((len(ring), 2))
    for i, (lon, lat) in enumerate(ring):
        gx, gy = lonlat_to_global_px(lon, lat, grid.zoom)
        out[i] = (gx / PATCH_SIZE - grid.px0, gy / PATCH_SIZE - grid.py0)
    return out


def _clip_area(xy: np.ndarray, x0: float, x1: float, y0: float, y1: float) -> float:
    """Area of polygon ``xy`` inside the rectangle (Sutherland-Hodgman clip + shoelace)."""
    pts = xy
    for axis, bound, keep_greater in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        if len(pts) == 0:
            return 0.0
        nxt = np.roll(pts, -1, axis=0)
        d_cur = (pts[:, axis] - bound) * (1 if keep_greater else -1)
        d_nxt = (nxt[:, axis] - bound) * (1 if keep_greater else -1)
        out: list[np.ndarray] = []
        for i in range(len(pts)):
            if d_cur[i] >= 0:
                out.append(pts[i])
            if (d_cur[i] >= 0) != (d_nxt[i] >= 0):
                t = d_cur[i] / (d_cur[i] - d_nxt[i])
                out.append(pts[i] + t * (nxt[i] - pts[i]))
        pts = np.asarray(out)
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


EXACT_MAX_CELLS = 400  # polygons touching more patches than this use the supersampled raster


def polygon_fraction(
    poly: Polygon, grid: PatchGrid, supersample: int = SUPERSAMPLE
) -> tuple[int, int, np.ndarray]:
    """Per-patch coverage of one polygon -> ``(x0, y0, window)`` where ``window[j, i]`` is the covered
    fraction of patch ``(x0 + i, y0 + j)`` (grid coordinates; the window is clipped to the grid).

    Small polygons (the common case for pools) are clipped exactly against each patch; large ones
    (water bodies, parks) use an 8x supersampled raster whose boundary error is negligible relative
    to their size."""
    ring = _ring_xy(poly[0], grid)
    x0 = max(int(np.floor(ring[:, 0].min())), 0)
    y0 = max(int(np.floor(ring[:, 1].min())), 0)
    x1 = min(int(np.ceil(ring[:, 0].max())), grid.w)
    y1 = min(int(np.ceil(ring[:, 1].max())), grid.h)
    if x1 <= x0 or y1 <= y0:
        return 0, 0, np.zeros((0, 0), np.float32)
    h, w = y1 - y0, x1 - x0
    holes = [_ring_xy(r, grid) for r in poly[1:]]
    if h * w <= EXACT_MAX_CELLS:
        win = np.zeros((h, w), np.float32)
        for j in range(h):
            for i in range(w):
                bx0, by0 = x0 + i, y0 + j
                a = _clip_area(ring, bx0, bx0 + 1, by0, by0 + 1) - sum(
                    _clip_area(hl, bx0, bx0 + 1, by0, by0 + 1) for hl in holes
                )
                win[j, i] = max(a, 0.0)
        return x0, y0, np.clip(win, 0, 1)
    s = supersample

    def canvas(xy: np.ndarray, value: int, img: np.ndarray) -> None:
        pts = np.round((xy - np.array([x0, y0])) * s).astype(np.int32)
        cv2.fillPoly(img, [pts], value)

    incl = np.zeros((h * s, w * s), np.uint8)
    canvas(ring, 1, incl)
    edge = np.zeros_like(incl)
    cv2.polylines(edge, [np.round((ring - np.array([x0, y0])) * s).astype(np.int32)], True, 1, 1)
    excl = incl & (1 - edge)  # the mean of incl and excl is unbiased to first order
    for hl in holes:
        canvas(hl, 0, incl)
        canvas(hl, 0, excl)

    def frac(m):
        return m.reshape(h, s, w, s).mean(axis=(1, 3))

    return x0, y0, (0.5 * (frac(incl) + frac(excl))).astype(np.float32)


def rasterize_fraction(polygons: Sequence[Polygon], grid: PatchGrid) -> np.ndarray:
    """Fraction ``(h, w)`` of each patch covered by the polygons (overlaps are summed, capped at 1)."""
    out = np.zeros((grid.h, grid.w), np.float32)
    for poly in polygons:
        x0, y0, win = polygon_fraction(poly, grid)
        if win.size:
            out[y0 : y0 + win.shape[0], x0 : x0 + win.shape[1]] += win
    return np.minimum(out, 1.0)


def object_patches(poly: Polygon, grid: PatchGrid, min_fraction: float = 0.2) -> np.ndarray:
    """Flat grid indices of the patches covered >= ``min_fraction`` by one polygon (the object's patches).
    Objects too small for any patch to reach the fraction keep their best patch if it is >= 0.1."""
    x0, y0, win = polygon_fraction(poly, grid)
    if win.size == 0:
        return np.zeros(0, np.int64)
    ys, xs = np.nonzero(win >= min_fraction)
    if len(ys) == 0:
        if win.max() < 0.1:
            return np.zeros(0, np.int64)
        j, i = np.unravel_index(int(win.argmax()), win.shape)
        ys, xs = np.array([j]), np.array([i])
    return grid.flat(ys + y0, xs + x0)


def labels_from_fraction(
    fraction: np.ndarray, pos_thr: float = POS_THR, neg_thr: float = NEG_THR
) -> np.ndarray:
    lab = np.full(fraction.shape, -1, np.int8)
    lab[fraction >= pos_thr] = 1
    lab[fraction < neg_thr] = 0
    return lab


def geographic_split(
    grid: PatchGrid, test_fraction: float = 0.4, gutter: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """``(train, test)`` boolean ``(h, w)`` masks: west | gutter | east (the gutter belongs to neither)."""
    split = int(round(grid.w * (1 - test_fraction)))
    cols = np.arange(grid.w)
    train = np.broadcast_to(cols < split - gutter // 2, (grid.h, grid.w)).copy()
    test = np.broadcast_to(cols >= split + gutter // 2, (grid.h, grid.w)).copy()
    return train, test


EVAL_CONFIG_DIR = REPO_ROOT / "configs" / "eval"


class CategorySpec(BaseModel):
    layer: str  # FMZK WFS layer
    classes: list[str]  # values of its ``LAYER`` attribute
    kind: Literal["object", "area"] = "object"
    drop_indoor: bool = False  # drop polygons mostly under building footprints (pools)
    evaluate: bool = True


class AreaSpec(BaseModel):
    bbox: BBox


class EvalConfig(BaseModel):
    source: Literal["fmzk"] = "fmzk"
    thresholds: dict[str, float] = {"positive": POS_THR, "negative": NEG_THR}
    split: dict[str, float] = {"test_fraction": 0.4, "gutter": 16}
    categories: dict[str, CategorySpec]
    areas: dict[str, AreaSpec]

    def evaluated(self) -> list[str]:
        return sorted(c for c, s in self.categories.items() if s.evaluate)


def load_eval_config(name: str = "vienna") -> EvalConfig:
    """Load ``configs/eval/<name>.yaml``."""
    path = EVAL_CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        known = sorted(p.stem for p in EVAL_CONFIG_DIR.glob("*.yaml"))
        raise FileNotFoundError(f"unknown eval config {name!r}; known: {known}")
    return EvalConfig.model_validate(yaml.safe_load(path.read_text()))


@dataclass
class EvalSet:
    grid: PatchGrid
    labels: dict[str, np.ndarray]  # category -> int8 (h, w) with 1 / 0 / -1
    objects: dict[str, list[np.ndarray]]  # category -> per-object flat grid indices
    train: np.ndarray
    test: np.ndarray
    complete: np.ndarray | None = (
        None  # (h, w) bool: labels are exhaustive here (None = everywhere)
    )
    kinds: dict[str, str] | None = None  # category -> "object" | "area" (None = all "object")

    @property
    def categories(self) -> list[str]:
        return sorted(self.labels)

    def kind(self, cat: str) -> str:
        return (self.kinds or {}).get(cat, "object")

    def validate(self) -> None:
        """Raise ``ValueError`` if the set is inconsistent: shapes, label values, train/test disjoint
        and inside the completeness mask, labels ``-1`` outside it, objects inside the grid and on
        positive-or-ignored patches."""
        g, shape = self.grid, (self.grid.h, self.grid.w)
        if g.w <= 0 or g.h <= 0:
            raise ValueError(f"empty grid {g}")
        complete = np.ones(shape, bool) if self.complete is None else self.complete
        for name, m in (("train", self.train), ("test", self.test), ("complete", complete)):
            if m.shape != shape or m.dtype != bool:
                raise ValueError(
                    f"{name} mask has shape {m.shape} / {m.dtype}, expected {shape} bool"
                )
        if (self.train & self.test).any():
            raise ValueError("train and test overlap")
        if ((self.train | self.test) & ~complete).any():
            raise ValueError("train/test extend beyond the completeness mask")
        if set(self.labels) != set(self.objects):
            raise ValueError("labels and objects name different categories")
        for c, lab in self.labels.items():
            if lab.shape != shape or not np.isin(lab, (-1, 0, 1)).all():
                raise ValueError(f"{c}: labels must be {shape} with values -1 / 0 / 1")
            if (lab[~complete] != -1).any():
                raise ValueError(f"{c}: labelled patches outside the completeness mask")
            flat = lab.ravel()
            for o in self.objects[c]:
                if len(o) == 0 or o.min() < 0 or o.max() >= g.w * g.h:
                    raise ValueError(f"{c}: object outside the grid or empty")
                if (flat[o] == 0).any():
                    raise ValueError(f"{c}: object covers patches labelled negative")
            if self.kind(c) not in ("object", "area"):
                raise ValueError(f"{c}: unknown kind {self.kind(c)!r}")

    def split_objects(self, cat: str, which: str) -> list[np.ndarray]:
        mask = (self.train if which == "train" else self.test).ravel()
        return [o for o in self.objects[cat] if mask[o].all() and len(o)]

    def save(self, path: Path) -> None:
        arrays: dict[str, np.ndarray] = {
            "grid": np.array(
                [self.grid.px0, self.grid.py0, self.grid.w, self.grid.h, self.grid.zoom]
            ),
            "train": self.train,
            "test": self.test,
            "categories": np.array(self.categories),
            "kinds": np.array([self.kind(c) for c in self.categories]),
        }
        if self.complete is not None:
            arrays["complete"] = self.complete
        for c in self.categories:
            arrays[f"labels_{c}"] = self.labels[c]
            arrays[f"obj_flat_{c}"] = (
                np.concatenate(self.objects[c]) if self.objects[c] else np.zeros(0, np.int64)
            )
            arrays[f"obj_len_{c}"] = np.array([len(o) for o in self.objects[c]], dtype=np.int64)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> EvalSet:
        z = np.load(path)
        g = [int(v) for v in z["grid"]]
        cats = [str(c) for c in z["categories"]]
        objects = {}
        for c in cats:
            flat, lens = z[f"obj_flat_{c}"], z[f"obj_len_{c}"]
            objects[c] = list(np.split(flat, np.cumsum(lens)[:-1])) if len(lens) else []
        es = cls(
            PatchGrid(*g),
            {c: z[f"labels_{c}"] for c in cats},
            objects,
            z["train"],
            z["test"],
            z.get("complete"),
            dict(zip(cats, (str(k) for k in z["kinds"]), strict=True)) if "kinds" in z else None,
        )
        es.validate()
        return es


def default_eval_path(name: str = "pilot") -> Path:
    return data_dir() / "eval" / name / "eval.npz"
