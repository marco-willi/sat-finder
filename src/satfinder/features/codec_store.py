"""A feature store whose blocks are stored compressed by a codec pipeline (ONLINE, numpy only).

Layout (next to the usual ``schema.json`` / ``blocks.jsonl``):
``codec.json`` + ``codec_state.npz`` (the fitted pipeline) and, per block, one ``<bx>_<by>.<name>.npy``
per payload array (``data`` [+ ``scale``]) plus the usual ``.invn.npy`` sidecar. The inverse norms are
those of the *decoded* vectors, so cosine search in the codec's search space is a plain dot product.

``block()`` decodes a whole block to float32 on demand; ``read_patches`` / ``gather`` decode only the
slice or rows they need. ``preload()`` keeps the *encoded* payloads in RAM (that is the memory saving).
Search (``block_dots``) scores the payload directly when the quantizer can fold its scale into the
query (fp16, int8 per dimension): no decode, ~9x faster than decode + dot on 2 cores.

Threshold scans (``unit_dots_above``) on a PCA codec are pruned *exactly*: PCA dimensions are sorted by
variance, so the first ``PREFIX`` dimensions carry most of each vector. With ``u`` the unit vector,
``u·w = u[:k]·w[:k] + u[k:]·w[k:]`` and ``|u[k:]·w[k:]| <= ||u[k:]||·||w[k:]||`` (Cauchy-Schwarz), so a
patch whose prefix score plus that bound stays below the threshold cannot reach it and is skipped;
only the rest is scored on all dimensions. ``||u[k:]||`` is cached per block.

Blocks at the city edge may be stored **cropped** to the rectangle of their valid tiles: the block
record then has ``"crop": [y0, y1, x0, x1]`` (local patch rows/cols) and the payload arrays cover only
that rectangle; everything outside reads as zeros (it is invalid anyway). The ``.invn`` sidecar stays
full-size.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from satfinder.features.codecs import CodecPipeline
from satfinder.features.store import DOT_CHUNK, FeatureStore, chunked_dots

PAYLOAD_SUFFIX = {"data": "", "scale": ".scale", "norm": ".norm"}
PREFIX = 64  # dimensions of the pruning pass (of 256 for pca256: ~76 % of the energy)
SCAN_CHUNK_BYTES = 1 << 19  # float32 rows per cast + matmul in a scan: 512 rows at 256-d (measured)
PRUNE_EPS = 1e-4  # slack for float rounding in the bound


class CodecStore(FeatureStore):
    def __init__(self, root: Path | str) -> None:
        super().__init__(root)
        self.codec = CodecPipeline.load(self.root)
        self.out_dtype = np.float32
        self._payload_cache: dict[tuple[int, int], dict[str, np.ndarray]] = {}
        self._rest_cache: dict[tuple[int, int], np.ndarray] = {}  # ||decode(x)[PREFIX:]|| per patch
        self.payload_names = list(self.codec.quantizer.payload_spec())

    # --- payloads -----------------------------------------------------------------------------------
    def _payload(self, b: tuple[int, int]) -> dict[str, np.ndarray]:
        if b not in self._payload_cache:
            self._payload_cache[b] = {
                name: np.load(self._dir / f"{b[0]}_{b[1]}{PAYLOAD_SUFFIX[name]}.npy", mmap_mode="r")
                for name in self.payload_names
            }
        return self._payload_cache[b]

    def _crop(self, b: tuple[int, int]) -> tuple[int, int, int, int]:
        """Stored rectangle ``(y0, y1, x0, x1)`` of block ``b`` in local patch coordinates."""
        c = self._index[b].get("crop")
        return (0, self.n, 0, self.n) if c is None else (c[0], c[1], c[2], c[3])

    def block(self, bx: int, by: int) -> np.ndarray | None:
        """Decoded ``(n, n, D')`` float32 array (a fresh copy each call), or None."""
        if (bx, by) not in self._index:
            return None
        return self._window((bx, by), 0, self.n, 0, self.n)

    def _window(self, b: tuple[int, int], y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        cy0, cy1, cx0, cx1 = self._crop(b)
        iy0, iy1, ix0, ix1 = max(y0, cy0), min(y1, cy1), max(x0, cx0), min(x1, cx1)
        out = np.zeros((y1 - y0, x1 - x0, self.schema.dim), np.float32)
        if iy0 < iy1 and ix0 < ix1:
            p = self._payload(b)
            flat = {
                k: np.asarray(v[iy0 - cy0 : iy1 - cy0, ix0 - cx0 : ix1 - cx0]).reshape(
                    (iy1 - iy0) * (ix1 - ix0), *v.shape[2:]
                )
                for k, v in p.items()
            }
            dec = self.codec.decode(flat).reshape(iy1 - iy0, ix1 - ix0, -1)
            out[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = dec
        return out

    def _rows(self, b: tuple[int, int], ly: np.ndarray, lx: np.ndarray) -> np.ndarray:
        cy0, cy1, cx0, cx1 = self._crop(b)
        inside = (ly >= cy0) & (ly < cy1) & (lx >= cx0) & (lx < cx1)
        out = np.zeros((len(ly), self.schema.dim), np.float32)
        if inside.any():
            p = self._payload(b)
            yy, xx = ly[inside] - cy0, lx[inside] - cx0
            out[inside] = self.codec.decode({k: np.asarray(v[yy, xx]) for k, v in p.items()})
        return out

    def block_dots(self, bx: int, by: int, w: np.ndarray) -> np.ndarray:
        """``decode(x) · w`` for every patch → ``(n·n, k)``, computed on the payload without decoding
        when the quantizer supports it (``fold``), else decoded chunk by chunk."""
        b = (bx, by)
        p = self._payload(b)
        cy0, cy1, cx0, cx1 = self._crop(b)
        h, wd = cy1 - cy0, cx1 - cx0
        flat = {k: np.asarray(v).reshape(h * wd, *v.shape[2:]) for k, v in p.items()}
        fold = getattr(self.codec.quantizer, "fold", None)
        wf = fold(w) if fold is not None else None
        if wf is not None:
            dots = chunked_dots(flat["data"], wf, max(64, SCAN_CHUNK_BYTES // (4 * wf.shape[0])))
        else:
            dots = np.empty((h * wd, w.shape[1]), np.float32)
            for i in range(0, h * wd, DOT_CHUNK):
                dec = self.codec.decode({k: v[i : i + DOT_CHUNK] for k, v in flat.items()})
                dots[i : i + DOT_CHUNK] = dec @ w
        if (h, wd) == (self.n, self.n):
            return dots
        out = np.zeros((self.n, self.n, w.shape[1]), np.float32)
        out[cy0:cy1, cx0:cx1] = dots.reshape(h, wd, -1)
        return out.reshape(self.n * self.n, -1)

    def _can_prune(self, w: np.ndarray) -> bool:
        """Pruning needs plain dot products on the payload (no centre, a foldable quantizer). It is
        exact for any split of the dimensions; the PCA order only makes it effective."""
        fold = getattr(self.codec.quantizer, "fold", None)
        return (
            self.center is None
            and w.shape[1] == 1
            and self.schema.dim >= 2 * PREFIX
            and fold is not None
            and fold(w) is not None
        )

    def _rest_norms(self, b: tuple[int, int], data: np.ndarray) -> np.ndarray:
        """``||decode(x)[PREFIX:]||`` per stored patch of block ``b`` (cached; float32)."""
        r = self._rest_cache.get(b)
        if r is None:
            scale = getattr(self.codec.quantizer, "scale", None)  # int8 per dimension; fp16: none
            s = np.ones(data.shape[1] - PREFIX, np.float32) if scale is None else scale[PREFIX:]
            s = np.asarray(s, np.float32)
            r = np.empty(data.shape[0], np.float32)
            for i in range(0, data.shape[0], 4096):
                c = data[i : i + 4096, PREFIX:].astype(np.float32) * s
                r[i : i + 4096] = np.sqrt(np.einsum("ij,ij->i", c, c))
            self._rest_cache[b] = r
        return r

    def unit_dots_above(
        self, bx: int, by: int, w: np.ndarray, t: float
    ) -> tuple[np.ndarray, float]:
        """:meth:`unit_dots` for a scan that keeps only ``û·w >= t``: entries that cannot reach ``t``
        are ``-inf`` (exact, see the module docstring), the others equal :meth:`unit_dots` up to
        float rounding. Returns ``(dots (n·n, 1), share of patches scored on all dimensions)``."""
        w = np.asarray(w, np.float32).reshape(self.schema.dim, -1)
        if not self._can_prune(w):
            return self.unit_dots(bx, by, w), 1.0
        b = (bx, by)
        cy0, cy1, cx0, cx1 = self._crop(b)
        h, wd = cy1 - cy0, cx1 - cx0
        data = np.asarray(self._payload(b)["data"]).reshape(h * wd, -1)
        inv = np.asarray(self.inv_norms(bx, by), np.float32)[cy0:cy1, cx0:cx1].reshape(-1)
        wf = self.codec.quantizer.fold(w)
        chunk = max(64, SCAN_CHUNK_BYTES // (4 * PREFIX))
        head = chunked_dots(data[:, :PREFIX], wf[:PREFIX], chunk)[:, 0] * inv
        bound = inv * self._rest_norms(b, data) * float(np.linalg.norm(w[PREFIX:]))
        live = np.flatnonzero(head + bound + PRUNE_EPS >= t)
        dots = np.full(h * wd, -np.inf, np.float32)
        if live.size:
            full = chunked_dots(data[live], wf, max(64, SCAN_CHUNK_BYTES // (4 * wf.shape[0])))
            dots[live] = full[:, 0] * inv[live]
        if (h, wd) != (self.n, self.n):
            out = np.full((self.n, self.n), -np.inf, np.float32)
            out[cy0:cy1, cx0:cx1] = dots.reshape(h, wd)
            dots = out.reshape(-1)
        return dots[:, None], live.size / max(1, h * wd)

    def preload(self) -> int:
        """Load every block's *encoded* payload and inverse norms (and the pruning norms) into RAM;
        returns bytes held."""
        total = 0
        prune = self._can_prune(np.ones((self.schema.dim, 1), np.float32))
        for b in self.block_ids():
            self._payload_cache[b] = {k: np.array(v) for k, v in self._payload(b).items()}
            self._inv_cache[b] = np.array(self.inv_norms(*b))
            total += (
                sum(v.nbytes for v in self._payload_cache[b].values()) + self._inv_cache[b].nbytes
            )
            if prune:  # the pruning bound's residual norms (4 bytes per patch), not on first search
                data = self._payload_cache[b]["data"]
                total += self._rest_norms(b, data.reshape(-1, data.shape[-1])).nbytes
        return total


def open_store(root: Path | str) -> FeatureStore:
    """Open a feature directory as the right store type (raw fp16 blocks or codec-compressed)."""
    root = Path(root)
    return CodecStore(root) if (root / "codec.json").exists() else FeatureStore(root)
