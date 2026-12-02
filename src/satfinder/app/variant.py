"""One served feature store ("variant") with its extent and its own classifier cache (ONLINE).

Split out of ``api.py`` so that the runtime (``runtime.py``) can build variants without importing the
FastAPI app.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass, field

from satfinder.annotations.models import Annotation, SessionParams
from satfinder.app.session_service import train_logistic
from satfinder.features.store import FeatureStore
from satfinder.imagery.geo import global_px_to_lonlat

GEOMETRY = ("zoom", "patch_size", "block_tiles", "window_px", "core_px")


def variant_name(store: FeatureStore) -> str:
    """Short display name: representation variant + codec (e.g. ``debiased-black-s500 / dbb500_c1024_fp16``; ASCII: it is sent in a header)."""
    sc = store.schema
    return f"{sc.variant} / {sc.codec}" if sc.codec else sc.variant


def check_same_geometry(variants: dict[str, Variant]) -> None:
    """Variants are served on the same labels, so they must share the patch grid."""
    if not variants:
        return
    first = next(iter(variants.values())).store.schema
    for v in variants.values():
        bad = [g for g in GEOMETRY if getattr(v.store.schema, g) != getattr(first, g)]
        if bad:
            raise ValueError(f"variant {v.name} differs in geometry ({', '.join(bad)})")


@dataclass
class Variant:
    """One served feature store with its extent and its own classifier cache."""

    name: str
    store: FeatureStore
    ext: tuple[int, int, int, int]  # extracted extent in global patches [x0, x1) x [y0, y1)
    clf_cache: OrderedDict = field(default_factory=OrderedDict)

    @classmethod
    def of(cls, name: str, store: FeatureStore) -> Variant:
        blocks, n = store.block_ids(), store.n
        if not blocks:
            raise ValueError(f"feature store {name} has no blocks")
        ext = (
            min(b[0] for b in blocks) * n,
            min(b[1] for b in blocks) * n,
            (max(b[0] for b in blocks) + 1) * n,
            (max(b[1] for b in blocks) + 1) * n,
        )
        return cls(name, store, ext)

    @staticmethod
    def _key(anns: list[Annotation], params: SessionParams) -> str:
        return json.dumps(
            [[a.box, a.label, a.patches] for a in anns if a.label in ("pos", "neg")]
            + [params.lr_lam, params.lr_background, params.lr_neg_share]
        )

    def has_classifier(self, anns: list[Annotation], params: SessionParams) -> bool:
        return self._key(anns, params) in self.clf_cache

    def classifier(self, anns: list[Annotation], params: SessionParams):
        """Train once per (labels, hyper-parameters); panning the map must not retrain.

        Only ``pos``/``neg`` labels count (the classifier ignores ``uncertain``), so discovery and
        the heat query share one entry for the same labels."""
        key = self._key(anns, params)
        if key not in self.clf_cache:
            self.clf_cache[key] = train_logistic(self.store, anns, params)
            while len(self.clf_cache) > 8:
                self.clf_cache.popitem(last=False)
        self.clf_cache.move_to_end(key)
        return self.clf_cache[key]

    def info(self) -> dict:
        p, z = self.store.schema.patch_size, self.store.schema.zoom
        x0, y0, x1, y1 = (v * p for v in self.ext)
        lon0, lat0 = global_px_to_lonlat(x0, y0, z)
        lon1, lat1 = global_px_to_lonlat(x1, y1, z)
        bp = self.store.n * p  # block side in global px
        return {
            "name": self.name,
            "schema_id": self.store.schema.schema_id,
            "n_blocks": len(self.store),
            "extent_px": [x0, y0, x1, y1],  # bounding box; may contain holes, see blocks_px
            "extent_lonlat": [lon0, lat1, lon1, lat0],  # west, south, east, north
            "block_px": bp,
            "blocks_px": [[bx * bp, by * bp] for bx, by in self.store.block_ids()],  # top-left
        }
