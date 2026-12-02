"""Read-only, memory-mapped access to extracted embeddings (ONLINE; no torch).

Blocks are ``(n, n, D)`` arrays on disk (``n = schema.block_patches``) addressed by block index
``(bx, by)``; a *global patch* ``(px, py)`` lives in block ``(px // n, py // n)``. Missing blocks
or invalid tiles read as zeros and are reported through a validity mask.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from satfinder.config import data_dir
from satfinder.features.schema import FeatureSchema

CENTER_FILE = "center.npy"  # optional: mean unit vector of the store (see FeatureStore.center)
DOT_CHUNK = (
    2048  # rows per float32 cast + matmul: ~8 MB at 1024-d, stays in cache (measured fastest)
)


def chunked_dots(data: np.ndarray, w: np.ndarray, chunk: int = DOT_CHUNK) -> np.ndarray:
    """``data (N, D)`` (any numeric dtype) ``@ w (D, k)`` in float32, cast chunk by chunk → ``(N, k)``."""
    out = np.empty((data.shape[0], w.shape[1]), np.float32)
    for i in range(0, data.shape[0], chunk):
        out[i : i + chunk] = data[i : i + chunk].astype(np.float32) @ w
    return out


def block_inv_norms(block: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """``1 / ||x||`` per patch of an ``(n, n, D)`` block (float32; 0 where the norm is 0)."""
    flat = block.reshape(-1, block.shape[-1])
    out = np.empty(flat.shape[0], dtype=np.float32)
    for i in range(0, flat.shape[0], chunk):
        c = flat[i : i + chunk].astype(np.float32)
        nrm = np.sqrt(np.einsum("ij,ij->i", c, c))
        out[i : i + chunk] = np.divide(1.0, nrm, out=np.zeros_like(nrm), where=nrm > 0)
    return out.reshape(block.shape[:2])


class FeatureStore:
    """A set of blocks sharing one :class:`FeatureSchema`."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.schema = FeatureSchema.model_validate_json((self.root / "schema.json").read_text())
        self._dir = self.root / f"z{self.schema.zoom}"
        self._index: dict[tuple[int, int], dict] = {}
        idx = self.root / "blocks.jsonl"
        if idx.exists():
            for line in idx.read_text().splitlines():
                r = json.loads(line)
                self._index[(r["bx"], r["by"])] = r
        self._cache: dict[tuple[int, int], np.ndarray] = {}
        self._inv_cache: dict[tuple[int, int], np.ndarray] = {}
        self._valid_cache: dict[tuple[int, int], np.ndarray] = {}
        self._valid_flat_cache: dict[tuple[int, int], np.ndarray] = {}
        self.out_dtype: type = np.float16  # dtype of arrays returned by read_patches / gather
        # Search space. Without a centre, a patch is compared through its unit vector u = x/||x||.
        # With ``center.npy`` (mean unit vector m, fitted outside the evaluation area by
        # scripts/fit_center.py) it is û = (u − m)/||u − m||: removes the component all DINOv3 patches
        # share, which makes plain cosine search much more selective (docs/compression_benchmark.md).
        cpath = self.root / CENTER_FILE
        self.center: np.ndarray | None = None
        if cpath.exists():
            c = np.load(cpath).astype(np.float32)
            if c.shape != (self.schema.dim,):
                raise ValueError(f"{cpath} has shape {c.shape}, store dim is {self.schema.dim}")
            self.center = c

    @classmethod
    def open(cls, schema: FeatureSchema, root: Path | None = None) -> FeatureStore:
        store = cls((root or data_dir() / "features") / schema.schema_id)
        schema.require_compatible(store.schema)
        return store

    def restrict(self, blocks: Iterable[tuple[int, int]]) -> FeatureStore:
        """Limit this store (in place) to ``blocks`` ∩ its own blocks, e.g. to benchmark every
        representation on the same area. Returns ``self``."""
        keep = {tuple(b) for b in blocks}
        self._index = {b: r for b, r in self._index.items() if b in keep}
        return self

    def preload(self) -> int:
        """Load every block (and its inverse norms) into RAM; returns bytes held.

        Memory-mapped reads are fine while the store fits the OS page cache; in a small container
        (or on a slow bind mount) preloading makes queries independent of disk speed.
        """
        total = 0
        for b in self.block_ids():
            arr = np.array(self.block(*b))
            self._cache[b] = arr
            inv = np.array(self.inv_norms(*b))
            self._inv_cache[b] = inv
            total += arr.nbytes + inv.nbytes
        return total

    # --- blocks -------------------------------------------------------------------------------
    @property
    def n(self) -> int:
        return self.schema.block_patches

    def block_ids(self) -> list[tuple[int, int]]:
        return sorted(self._index, key=lambda b: (b[1], b[0]))

    def __len__(self) -> int:
        return len(self._index)

    def has_block(self, bx: int, by: int) -> bool:
        return (bx, by) in self._index

    def block(self, bx: int, by: int) -> np.ndarray | None:
        """Memory-mapped ``(n, n, D)`` array, or None if the block does not exist."""
        if (bx, by) not in self._index:
            return None
        if (bx, by) not in self._cache:
            self._cache[(bx, by)] = np.load(self._dir / f"{bx}_{by}.npy", mmap_mode="r")
        return self._cache[(bx, by)]

    # --- read hooks (a codec store overrides them to decode only the part that is needed) ----------
    def _window(self, b: tuple[int, int], y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        return self.block(*b)[y0:y1, x0:x1]

    def _rows(self, b: tuple[int, int], ly: np.ndarray, lx: np.ndarray) -> np.ndarray:
        return self.block(*b)[ly, lx]

    def inv_norms(self, bx: int, by: int) -> np.ndarray | None:
        """``(n, n)`` float32 of ``1 / ||embedding||`` (0 for empty patches).

        Cached in a sidecar file ``<bx>_<by>.invn.npy`` (written at extraction time; computed and
        written on first use for stores that predate it). Makes cosine search a plain dot product.
        """
        if (bx, by) not in self._index:
            return None
        if (bx, by) in self._inv_cache:
            return self._inv_cache[(bx, by)]
        path = self._dir / f"{bx}_{by}.invn.npy"
        if path.exists():
            return np.load(path, mmap_mode="r")
        inv = block_inv_norms(self.block(bx, by))
        try:
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, inv)
            tmp.replace(path)
        except OSError:  # read-only data dir (e.g. mounted volume): keep it in memory only
            pass
        return inv

    def valid_tiles(self, bx: int, by: int) -> np.ndarray:
        """``(block_tiles, block_tiles)`` bool: tiles that were actually extracted."""
        t = self.schema.block_tiles
        return np.asarray(self._index[(bx, by)]["valid"], dtype=bool).reshape(t, t)

    def valid_mask(self, bx: int, by: int) -> np.ndarray:
        """``(n, n)`` bool: patches of block ``(bx, by)`` inside extracted tiles (cached)."""
        b = (bx, by)
        if b not in self._valid_cache:
            k = self.n // self.schema.block_tiles
            self._valid_cache[b] = np.kron(self.valid_tiles(bx, by), np.ones((k, k), bool))
        return self._valid_cache[b]

    def iter_blocks(self) -> Iterator[tuple[tuple[int, int], np.ndarray]]:
        """Stream all blocks (for chunk-wise search)."""
        for b in self.block_ids():
            yield b, self.block(*b)

    # --- linear scoring in the search space ----------------------------------------------------
    def block_dots(self, bx: int, by: int, w: np.ndarray) -> np.ndarray:
        """``x · w`` of the *stored* vectors of block ``(bx, by)`` → ``(n·n, k)`` float32 (``w`` is
        ``(D, k)``). A codec store overrides this to score its payload without decoding it."""
        blk = self.block(bx, by)
        if blk is None:
            raise KeyError(f"no block {(bx, by)}")
        return chunked_dots(blk.reshape(-1, self.schema.dim), w)

    def unit_dots(self, bx: int, by: int, w: np.ndarray) -> np.ndarray:
        """``û · w`` for every patch of a block → ``(n·n, k)`` float32, ``û`` the search-space unit
        vector (centred if the store has a centre); 0 for empty patches. One pass over the block."""
        w = np.asarray(w, np.float32).reshape(self.schema.dim, -1)
        inv = np.asarray(self.inv_norms(bx, by), np.float32).reshape(-1, 1)
        if self.center is None:
            return self.block_dots(bx, by, w) * inv
        m = self.center
        d = self.block_dots(bx, by, np.concatenate([w, m[:, None]], axis=1)) * inv
        uw, um = d[:, :-1], d[:, -1:]
        # ||u − m||² = 1 − 2 u·m + ||m||²  (u is a unit vector wherever inv > 0)
        nrm = np.sqrt(np.maximum(1.0 - 2.0 * um + float(m @ m), 1e-12))
        return np.where(inv > 0, (uw - m @ w) / nrm, 0.0).astype(np.float32)

    def window_unit_dots(
        self, px0: int, py0: int, px1: int, py1: int, w: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """``û · w`` for global patches ``[px0, px1) × [py0, py1)`` → ``((h, w, k) float32, valid
        (h, w))``, composed from :meth:`unit_dots` of every overlapping block (the fast path: a codec
        store scores its payload without decoding). Blocks are scored whole, then cropped."""
        n = self.n
        w = np.asarray(w, np.float32).reshape(self.schema.dim, -1)
        out = np.zeros((py1 - py0, px1 - px0, w.shape[1]), np.float32)
        ok = np.zeros(out.shape[:2], dtype=bool)
        for by in range(py0 // n, (py1 - 1) // n + 1):
            for bx in range(px0 // n, (px1 - 1) // n + 1):
                if (bx, by) not in self._index:
                    continue
                x0, x1 = max(px0, bx * n), min(px1, (bx + 1) * n)
                y0, y1 = max(py0, by * n), min(py1, (by + 1) * n)
                src = (slice(y0 - by * n, y1 - by * n), slice(x0 - bx * n, x1 - bx * n))
                dst = (slice(y0 - py0, y1 - py0), slice(x0 - px0, x1 - px0))
                out[dst] = self.unit_dots(bx, by, w).reshape(n, n, -1)[src]
                ok[dst] = self.valid_mask(bx, by)[src]
        return out, ok

    def unit_vectors(self, feats: np.ndarray, inv: np.ndarray) -> np.ndarray:
        """Search-space unit vectors ``û`` of features read from this store (``feats (..., D)`` with
        their inverse norms ``inv (...)``) → float32; zero where ``inv == 0``."""
        u = np.asarray(feats, np.float32) * np.asarray(inv, np.float32)[..., None]
        if self.center is None:
            return u
        c = u - self.center
        nrm = np.linalg.norm(c, axis=-1, keepdims=True)
        ok = (np.asarray(inv)[..., None] > 0) & (nrm > 0)
        return np.divide(c, nrm, out=np.zeros_like(c), where=ok)

    # --- patches ------------------------------------------------------------------------------
    def read_patches(self, px0: int, py0: int, px1: int, py1: int) -> tuple[np.ndarray, np.ndarray]:
        """Features of global patches ``[px0, px1) × [py0, py1)`` → ``((h, w, D), valid (h, w))``."""
        n, d = self.n, self.schema.dim
        out = np.zeros((py1 - py0, px1 - px0, d), dtype=self.out_dtype)
        ok = np.zeros(out.shape[:2], dtype=bool)
        for by in range(py0 // n, (py1 - 1) // n + 1):
            for bx in range(px0 // n, (px1 - 1) // n + 1):
                if (bx, by) not in self._index:
                    continue
                x0, x1 = max(px0, bx * n), min(px1, (bx + 1) * n)
                y0, y1 = max(py0, by * n), min(py1, (by + 1) * n)
                out[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0] = self._window(
                    (bx, by), y0 - by * n, y1 - by * n, x0 - bx * n, x1 - bx * n
                )
                tile_valid = np.kron(self.valid_tiles(bx, by), np.ones((16, 16), dtype=bool))
                ok[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0] = tile_valid[
                    y0 - by * n : y1 - by * n, x0 - bx * n : x1 - bx * n
                ]
        return out, ok

    def read_inv_norms(self, px0: int, py0: int, px1: int, py1: int) -> np.ndarray:
        """Inverse norms for global patches ``[px0, px1) x [py0, py1)`` (0 where missing)."""
        n = self.n
        out = np.zeros((py1 - py0, px1 - px0), dtype=np.float32)
        for by in range(py0 // n, (py1 - 1) // n + 1):
            for bx in range(px0 // n, (px1 - 1) // n + 1):
                inv = self.inv_norms(bx, by)
                if inv is None:
                    continue
                x0, x1 = max(px0, bx * n), min(px1, (bx + 1) * n)
                y0, y1 = max(py0, by * n), min(py1, (by + 1) * n)
                out[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0] = inv[
                    y0 - by * n : y1 - by * n, x0 - bx * n : x1 - bx * n
                ]
        return out

    def gather(self, px: np.ndarray, py: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Features of arbitrary global patches → ``(feats (n, D) fp16, ok (n,) bool, inv_norm (n,))``.

        Vectorised: patches are grouped by block, so a few hundred scattered patches cost a few
        block lookups instead of one ``read_patches`` call each.
        """
        px, py = np.asarray(px, np.int64), np.asarray(py, np.int64)
        n, t = self.n, self.schema.block_tiles
        feats = np.zeros((px.size, self.schema.dim), dtype=self.out_dtype)
        ok = np.zeros(px.size, dtype=bool)
        inv = np.zeros(px.size, dtype=np.float32)
        bx, by = px // n, py // n
        keys = by * (1 << 24) + bx
        for key in np.unique(keys):
            idx = np.flatnonzero(keys == key)
            b = (int(key % (1 << 24)), int(key // (1 << 24)))
            if b not in self._index:
                continue
            lx, ly = px[idx] - b[0] * n, py[idx] - b[1] * n
            feats[idx] = self._rows(b, ly, lx)
            inv[idx] = self.inv_norms(*b)[ly, lx]
            ok[idx] = self.valid_tiles(*b)[ly // (n // t), lx // (n // t)]
        return feats, ok & (inv > 0), inv

    def sample_patches(
        self, k: int, rng: np.random.Generator, blocks: list[tuple[int, int]] | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """``k`` random valid patches (global coordinates, with replacement across blocks), uniform
        over all valid patches of ``blocks`` (default: the whole store). The valid-patch lists are
        cached; only the drawn blocks are visited, in block order (same draws as visiting all)."""
        n = self.n
        ids = self.block_ids() if blocks is None else [b for b in blocks if b in self._index]
        valid = [self._valid_flat(b) for b in ids]
        counts = np.array([v.size for v in valid], dtype=np.float64)
        if counts.sum() == 0:
            raise LookupError("store has no valid patches")
        which = rng.choice(len(ids), size=k, p=counts / counts.sum())
        px = np.empty(k, np.int64)
        py = np.empty(k, np.int64)
        order = np.argsort(which, kind="stable")
        drawn, starts = np.unique(which[order], return_index=True)
        ends = np.r_[starts[1:], k]
        for i, lo, hi in zip(drawn.tolist(), starts.tolist(), ends.tolist(), strict=True):
            sel, b = order[lo:hi], ids[i]
            flat = valid[i][rng.integers(0, valid[i].size, sel.size)]
            px[sel], py[sel] = b[0] * n + flat % n, b[1] * n + flat // n
        return px, py

    def _valid_flat(self, b: tuple[int, int]) -> np.ndarray:
        """Flat indices of the valid patches of block ``b`` (cached)."""
        v = self._valid_flat_cache.get(b)
        if v is None:
            v = self._valid_flat_cache[b] = np.flatnonzero(self.valid_mask(*b).ravel())
        return v
