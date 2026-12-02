"""Transforms and quantizers (see :mod:`satfinder.features.codecs.base`)."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from satfinder.features.codecs.base import Payload

EPS = 1e-8


# --- transforms ---------------------------------------------------------------------------------------
class L2Norm:
    """Scale every vector to unit length (zero vectors stay zero). Cosine search does not need the norm,
    and unit vectors make the dynamic range of the quantizers uniform."""

    type: ClassVar[str] = "l2norm"

    def out_dim(self, in_dim: int) -> int:
        return in_dim

    def fit(self, x: np.ndarray) -> None:
        pass

    def apply(self, x: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(x, axis=-1, keepdims=True)
        return np.divide(x, n, out=np.zeros_like(x, dtype=np.float32), where=n > 0)

    def inverse(self, y: np.ndarray) -> np.ndarray:
        return y  # the norm is gone; cosine metrics do not need it

    def state(self) -> dict[str, np.ndarray]:
        return {}

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        pass


class PCA:
    """Principal-component projection to ``dim`` dimensions (optionally mean-centred).

    Fitted on a sample (never on the evaluation area). ``explained_variance_ratio_`` records how much
    of the sample variance the kept components capture. Output coordinates are **not** renormalised:
    their norms carry information and cosine is taken in the reduced space."""

    type: ClassVar[str] = "pca"

    def __init__(self, dim: int = 256, center: bool = True) -> None:
        self.dim, self.center = dim, center
        self.mean: np.ndarray | None = None
        self.components: np.ndarray | None = None  # (dim, D_in), orthonormal rows
        self.explained_variance_ratio_: np.ndarray | None = None

    def out_dim(self, in_dim: int) -> int:
        return min(self.dim, in_dim)

    def fit(self, x: np.ndarray) -> None:
        x = x.astype(np.float64)
        self.mean = x.mean(axis=0) if self.center else np.zeros(x.shape[1])
        xc = x - self.mean
        cov = xc.T @ xc / max(len(x) - 1, 1)
        vals, vecs = np.linalg.eigh(cov)  # ascending
        order = np.argsort(vals)[::-1]
        vals, vecs = np.clip(vals[order], 0, None), vecs[:, order]
        k = self.out_dim(x.shape[1])
        self.components = vecs[:, :k].T.astype(np.float32)
        self.mean = self.mean.astype(np.float32)
        self.explained_variance_ratio_ = (vals[:k] / vals.sum()).astype(np.float32)

    def apply(self, x: np.ndarray) -> np.ndarray:
        assert self.components is not None, "fit() first"
        return ((x.astype(np.float32) - self.mean) @ self.components.T).astype(np.float32)

    def inverse(self, y: np.ndarray) -> np.ndarray:
        assert self.components is not None
        return (y.astype(np.float32) @ self.components + self.mean).astype(np.float32)

    def state(self) -> dict[str, np.ndarray]:
        assert self.components is not None
        return {
            "mean": self.mean,
            "components": self.components,
            "explained_variance_ratio": self.explained_variance_ratio_,
        }

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        self.mean, self.components = state["mean"], state["components"]
        self.explained_variance_ratio_ = state.get("explained_variance_ratio")
        self.dim = int(self.components.shape[0])


class Debias:
    """Project out a positional subspace: ``y = x (I − B Bᵀ)`` (INSID3-style, ``docs/insid3.md``).

    ``B`` = the first ``s`` columns of an orthonormal basis stored in ``<data>/debias/<basis>.npz``
    (array ``u (D, r)``), written offline by ``scripts/positional_basis.py`` (from low-content images
    through the backbone, or measured from real features). ``fit`` only loads it; the basis is copied
    into the codec state, so a store stays self-contained. The output is not renormalised (cosine search
    uses the inverse norms of the decoded vectors; put ``l2norm`` after it for quantisation)."""

    type: ClassVar[str] = "debias"

    def __init__(self, basis: str, s: int) -> None:
        self.basis_name, self.s = basis, int(s)
        self.b: np.ndarray | None = None  # (D, s)

    def out_dim(self, in_dim: int) -> int:
        return in_dim

    def fit(self, x: np.ndarray) -> None:
        from satfinder.config import data_dir

        u = np.load(data_dir() / "debias" / f"{self.basis_name}.npz")["u"]
        if u.shape[0] != x.shape[1] or u.shape[1] < self.s:
            raise ValueError(
                f"basis {self.basis_name} {u.shape} unusable for D={x.shape[1]}, s={self.s}"
            )
        self.b = np.ascontiguousarray(u[:, : self.s], dtype=np.float32)

    def apply(self, x: np.ndarray) -> np.ndarray:
        assert self.b is not None, "fit() first"
        x = x.astype(np.float32, copy=False)
        return (x - (x @ self.b) @ self.b.T).astype(np.float32)

    def inverse(self, y: np.ndarray) -> np.ndarray:
        return y  # the removed component is gone (reconstruction metrics compare in the debiased space)

    def state(self) -> dict[str, np.ndarray]:
        assert self.b is not None
        return {"basis": self.b}

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        self.b = state["basis"]
        self.s = int(self.b.shape[1])


# --- quantizers ---------------------------------------------------------------------------------------
class FP16:
    """Half precision (the baseline representation)."""

    type: ClassVar[str] = "fp16"

    def fit(self, y: np.ndarray) -> None:
        pass

    def encode(self, y: np.ndarray) -> Payload:
        return {"data": y.astype(np.float16)}

    def decode(self, payload: Payload) -> np.ndarray:
        return payload["data"].astype(np.float32)

    def fold(self, w: np.ndarray) -> np.ndarray:
        """Weights such that ``data · fold(w) == decode(data) · w`` (search without decoding)."""
        return w

    def bytes_per_vector(self, dim: int) -> float:
        return 2.0 * dim

    def payload_spec(self) -> dict[str, str]:
        return {"data": "float16"}

    def state(self) -> dict[str, np.ndarray]:
        return {}

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        pass


class Int8:
    """Symmetric 8-bit scalar quantisation.

    ``granularity="dim"``: one scale per dimension, ``max |y_d| / 127`` over the fit sample (clipped at
    the ``clip_quantile`` quantile so a few outliers do not waste the range): ``D`` bytes per vector and
    one shared scale vector. ``granularity="vector"``: a float16 scale per vector (``D + 2`` bytes), which
    adapts to each vector but costs bytes and a multiply per row."""

    type: ClassVar[str] = "int8"

    def __init__(self, granularity: str = "dim", clip_quantile: float = 0.9999) -> None:
        if granularity not in ("dim", "vector"):
            raise ValueError(granularity)
        self.granularity, self.clip_quantile = granularity, clip_quantile
        self.scale: np.ndarray | None = None  # (D,) float32 for "dim"

    def fit(self, y: np.ndarray) -> None:
        if self.granularity == "dim":
            hi = (
                np.quantile(np.abs(y), self.clip_quantile, axis=0)
                if self.clip_quantile < 1
                else np.abs(y).max(0)
            )
            self.scale = (np.maximum(hi, EPS) / 127.0).astype(np.float32)

    def encode(self, y: np.ndarray) -> Payload:
        if self.granularity == "dim":
            assert self.scale is not None, "fit() first"
            return {"data": np.clip(np.rint(y / self.scale), -127, 127).astype(np.int8)}
        s = np.maximum(np.abs(y).max(axis=1), EPS) / 127.0
        s16 = s.astype(np.float16)
        s_used = np.maximum(s16.astype(np.float32), EPS)  # quantise with the *stored* scale
        return {
            "data": np.clip(np.rint(y / s_used[:, None]), -127, 127).astype(np.int8),
            "scale": s16,
        }

    def decode(self, payload: Payload) -> np.ndarray:
        d = payload["data"].astype(np.float32)
        if self.granularity == "dim":
            return d * self.scale
        return d * payload["scale"].astype(np.float32)[:, None]

    def fold(self, w: np.ndarray) -> np.ndarray | None:
        """Per-dimension scale folded into the query: ``data · (scale ⊙ w) == decode(data) · w``.
        None for per-vector scales (they would need a multiply per row; callers decode instead)."""
        if self.granularity != "dim":
            return None
        assert self.scale is not None, "fit() first"
        return (self.scale[:, None] * w).astype(np.float32)

    def bytes_per_vector(self, dim: int) -> float:
        return float(dim) + (2.0 if self.granularity == "vector" else 0.0)

    def payload_spec(self) -> dict[str, str]:
        return {"data": "int8", **({"scale": "float16"} if self.granularity == "vector" else {})}

    def state(self) -> dict[str, np.ndarray]:
        return {"scale": self.scale} if self.scale is not None else {}

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        self.scale = state.get("scale")
