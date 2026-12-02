"""TurboQuant (MSE variant) from arXiv:2504.19874, Algorithm 1 — see docs/turboquant.md.

``Rotate`` (random orthogonal transform) + ``TurboQuant`` (per-coordinate Lloyd-Max quantizer for the
Beta coordinate distribution + vector norm). Implemented from the paper, numpy only."""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np

from satfinder.features.codecs.base import Payload

EPS = 1e-12


class Rotate:
    """Random orthogonal rotation ``y = x Πᵀ`` (``Π`` = Q of the QR decomposition of a Gaussian matrix,
    sign-fixed, fixed ``seed``). Distances and inner products are preserved exactly."""

    type: ClassVar[str] = "rotate"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.pi: np.ndarray | None = None  # (D, D)

    def out_dim(self, in_dim: int) -> int:
        return in_dim

    def fit(self, x: np.ndarray) -> None:
        d = x.shape[1]
        g = np.random.default_rng(self.seed).standard_normal((d, d))
        q, r = np.linalg.qr(g)
        self.pi = (q * np.sign(np.diag(r))).astype(
            np.float32
        )  # det +1 up to sign; uniform (Haar) rotation

    def apply(self, x: np.ndarray) -> np.ndarray:
        assert self.pi is not None, "fit() first"
        return (x.astype(np.float32) @ self.pi.T).astype(np.float32)

    def inverse(self, y: np.ndarray) -> np.ndarray:
        assert self.pi is not None
        return (y.astype(np.float32) @ self.pi).astype(np.float32)

    def state(self) -> dict[str, np.ndarray]:
        return {"pi": self.pi}

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        self.pi = state["pi"]


def beta_pdf(t: np.ndarray, d: int) -> np.ndarray:
    """Density of one coordinate of a uniform random point on the unit sphere in ``R^d`` (paper, Lemma 1)."""
    logc = math.lgamma(d / 2) - 0.5 * math.log(math.pi) - math.lgamma((d - 1) / 2)
    return np.exp(logc + (d - 3) / 2 * np.log1p(-(np.clip(t, -1 + 1e-12, 1 - 1e-12) ** 2)))


def lloyd_max_codebook(d: int, bits: int, iters: int = 300, grid: int = 40001) -> np.ndarray:
    """Optimal ``2^bits`` scalar quantizer (centroids, sorted) for the coordinate density in dimension ``d``.

    Plain Lloyd iteration on a fine grid: boundaries at midpoints of neighbouring centroids, centroids at
    the conditional means of the density inside each cell. The density is concentrated near
    ``±O(1/sqrt(d))``, so the grid only covers ``±8/sqrt(d)`` (clipped to [-1, 1])."""
    half = min(1.0, 8.0 / math.sqrt(d))
    t = np.linspace(-half, half, grid)
    w = beta_pdf(t, d)
    w /= w.sum()
    cdf = np.cumsum(w)
    k = 2**bits
    c = np.interp((np.arange(k) + 0.5) / k, cdf, t)  # start from the quantiles
    cw, cwt = (
        np.r_[0.0, np.cumsum(w)],
        np.r_[0.0, np.cumsum(w * t)],
    )  # prefix sums of mass and first moment
    for _ in range(iters):
        edges = np.searchsorted(t, (c[:-1] + c[1:]) / 2)
        lo, hi = np.r_[0, edges], np.r_[edges, grid]
        mass, first = cw[hi] - cw[lo], cwt[hi] - cwt[lo]
        new = np.where(mass > 0, first / np.maximum(mass, EPS), c)
        if np.abs(new - c).max() < 1e-12:
            c = new
            break
        c = new
    return np.sort(c).astype(np.float32)


def pack(idx: np.ndarray, bits: int) -> np.ndarray:
    """``(N, D)`` indices in ``[0, 2^bits)`` -> ``(N, ceil(D*bits/8))`` uint8 (little-endian bit order)."""
    n, d = idx.shape
    if bits == 4 and d % 2 == 0:
        return (idx[:, 0::2] | (idx[:, 1::2] << 4)).astype(np.uint8)
    if bits == 2 and d % 4 == 0:
        return (
            idx[:, 0::4] | (idx[:, 1::4] << 2) | (idx[:, 2::4] << 4) | (idx[:, 3::4] << 6)
        ).astype(np.uint8)
    if bits == 8:
        return idx.astype(np.uint8)
    shifts = np.arange(bits, dtype=np.uint8)
    b = ((idx[:, :, None] >> shifts) & 1).astype(np.uint8).reshape(n, d * bits)
    return np.packbits(b, axis=1, bitorder="little")


def unpack(packed: np.ndarray, bits: int, d: int) -> np.ndarray:
    """Inverse of :func:`pack` -> ``(N, d)`` uint8 indices."""
    n = packed.shape[0]
    if bits == 4 and d % 2 == 0:
        out = np.empty((n, d), np.uint8)
        out[:, 0::2], out[:, 1::2] = packed & 0x0F, packed >> 4
        return out
    if bits == 2 and d % 4 == 0:
        out = np.empty((n, d), np.uint8)
        for j in range(4):
            out[:, j::4] = (packed >> (2 * j)) & 0x03
        return out
    if bits == 8:
        return packed.astype(np.uint8)
    b = np.unpackbits(packed, axis=1, bitorder="little")[:, : d * bits].reshape(n, d, bits)
    return (b << np.arange(bits, dtype=np.uint8)).sum(axis=2).astype(np.uint8)


class TurboQuant:
    """Per-coordinate Lloyd-Max quantizer + float16 norm (apply :class:`Rotate` first, see the module doc).

    The vector is normalised, each coordinate is replaced by the index of the nearest codebook centroid
    (``bits`` bits), and decoding returns ``centroid[idx] * norm`` in the rotated space."""

    type: ClassVar[str] = "tq"

    def __init__(self, bits: int = 4) -> None:
        if not 1 <= bits <= 8:
            raise ValueError("bits must be in 1..8")
        self.bits = bits
        self.dim: int | None = None
        self.codebook: np.ndarray | None = None

    def fit(self, y: np.ndarray) -> None:
        self.dim = y.shape[1]
        self.codebook = lloyd_max_codebook(self.dim, self.bits)

    def encode(self, y: np.ndarray) -> Payload:
        assert self.codebook is not None, "fit() first"
        norm = np.linalg.norm(y, axis=1)
        u = np.divide(
            y, norm[:, None], out=np.zeros_like(y, dtype=np.float32), where=norm[:, None] > 0
        )
        mid = (self.codebook[:-1] + self.codebook[1:]) / 2
        idx = np.searchsorted(mid, u).astype(np.uint8)  # nearest centroid = which midpoint interval
        return {"data": pack(idx, self.bits), "norm": norm.astype(np.float16)}

    def decode(self, payload: Payload) -> np.ndarray:
        idx = unpack(payload["data"], self.bits, self.dim)
        return self.codebook[idx] * payload["norm"].astype(np.float32)[:, None]

    def bytes_per_vector(self, dim: int) -> float:
        return math.ceil(dim * self.bits / 8) + 2.0

    def payload_spec(self) -> dict[str, str]:
        return {"data": "uint8", "norm": "float16"}

    def state(self) -> dict[str, np.ndarray]:
        return {"codebook": self.codebook, "dim": np.array(self.dim)}

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        self.codebook, self.dim = state["codebook"], int(state["dim"])
