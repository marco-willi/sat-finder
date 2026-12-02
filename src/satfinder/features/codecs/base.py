"""Codec building blocks (ONLINE-safe: numpy only; fitting needs a sample of embeddings).

A *codec pipeline* turns raw embeddings ``x (N, D)`` into a compact on-disk payload and back:

    x --transform--> --transform--> y --quantizer.encode--> payload ... payload --quantizer.decode--> y'

* **Transforms** (``l2norm``, ``pca``) change the representation (dimension, centring) without
  quantising; they are fitted on a sample.
* The **quantizer** (``fp16``, ``int8``, ``tq``) maps ``y`` to arrays of low-bit integers/floats.

Everything downstream (cosine search, the classifier, the heatmap) works in the *search space* ``y'``
(the decoded vectors): the reduced PCA coordinates, not the original 1024-d space. The raw store stays
the reference; the compressed store records it as ``reference_of`` and shares the patch indexing.
"""

from __future__ import annotations

from typing import ClassVar, Protocol

import numpy as np

Payload = dict[str, np.ndarray]  # name -> array whose leading axis is the vector axis (N, ...)


class Transform(Protocol):
    type: ClassVar[str]

    def out_dim(self, in_dim: int) -> int: ...
    def fit(self, x: np.ndarray) -> None: ...
    def apply(self, x: np.ndarray) -> np.ndarray: ...
    def inverse(self, y: np.ndarray) -> np.ndarray:
        """Best-effort map back to the input space (used only for reconstruction metrics)."""
        ...

    def state(self) -> dict[str, np.ndarray]: ...
    def load_state(self, state: dict[str, np.ndarray]) -> None: ...


class Quantizer(Protocol):
    type: ClassVar[str]

    def fit(self, y: np.ndarray) -> None: ...
    def encode(self, y: np.ndarray) -> Payload: ...
    def decode(self, payload: Payload) -> np.ndarray:
        """Payload -> ``float32 (N, D)`` in the search space."""
        ...

    def bytes_per_vector(self, dim: int) -> float: ...
    def payload_spec(self) -> dict[str, str]:
        """Names and dtypes of the payload arrays, e.g. ``{'data': 'int8'}`` (usable before fitting)."""
        ...

    def state(self) -> dict[str, np.ndarray]: ...
    def load_state(self, state: dict[str, np.ndarray]) -> None: ...
