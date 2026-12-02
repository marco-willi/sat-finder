"""Retriever protocol (ONLINE; numpy only)."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Retriever(Protocol):
    """Scores patch embeddings against a query built from user examples."""

    def score_vectors(self, x: np.ndarray) -> np.ndarray:
        """``(..., D)`` embeddings → ``(...)`` float32 scores (higher = more similar)."""
        ...
