"""Codec pipelines: composition, registry, YAML specs and on-disk state."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from satfinder.config import REPO_ROOT
from satfinder.features.codecs.base import Payload
from satfinder.features.codecs.stages import FP16, PCA, Debias, Int8, L2Norm
from satfinder.features.codecs.turboquant import Rotate, TurboQuant

CODEC_VERSION = 1
CODEC_DIR = REPO_ROOT / "configs" / "codec"

TRANSFORMS: dict[str, type] = {"l2norm": L2Norm, "pca": PCA, "rotate": Rotate, "debias": Debias}
QUANTIZERS: dict[str, type] = {"fp16": FP16, "int8": Int8, "tq": TurboQuant}


def register_quantizer(name: str, cls: type) -> None:
    QUANTIZERS[name] = cls


def _stage(entry: Any) -> tuple[str, dict]:
    if isinstance(entry, str):
        return entry, {}
    ((name, args),) = entry.items()
    return name, dict(args or {})


class CodecPipeline:
    """``transforms`` then one ``quantizer``; built from a spec (see ``configs/codec/*.yaml``)."""

    def __init__(self, spec: dict) -> None:
        self.spec = spec
        self.id: str = spec["id"]
        stages = [_stage(e) for e in spec["stages"]]
        *tf, (qname, qargs) = stages
        self.transforms = []
        for name, args in tf:
            if name not in TRANSFORMS:
                raise ValueError(f"unknown transform {name!r} in codec {self.id!r}")
            self.transforms.append(TRANSFORMS[name](**args))
        if qname not in QUANTIZERS:
            raise ValueError(f"last stage of codec {self.id!r} must be a quantizer, got {qname!r}")
        self.quantizer = QUANTIZERS[qname](**qargs)
        self.in_dim: int | None = None
        self.fitted = False

    # --- geometry -----------------------------------------------------------------------------------
    def out_dim(self, in_dim: int) -> int:
        d = in_dim
        for t in self.transforms:
            d = t.out_dim(d)
        return d

    def bytes_per_vector(self, in_dim: int) -> float:
        return self.quantizer.bytes_per_vector(self.out_dim(in_dim))

    # --- fit / encode / decode ----------------------------------------------------------------------
    def _forward(self, x: np.ndarray) -> np.ndarray:
        y = x.astype(np.float32, copy=False)
        for t in self.transforms:
            y = t.apply(y)
        return y

    def fit(self, sample: np.ndarray) -> CodecPipeline:
        """Fit every stage in order on ``sample (N, D)`` (the quantizer sees the transformed sample)."""
        self.in_dim = sample.shape[1]
        y = sample.astype(np.float32, copy=False)
        for t in self.transforms:
            t.fit(y)
            y = t.apply(y)
        self.quantizer.fit(y)
        self.fitted = True
        return self

    def encode(self, x: np.ndarray) -> Payload:
        assert self.fitted, "fit() or load() first"
        return self.quantizer.encode(self._forward(x))

    def decode(self, payload: Payload) -> np.ndarray:
        """Payload -> vectors in the search space, ``float32 (N, out_dim)``."""
        return self.quantizer.decode(payload)

    def reconstruct(self, payload: Payload) -> np.ndarray:
        """Payload -> best-effort vectors in the *original* space (for reconstruction metrics only)."""
        y = self.decode(payload)
        for t in reversed(self.transforms):
            y = t.inverse(y)
        return y

    # --- persistence --------------------------------------------------------------------------------
    def meta(self, in_dim: int | None = None) -> dict:
        d = in_dim or self.in_dim
        m: dict[str, Any] = {"id": self.id, "version": CODEC_VERSION, "spec": self.spec}
        if d:
            m.update(in_dim=d, out_dim=self.out_dim(d), bytes_per_vector=self.bytes_per_vector(d))
        pca = next(
            (
                t
                for t in self.transforms
                if isinstance(t, PCA) and t.explained_variance_ratio_ is not None
            ),
            None,
        )
        if pca is not None:
            m["pca_explained_variance"] = float(pca.explained_variance_ratio_.sum())
        return m

    def state(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {"in_dim": np.array(self.in_dim)}
        for i, t in enumerate(self.transforms):
            out.update({f"t{i}.{k}": v for k, v in t.state().items()})
        out.update({f"q.{k}": v for k, v in self.quantizer.state().items()})
        return out

    def save(self, directory: Path) -> None:
        import json

        directory.mkdir(parents=True, exist_ok=True)
        (directory / "codec.json").write_text(json.dumps(self.meta(), indent=1))
        np.savez(directory / "codec_state.npz", **self.state())

    @classmethod
    def load(cls, directory: Path) -> CodecPipeline:
        import json

        meta = json.loads((directory / "codec.json").read_text())
        if meta["version"] > CODEC_VERSION:
            raise ValueError(f"codec written by a newer version ({meta['version']})")
        pipe = cls(meta["spec"])
        z = dict(np.load(directory / "codec_state.npz"))
        pipe.in_dim = int(z["in_dim"])
        for i, t in enumerate(pipe.transforms):
            t.load_state({k.split(".", 1)[1]: v for k, v in z.items() if k.startswith(f"t{i}.")})
        pipe.quantizer.load_state({k[2:]: v for k, v in z.items() if k.startswith("q.")})
        pipe.fitted = True
        return pipe


def load_spec(codec_id: str) -> dict:
    path = CODEC_DIR / f"{codec_id}.yaml"
    if not path.exists():
        known = sorted(p.stem for p in CODEC_DIR.glob("*.yaml"))
        raise FileNotFoundError(f"unknown codec {codec_id!r}; known: {known}")
    spec = yaml.safe_load(path.read_text())
    spec.setdefault("id", codec_id)
    return spec


def build_codec(codec: str | dict) -> CodecPipeline:
    """A fresh (unfitted) pipeline from a codec id (``configs/codec/<id>.yaml``) or an inline spec."""
    return CodecPipeline(load_spec(codec) if isinstance(codec, str) else codec)
