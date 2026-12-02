"""DINOv3 backbone wrapper (OFFLINE, imports torch + timm; online code must not import this)."""

from __future__ import annotations

import numpy as np
import timm
import torch

from satfinder.features.schema import FeatureSchema

_AUTOCAST = {"bf16": torch.bfloat16, "fp16": torch.float16}


class Backbone:
    """Frozen timm DINOv3 returning dense patch features ``(B, H/P, W/P, D)``.

    Uses the last-layer tokens after the final LayerNorm (``forward_features``), drops the CLS and
    register tokens, and **raises** if the token count does not match the grid (v1 silently
    interpolated, which hides bugs).
    """

    def __init__(self, schema: FeatureSchema, device: str | torch.device | None = None) -> None:
        self.schema = schema
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = timm.create_model(
            schema.model_name, pretrained=True, num_classes=0, global_pool="", dynamic_img_size=True
        )
        self.model.eval().requires_grad_(False).to(self.device)
        cfg = self.model.pretrained_cfg
        if not (
            np.allclose(cfg["mean"], schema.mean, atol=1e-3)
            and np.allclose(cfg["std"], schema.std, atol=1e-3)
        ):
            raise ValueError(
                f"schema mean/std {schema.mean}/{schema.std} != timm {cfg['mean']}/{cfg['std']}"
            )
        self.num_prefix = int(getattr(self.model, "num_prefix_tokens", 1))
        self._mean = torch.tensor(schema.mean, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(schema.std, device=self.device).view(1, 3, 1, 1)

    def preprocess(self, batch_hwc_uint8: np.ndarray) -> torch.Tensor:
        """(B, H, W, 3) uint8 → normalised (B, 3, H, W) float32 on the device."""
        x = torch.from_numpy(np.ascontiguousarray(batch_hwc_uint8)).to(self.device)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        return (x - self._mean) / self._std

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        p = self.schema.patch_size
        b, _, h, w = x.shape
        if h % p or w % p:
            raise ValueError(f"input {h}x{w} not a multiple of patch size {p}")
        amp = _AUTOCAST.get(self.schema.precision)
        with torch.autocast(
            self.device.type, dtype=amp, enabled=amp is not None and self.device.type == "cuda"
        ):
            tokens = self.model.forward_features(x)
        patches = tokens[:, self.num_prefix :, :]
        gh, gw = h // p, w // p
        if patches.shape[1] != gh * gw:
            raise RuntimeError(f"got {patches.shape[1]} patch tokens, expected {gh}x{gw}={gh * gw}")
        return patches.reshape(b, gh, gw, -1).float()
