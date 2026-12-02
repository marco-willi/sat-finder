"""Build a compressed copy of a raw feature store (OFFLINE tool, but numpy only)."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from satfinder.config import data_dir
from satfinder.features.codec_store import PAYLOAD_SUFFIX
from satfinder.features.codecs import CodecPipeline, build_codec
from satfinder.features.schema import FeatureSchema
from satfinder.features.store import FeatureStore, block_inv_norms


def compressed_schema(raw: FeatureSchema, codec: CodecPipeline) -> FeatureSchema:
    """Schema of the compressed copy: same geometry, its own codec, dim and ``reference_of``; a codec
    that changes the representation (e.g. ``debias``) also declares its own ``variant``."""
    variant = codec.spec.get("variant", raw.variant)
    if any(t.type == "debias" for t in codec.transforms) and variant == raw.variant:
        raise ValueError(f"codec {codec.id} debiases: its spec must declare a new 'variant'")
    return raw.model_copy(
        update={
            "variant": variant,
            "codec": codec.id,
            "dim": codec.out_dim(raw.dim),
            "dtype": codec.quantizer.payload_spec()["data"],
            "reference_of": raw.schema_id,
        }
    )


def fit_sample(
    raw: FeatureStore, k: int, rng: np.random.Generator, blocks: list[tuple[int, int]] | None = None
) -> np.ndarray:
    """``(<=k, D)`` float32 random valid patches (from ``blocks`` only if given), for fitting a codec."""
    px, py = raw.sample_patches(k, rng, blocks)
    feats, ok, _ = raw.gather(px, py)
    return feats[ok].astype(np.float32)


def cached_fit_sample(
    raw: FeatureStore, k: int, seed: int, blocks: list[tuple[int, int]] | None
) -> np.ndarray:
    """:func:`fit_sample` cached next to the store: every codec fitted on the same blocks and seed reuses
    the same ``k`` patches (gathering them from many blocks on a slow disk is the dominant cost)."""
    key = hashlib.sha1(
        json.dumps(
            [raw.schema.schema_id, len(raw), k, seed, sorted(blocks) if blocks else None]
        ).encode()
    ).hexdigest()[:12]
    path = raw.root / f"_fit_sample_{key}.npy"
    if path.exists():
        return np.load(path)
    sample = fit_sample(raw, k, np.random.default_rng(seed), blocks)
    np.save(path, sample)
    return sample


def valid_crop(valid_tiles: np.ndarray, tile_patches: int) -> tuple[int, int, int, int]:
    """Bounding rectangle ``(y0, y1, x0, x1)`` in local patches of the valid tiles of a block (the whole
    block if none is valid, which does not happen for extracted blocks)."""
    ys, xs = np.nonzero(valid_tiles)
    if ys.size == 0:
        t = valid_tiles.shape[0] * tile_patches
        return 0, t, 0, t
    k = tile_patches
    return int(ys.min()) * k, (int(ys.max()) + 1) * k, int(xs.min()) * k, (int(xs.max()) + 1) * k


def fit_provenance(
    raw: FeatureStore, k: int, seed: int, blocks: list[tuple[int, int]] | None
) -> dict:
    """What a codec was fitted on (stored in ``codec.json["fit"]``): requested sample size, seed and the
    exact set of raw blocks the sample may come from (count + hash), so a stale fit is detectable."""
    allowed = sorted(raw.block_ids() if blocks is None else blocks)
    return {
        "requested_patches": k,
        "seed": seed,
        "raw_store": raw.schema.schema_id,
        "raw_blocks": len(raw),
        "fit_blocks": len(allowed),
        "fit_blocks_sha1": hashlib.sha1(json.dumps(allowed).encode()).hexdigest()[:12],
    }


def compress_store(
    raw: FeatureStore,
    codec: str | dict | CodecPipeline,
    *,
    out_root: Path | None = None,
    fit_patches: int = 200_000,
    fit_blocks: list[tuple[int, int]] | None = None,
    seed: int = 0,
    limit_blocks: int | None = None,
    only_blocks: list[tuple[int, int]] | None = None,
    crop: bool = True,
    log: Callable[[str], None] = print,
) -> Path:
    """Fit ``codec`` on a sample of ``raw`` (only from ``fit_blocks``: pass the blocks *outside* the
    evaluation area) and write the compressed store. Resumable; returns the new store directory.
    With ``crop`` (default) edge blocks are stored cropped to the rectangle of their valid tiles."""
    pipe = codec if isinstance(codec, CodecPipeline) else build_codec(codec)
    schema = compressed_schema(raw.schema, pipe)
    out = (out_root or data_dir() / "features") / schema.schema_id
    n = raw.n
    fit = fit_provenance(raw, fit_patches, seed, fit_blocks)
    if not (out / "codec.json").exists():
        t0 = time.perf_counter()
        sample = cached_fit_sample(raw, fit_patches, seed, fit_blocks)
        pipe.fit(sample)
        out.mkdir(parents=True, exist_ok=True)
        (out / "schema.json").write_text(schema.model_dump_json(indent=2))
        pipe.save(out)
        meta = json.loads((out / "codec.json").read_text())
        meta["fit"] = {**fit, "patches": len(sample)}
        (out / "codec.json").write_text(json.dumps(meta, indent=1))
        log(
            f"fitted {pipe.id} on {len(sample)} patches in {time.perf_counter() - t0:.1f}s -> {out.name}"
        )
    else:
        old = json.loads((out / "codec.json").read_text()).get("fit")
        if old is None or {k: old.get(k) for k in fit} != fit:
            raise ValueError(
                f"{out} was fitted with different settings ({old} vs requested {fit}); "
                "delete it to refit (the schema id does not depend on the fit)"
            )
        pipe = CodecPipeline.load(out)
    (out / f"z{schema.zoom}").mkdir(parents=True, exist_ok=True)
    index = out / "blocks.jsonl"
    done = (
        {
            tuple(json.loads(line)[k] for k in ("bx", "by"))
            for line in index.read_text().splitlines()
        }
        if index.exists()
        else set()
    )
    wanted = (
        raw.block_ids()
        if only_blocks is None
        else [b for b in raw.block_ids() if b in set(only_blocks)]
    )
    todo = [b for b in wanted if b not in done][:limit_blocks]
    t = schema.block_tiles
    with index.open("a") as f:
        for i, (bx, by) in enumerate(todo):
            valid = np.kron(raw.valid_tiles(bx, by), np.ones((n // t, n // t), bool))
            y0, y1, x0, x1 = valid_crop(raw.valid_tiles(bx, by), n // t) if crop else (0, n, 0, n)
            h, w = y1 - y0, x1 - x0
            x = np.asarray(raw.block(bx, by))[y0:y1, x0:x1].reshape(h * w, -1).astype(np.float32)
            x[~valid[y0:y1, x0:x1].ravel()] = 0
            payload = pipe.encode(x)
            for name, arr in payload.items():
                np.save(
                    out / f"z{schema.zoom}" / f"{bx}_{by}{PAYLOAD_SUFFIX[name]}.npy",
                    arr.reshape(h, w, *arr.shape[1:]),
                )
            inv = np.zeros((n, n), np.float32)  # the inverse-norm sidecar stays full-size
            inv[y0:y1, x0:x1] = block_inv_norms(pipe.decode(payload).reshape(h, w, -1))
            inv[~valid] = 0
            np.save(out / f"z{schema.zoom}" / f"{bx}_{by}.invn.npy", inv)
            rec = dict(raw._index[(bx, by)])
            if (h, w) != (n, n):
                rec["crop"] = [y0, y1, x0, x1]
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (i + 1) % 50 == 0:
                log(f"  {i + 1}/{len(todo)} blocks")
    return out


def fit_center(
    store: FeatureStore,
    *,
    fit_patches: int = 200_000,
    fit_blocks: list[tuple[int, int]] | None = None,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> np.ndarray:
    """Fit and write the store's centre (``center.npy``): the mean *unit* vector of a random sample
    (only from ``fit_blocks``: pass the blocks outside the evaluation area). Afterwards the store's
    search space is the centred one (:meth:`FeatureStore.unit_vectors`). Provenance in ``center.json``."""
    from satfinder.features.store import CENTER_FILE

    sample = cached_fit_sample(store, fit_patches, seed, fit_blocks)
    nrm = np.linalg.norm(sample, axis=1, keepdims=True)
    unit = sample[nrm[:, 0] > 0] / nrm[nrm[:, 0] > 0]
    m = unit.mean(axis=0).astype(np.float32)
    np.save(store.root / CENTER_FILE, m)
    meta = {**fit_provenance(store, fit_patches, seed, fit_blocks), "patches": len(unit)}
    meta["center_norm"] = float(np.linalg.norm(m))
    meta["mean_cosine_to_center"] = float((unit @ m).mean() / (np.linalg.norm(m) + 1e-12))
    (store.root / "center.json").write_text(json.dumps(meta, indent=1))
    log(f"centre of {store.root.name}: |m| = {meta['center_norm']:.3f} from {len(unit)} patches")
    return m
