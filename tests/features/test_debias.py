"""Phase 3.2: the debias stage and the variant axis (numpy only; the backbone part is offline)."""

import json
from pathlib import Path

import numpy as np
import pytest

from satfinder.features.codec_store import open_store
from satfinder.features.codecs import build_codec
from satfinder.features.compress import compress_store, compressed_schema
from satfinder.features.schema import FeatureSchema, SchemaMismatchError
from satfinder.features.store import FeatureStore

D = 16


@pytest.fixture()
def basis_dir(tmp_path: Path, monkeypatch) -> np.ndarray:
    monkeypatch.setenv("SATFINDER_DATA_DIR", str(tmp_path))
    u = np.linalg.qr(np.random.default_rng(0).standard_normal((D, D)))[0].astype(np.float32)
    (tmp_path / "debias").mkdir()
    np.savez(tmp_path / "debias" / "b.npz", u=u, sv=np.ones(D))
    return u


def spec(s: int, variant: str | None = "debiased-b") -> dict:
    d = {"id": f"t_db{s}", "stages": ["l2norm", {"debias": {"basis": "b", "s": s}}, "fp16"]}
    return d | ({"variant": variant} if variant else {})


def test_debias_removes_exactly_the_basis_directions(basis_dir) -> None:
    x = np.random.default_rng(1).standard_normal((200, D)).astype(np.float32)
    pipe = build_codec(spec(3)).fit(x)
    y = pipe.decode(pipe.encode(x))
    b = basis_dir[:, :3]
    assert np.abs(y @ b).max() < 2e-3  # nothing left along the removed directions (fp16 tolerance)
    xu = x / np.linalg.norm(x, axis=1, keepdims=True)
    keep = basis_dir[:, 3:]
    np.testing.assert_allclose(y @ keep, xu @ keep, atol=2e-3)  # the rest is untouched


def test_a_debiasing_codec_must_declare_its_variant_and_never_mixes(basis_dir, tmp_path) -> None:
    raw_schema = FeatureSchema(dim=D, block_tiles=1)
    with pytest.raises(ValueError, match="variant"):
        compressed_schema(raw_schema, build_codec(spec(3, variant=None)))
    deb = compressed_schema(raw_schema, build_codec(spec(3)))
    assert deb.variant == "debiased-b" and deb.schema_id.startswith("debiased-b_")
    plain = compressed_schema(
        raw_schema, build_codec({"id": "t_db3", "stages": ["l2norm", "fp16"]})
    )
    with pytest.raises(SchemaMismatchError):
        plain.require_compatible(deb)


def test_debiased_store_is_self_contained(basis_dir, tmp_path) -> None:
    s = FeatureSchema(dim=D, block_tiles=1)
    root = tmp_path / "features" / s.schema_id
    (root / "z18").mkdir(parents=True)
    (root / "schema.json").write_text(s.model_dump_json())
    blk = np.random.default_rng(2).standard_normal((16, 16, D)).astype(np.float16)
    np.save(root / "z18" / "0_0.npy", blk)
    (root / "blocks.jsonl").write_text(json.dumps({"bx": 0, "by": 0, "valid": [1]}) + "\n")
    out = compress_store(FeatureStore(root), spec(4), out_root=tmp_path / "c", fit_patches=200, log=lambda m: None)  # fmt: skip
    (tmp_path / "debias" / "b.npz").unlink()  # online: the basis lives in the codec state
    cs = open_store(out)
    f, ok, inv = cs.gather(np.arange(16), np.zeros(16, int))
    assert ok.all() and np.abs(f @ basis_dir[:, :4]).max() < 2e-3
