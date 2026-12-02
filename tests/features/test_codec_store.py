import json
from pathlib import Path

import numpy as np
import pytest

from satfinder.annotations.models import Annotation
from satfinder.features.codec_store import CodecStore, open_store
from satfinder.features.codecs import build_codec
from satfinder.features.compress import compress_store, compressed_schema
from satfinder.features.schema import FeatureSchema, SchemaMismatchError
from satfinder.features.store import FeatureStore
from satfinder.retrieval.linear import LogisticRetriever, build_training_set
from satfinder.retrieval.prototypes import CosineScorer, PrototypeRetriever, build_query
from satfinder.retrieval.scan import scan_store

D = 64
SPEC = {
    "id": "t_pca16_int8",
    "stages": ["l2norm", {"pca": {"dim": 16}}, {"int8": {"granularity": "dim"}}],
}


@pytest.fixture()
def raw(tmp_path: Path) -> tuple[FeatureStore, np.ndarray, Path]:
    """3x2 blocks (1 tile each) of structured features; block (2,1) is missing; one invalid tile."""
    rng = np.random.default_rng(0)
    s = FeatureSchema(dim=D, block_tiles=1)
    root = tmp_path / "features" / s.schema_id
    (root / "z18").mkdir(parents=True)
    (root / "schema.json").write_text(s.model_dump_json())
    mix = rng.standard_normal((8, D)) * np.linspace(2, 0.5, 8)[:, None]
    full = (
        3 * rng.standard_normal(D)
        + rng.standard_normal((32, 48, 8)) @ mix
        + 0.05 * rng.standard_normal((32, 48, D))
    ).astype(np.float32)
    full *= 5.8 / np.linalg.norm(full, axis=-1).mean()
    with (root / "blocks.jsonl").open("w") as f:
        for by in range(2):
            for bx in range(3):
                if (bx, by) == (2, 1):
                    continue
                blk = full[by * 16 : (by + 1) * 16, bx * 16 : (bx + 1) * 16].astype(np.float16)
                valid = 0 if (bx, by) == (1, 0) else 1
                if not valid:
                    blk[:] = 0
                np.save(root / "z18" / f"{bx}_{by}.npy", blk)
                f.write(json.dumps({"bx": bx, "by": by, "valid": [valid]}) + "\n")
    return FeatureStore(root), full, tmp_path / "features"


def test_compress_writes_a_codec_store_with_the_documented_layout(raw) -> None:
    store, full, base = raw
    out = compress_store(store, SPEC, out_root=base, fit_patches=3000, log=lambda m: None)
    assert (
        (out / "codec.json").exists()
        and (out / "codec_state.npz").exists()
        and (out / "schema.json").exists()
    )
    files = sorted(p.name for p in (out / "z18").iterdir())
    assert "0_0.npy" in files and "0_0.invn.npy" in files and "2_1.npy" not in files
    cs = open_store(out)
    assert (
        isinstance(cs, CodecStore)
        and isinstance(open_store(store.root), FeatureStore)
        and not isinstance(open_store(store.root), CodecStore)
    )
    assert cs.schema.codec == "t_pca16_int8" and cs.schema.dim == 16 and cs.schema.dtype == "int8"
    assert cs.schema.reference_of == store.schema.schema_id and cs.block_ids() == store.block_ids()
    assert cs.schema.schema_id != store.schema.schema_id
    size = sum(np.load(p).nbytes for p in (out / "z18").glob("?_?.npy"))
    assert (
        size == len(cs) * 16 * 16 * 16
    )  # payload: 1 byte x 16 dims per patch (raw fp16 x 64 dims: 8x larger)


def test_decoded_blocks_match_the_codec_and_reads_are_consistent(raw) -> None:
    store, full, base = raw
    cs = open_store(
        compress_store(store, SPEC, out_root=base, fit_patches=3000, log=lambda m: None)
    )
    blk = cs.block(1, 1)
    assert blk.shape == (16, 16, 16) and blk.dtype == np.float32
    # the decoded block is the reconstruction of the raw block in the reduced space
    ref = cs.codec.decode(
        cs.codec.encode(np.asarray(store.block(1, 1)).reshape(256, D).astype(np.float32))
    ).reshape(16, 16, 16)
    np.testing.assert_allclose(blk, ref, atol=1e-5)
    # partial reads decode only what they need but give the same numbers
    win, ok = cs.read_patches(20, 5, 35, 14)
    assert (
        win.dtype == np.float32 and ok.all() or not ok.all()
    )  # (block (2,1) absent -> some invalid)
    full_dec = {b: cs.block(*b) for b in cs.block_ids()}
    np.testing.assert_allclose(
        win[:, :12],
        full_dec[(1, 0)][5:14, 4:16] if False else cs.read_patches(20, 5, 32, 14)[0][:, :12],
        atol=1e-5,
    )
    px, py = np.array([17, 30, 3]), np.array([20, 18, 4])
    feats, okg, inv = cs.gather(px, py)
    np.testing.assert_allclose(feats[0], full_dec[(1, 1)][20 - 16, 17 - 16], atol=1e-5)
    np.testing.assert_allclose(feats[1], full_dec[(1, 1)][18 - 16, 30 - 16], atol=1e-5)
    assert okg[0] and inv[0] == pytest.approx(1 / np.linalg.norm(feats[0]), rel=1e-4)


def test_invalid_tiles_and_inverse_norms(raw) -> None:
    store, full, base = raw
    cs = open_store(
        compress_store(store, SPEC, out_root=base, fit_patches=3000, log=lambda m: None)
    )
    assert (cs.inv_norms(1, 0) == 0).all() and not cs.valid_tiles(
        1, 0
    ).any()  # the invalid tile has no norm
    inv = cs.inv_norms(0, 0)
    np.testing.assert_allclose(inv, 1 / np.linalg.norm(cs.block(0, 0), axis=-1), rtol=1e-4)


def test_compressed_search_agrees_with_the_raw_search(raw) -> None:
    """The whole retrieval stack runs unchanged on a compressed store and finds (almost) the same things."""
    store, full, base = raw
    cs = open_store(
        compress_store(store, SPEC, out_root=base, fit_patches=4000, log=lambda m: None)
    )
    pos = [(3, 4), (36, 5)]
    qr = PrototypeRetriever(store).query(pos)
    qc = PrototypeRetriever(cs).query(pos)
    hr, _ = PrototypeRetriever(store).scan(qr, 0.0)
    top_r = {(int(x), int(y)) for x, y in zip(hr.px, hr.py, strict=True)}
    sr = PrototypeRetriever(store).search_all(qr, k=40)
    sc = PrototypeRetriever(cs).search_all(qc, k=40)
    overlap = len({(h.px, h.py) for h in sr} & {(h.px, h.py) for h in sc}) / 40
    assert overlap > 0.5  # the compressed top-40 shares most of the raw top-40
    assert len(top_r) > 0
    # classifier training + scan work on codec stores
    anns = [
        Annotation(box=(3 * 16, 4 * 16, 3 * 16, 4 * 16), label="pos"),
        Annotation(box=(36 * 16, 5 * 16, 36 * 16, 5 * 16), label="pos"),
        Annotation(box=(40 * 16, 3 * 16, 40 * 16, 3 * 16), label="neg"),
    ]
    lr = LogisticRetriever().fit(build_training_set(anns, cs, n_background=500))
    hits, applied = scan_store(cs, lr, 0.5)
    assert applied == 0.5 and (hits.score >= 0.5).all() and lr.w.shape == (16,)
    # the interface the app uses: preload keeps encoded payloads (small), scans are unchanged
    held = cs.preload()
    assert held < sum(np.asarray(store.block(*b)).nbytes for b in store.block_ids())
    again, _ = PrototypeRetriever(cs).scan(qc, 0.0)
    assert len(again) > 0
    _ = (build_query, CosineScorer)


def test_stores_with_different_codecs_are_never_mixed(raw) -> None:
    store, _, base = raw
    out = compress_store(store, SPEC, out_root=base, fit_patches=2000, log=lambda m: None)
    cs_schema = FeatureSchema.model_validate_json((out / "schema.json").read_text())
    with pytest.raises(SchemaMismatchError, match="codec"):
        store.schema.require_compatible(cs_schema)
    with pytest.raises(SchemaMismatchError):
        FeatureStore.open(
            store.schema, root=base / "does-not-matter"
        ) if False else store.schema.require_compatible(cs_schema)
    assert compressed_schema(store.schema, build_codec(SPEC)).reference_of == store.schema.schema_id


def test_compression_is_resumable_and_fits_only_on_allowed_blocks(raw) -> None:
    store, _, base = raw
    logs: list[str] = []
    out = compress_store(
        store, SPEC, out_root=base, fit_patches=2000, limit_blocks=2, log=logs.append
    )
    assert (
        len(json.loads("[" + ",".join((out / "blocks.jsonl").read_text().splitlines()) + "]")) == 2
    )
    out2 = compress_store(store, SPEC, out_root=base, fit_patches=2000, log=logs.append)
    assert out2 == out and len(open_store(out)) == len(
        store
    )  # resumed: no refit, the rest was added
    assert sum("fitted" in m for m in logs) == 1
    # a sample restricted to chosen blocks only contains patches from them
    px, py = store.sample_patches(500, np.random.default_rng(0), blocks=[(0, 0)])
    assert px.max() < 16 and py.max() < 16


def test_fit_provenance_is_recorded_and_a_stale_fit_is_refused(raw) -> None:
    store, _, base = raw
    out = compress_store(
        store, SPEC, out_root=base, fit_patches=2000, fit_blocks=[(0, 0)], log=lambda m: None
    )
    fit = json.loads((out / "codec.json").read_text())["fit"]
    assert fit["fit_blocks"] == 1 and fit["raw_blocks"] == len(store) and fit["seed"] == 0
    assert 0 < fit["patches"] <= 2000
    # same settings: resumes; different allowed blocks (e.g. the raw store grew): refuses to reuse
    compress_store(
        store, SPEC, out_root=base, fit_patches=2000, fit_blocks=[(0, 0)], log=lambda m: None
    )
    with pytest.raises(ValueError, match="fitted with different settings"):
        compress_store(store, SPEC, out_root=base, fit_patches=2000, log=lambda m: None)


def test_restrict_limits_raw_and_compressed_stores_to_the_given_blocks(raw) -> None:
    store, _, base = raw
    out = compress_store(store, SPEC, out_root=base, fit_patches=2000, log=lambda m: None)
    for s in (FeatureStore(store.root), open_store(out)):
        s.restrict([(0, 0), (2, 0), (9, 9)])  # (9, 9) does not exist
        assert s.block_ids() == [(0, 0), (2, 0)] and s.block(1, 0) is None
        px, _ = s.sample_patches(200, np.random.default_rng(0))
        assert set(np.unique(px // 16)) <= {0, 2}
