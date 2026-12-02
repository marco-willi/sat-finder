"""Search-space scoring: folded int8 scoring, cropped edge blocks and the centred search space must
equal a brute-force computation from the decoded vectors."""

import json
from pathlib import Path

import numpy as np
import pytest

from satfinder.annotations.models import Annotation
from satfinder.features.aggregate import aggregate
from satfinder.features.codec_store import CodecStore, open_store
from satfinder.features.compress import compress_store, fit_center
from satfinder.features.schema import FeatureSchema
from satfinder.features.store import CENTER_FILE, FeatureStore
from satfinder.retrieval.linear import LogisticRetriever, build_training_set
from satfinder.retrieval.prototypes import CosineScorer, PrototypeRetriever
from satfinder.retrieval.scan import scan_store

D = 24
N = 32  # block_tiles = 2 -> 32x32 patches per block


def spec(gran: str) -> dict:
    return {"id": f"t_pca12_int8{gran}", "stages": ["l2norm", {"pca": {"dim": 12}}, {"int8": {"granularity": gran}}]}  # fmt: skip


@pytest.fixture()
def raw(tmp_path: Path) -> FeatureStore:
    """2x1 blocks of 2x2 tiles: block (0,0) fully valid; block (1,0) only its top-right tile."""
    rng = np.random.default_rng(1)
    s = FeatureSchema(dim=D, block_tiles=2, window_px=512, core_px=512)
    root = tmp_path / "features" / s.schema_id
    (root / "z18").mkdir(parents=True)
    (root / "schema.json").write_text(s.model_dump_json())
    base = 2.0 * rng.standard_normal(D)  # a shared component, as in DINOv3
    with (root / "blocks.jsonl").open("w") as f:
        for bx, valid in ((0, [1, 1, 1, 1]), (1, [0, 1, 0, 0])):
            blk = (base + rng.standard_normal((N, N, 6)) @ rng.standard_normal((6, D))).astype(
                np.float16
            )
            mask = np.kron(np.array(valid, bool).reshape(2, 2), np.ones((16, 16), bool))
            blk[~mask] = 0
            np.save(root / "z18" / f"{bx}_0.npy", blk)
            f.write(json.dumps({"bx": bx, "by": 0, "valid": valid}) + "\n")
    return FeatureStore(root)


def brute_unit(store: FeatureStore) -> tuple[np.ndarray, np.ndarray]:
    """All search-space unit vectors (and validity) of the store, from decoded features."""
    arr, ok = store.read_patches(0, 0, 2 * N, N)
    u = arr.astype(np.float32) / np.maximum(
        np.linalg.norm(arr.astype(np.float32), axis=-1, keepdims=True), 1e-12
    )
    u[~ok] = 0
    if store.center is not None:
        c = u - store.center
        u = np.where(ok[..., None], c / np.linalg.norm(c, axis=-1, keepdims=True), 0)
    return u, ok


def check_unit_dots(store: FeatureStore) -> None:
    rng = np.random.default_rng(5)
    w = rng.standard_normal((store.schema.dim, 2)).astype(np.float32)
    u, ok = brute_unit(store)
    for bx in (0, 1):
        got = store.unit_dots(bx, 0, w).reshape(N, N, 2)
        want = u[:, bx * N : (bx + 1) * N] @ w
        m = ok[:, bx * N : (bx + 1) * N]
        np.testing.assert_allclose(got[m], want[m], atol=2e-4)
        assert np.all(got[~m] == 0)


def test_raw_store_unit_dots_match_brute_force(raw) -> None:
    check_unit_dots(raw)


@pytest.mark.parametrize("gran", ["dim", "vector"])  # dim: folded scale; vector: decode fallback
@pytest.mark.parametrize("crop", [True, False])
def test_codec_store_unit_dots_match_decoded_vectors(raw, tmp_path, gran, crop) -> None:
    out = compress_store(
        raw, spec(gran), out_root=tmp_path / "c", fit_patches=1500, crop=crop, log=lambda m: None
    )
    cs = open_store(out)
    assert isinstance(cs, CodecStore)
    check_unit_dots(cs)


def test_edge_blocks_are_stored_cropped_and_read_back_identically(raw, tmp_path) -> None:
    full = open_store(compress_store(raw, spec("dim"), out_root=tmp_path / "a", fit_patches=1500, crop=False, log=lambda m: None))  # fmt: skip
    crop = open_store(compress_store(raw, spec("dim"), out_root=tmp_path / "b", fit_patches=1500, log=lambda m: None))  # fmt: skip
    rec = {json.loads(line)["bx"]: json.loads(line) for line in (crop.root / "blocks.jsonl").read_text().splitlines()}  # fmt: skip
    assert "crop" not in rec[0] and rec[1]["crop"] == [0, 16, 16, 32]
    assert np.load(crop.root / "z18" / "1_0.npy").shape == (16, 16, 12)
    for px0, py0, px1, py1 in ((0, 0, 64, 32), (40, 3, 60, 20), (33, 20, 50, 32)):
        a, oka = full.read_patches(px0, py0, px1, py1)
        b, okb = crop.read_patches(px0, py0, px1, py1)
        np.testing.assert_array_equal(oka, okb)
        np.testing.assert_allclose(a[oka], b[okb])
    xy = np.random.default_rng(0).integers(0, [64, 32], size=(300, 2))
    fa, oka, ia = full.gather(xy[:, 0], xy[:, 1])
    fb, okb, ib = crop.gather(xy[:, 0], xy[:, 1])
    np.testing.assert_array_equal(oka, okb)
    np.testing.assert_allclose(fa[oka], fb[okb])
    np.testing.assert_allclose(ia, ib)


def test_centred_search_space(raw, tmp_path) -> None:
    m = fit_center(raw, fit_patches=2000, log=lambda m: None)
    store = FeatureStore(raw.root)
    assert store.center is not None and np.allclose(store.center, m)
    assert json.loads((raw.root / "center.json").read_text())["fit_blocks"] == 2
    check_unit_dots(store)  # brute_unit applies the centre
    # all entry points agree on the centred unit vectors: aggregate, prototype search, scan
    u, ok = brute_unit(store)
    agg = aggregate((0.0, 0.0, 16.0, 16.0), store).vector  # exactly patch (0, 0)
    np.testing.assert_allclose(agg, u[0, 0], atol=1e-5)
    r = PrototypeRetriever(store)
    np.testing.assert_allclose(r.feature_at(5, 7), u[7, 5], atol=1e-5)
    s, okw = r.score_window(agg, 0, 0, 64, 32)
    np.testing.assert_allclose(s[okw], (u @ agg)[ok], atol=2e-4)
    hits, _ = scan_store(store, CosineScorer(agg), 0.5)
    want = {(int(x), int(y)) for y, x in zip(*np.nonzero(((u @ agg) >= 0.5) & ok), strict=True)}
    assert {(int(x), int(y)) for x, y in zip(hits.px, hits.py, strict=True)} == want
    # a uncentred store is unaffected
    (raw.root / CENTER_FILE).unlink()
    assert FeatureStore(raw.root).center is None


def test_scan_with_both_scorers_equals_brute_force_on_a_codec_store(raw, tmp_path) -> None:
    cs = open_store(compress_store(raw, spec("dim"), out_root=tmp_path / "c", fit_patches=1500, log=lambda m: None))  # fmt: skip
    u, ok = brute_unit(cs)
    q = u[3, 4] / np.linalg.norm(u[3, 4])
    hits, _ = scan_store(cs, CosineScorer(q), 0.6)
    want = ((u @ q) >= 0.6) & ok
    assert len(hits) == int(want.sum())
    np.testing.assert_allclose(np.sort(hits.score), np.sort((u @ q)[want]), atol=2e-4)
    anns = [Annotation(box=(64.0, 48.0, 80.0, 64.0), label="pos"), Annotation(box=(400.0, 300.0, 416.0, 316.0), label="pos"),
            Annotation(box=(160.0, 160.0, 176.0, 176.0), label="neg"), Annotation(box=(300.0, 40.0, 316.0, 56.0), label="neg")]  # fmt: skip
    lr = LogisticRetriever().fit(build_training_set(anns, cs, n_background=300))
    hits, _ = scan_store(cs, lr, 0.5)
    p = 1 / (1 + np.exp(-((u @ lr.w) + lr.b)))
    want = (p >= 0.5) & ok
    assert len(hits) == int(want.sum())
    np.testing.assert_allclose(np.sort(hits.score), np.sort(p[want]), atol=2e-4)


@pytest.mark.parametrize("kind", ["raw", "dim", "vector", "centred"])
def test_window_unit_dots_match_brute_force_across_blocks_and_crops(raw, tmp_path, kind) -> None:
    if kind == "raw":
        store = raw
    elif kind == "centred":
        fit_center(raw, fit_patches=2000, log=lambda m: None)
        store = FeatureStore(raw.root)
    else:
        store = open_store(compress_store(raw, spec(kind), out_root=tmp_path / "c", fit_patches=1500, log=lambda m: None))  # fmt: skip
    u, ok_all = brute_unit(store)
    w = np.random.default_rng(3).standard_normal((store.schema.dim, 2)).astype(np.float32)
    for px0, py0, px1, py1 in ((0, 0, 64, 32), (20, 5, 50, 30), (33, 17, 40, 20), (60, 0, 70, 10)):
        got, ok = store.window_unit_dots(px0, py0, px1, py1, w)
        assert got.shape == (py1 - py0, px1 - px0, 2)
        x1c = min(px1, 2 * N)  # the store has 2x1 blocks; beyond them nothing is valid
        want_ok = np.zeros(ok.shape, bool)
        want_ok[:, : x1c - px0] = ok_all[py0:py1, px0:x1c]
        np.testing.assert_array_equal(ok, want_ok)
        np.testing.assert_allclose(
            got[ok], (u[py0:py1, px0:x1c] @ w)[want_ok[:, : x1c - px0]], atol=2e-4
        )
    q = u[3, 4] / np.linalg.norm(u[3, 4])
    s, okw = PrototypeRetriever(store).score_window(q, 20, 5, 50, 30)
    np.testing.assert_allclose(s[okw], (u[5:30, 20:50] @ q)[okw], atol=2e-4)
    assert np.isnan(s[~okw]).all()


@pytest.mark.parametrize("crop", [True, False])
@pytest.mark.parametrize("threads", [1, 2])
def test_pruned_scan_equals_the_full_scan(raw, tmp_path, monkeypatch, crop, threads) -> None:
    """Prefix pruning (PREFIX of the PCA dims + a Cauchy-Schwarz bound) is exact: the scan returns
    the same hits as scoring every patch on all dimensions, for both scorers and any thread count."""
    import satfinder.features.codec_store as cstore
    import satfinder.retrieval.scan as scan

    monkeypatch.setattr(cstore, "PREFIX", 4)  # 12-d test codec: 4 + 8
    monkeypatch.setattr(scan, "SCAN_THREADS", threads)
    monkeypatch.setattr(scan, "_pool", None)
    cs = open_store(compress_store(raw, spec("dim"), out_root=tmp_path / "c", fit_patches=1500, crop=crop, log=lambda m: None))  # fmt: skip
    cs.preload()
    u, ok = brute_unit(cs)
    anns = [Annotation(box=(64.0, 48.0, 80.0, 64.0), label="pos"), Annotation(box=(400.0, 300.0, 416.0, 316.0), label="pos"),
            Annotation(box=(160.0, 160.0, 176.0, 176.0), label="neg"), Annotation(box=(300.0, 40.0, 316.0, 56.0), label="neg")]  # fmt: skip
    lr = LogisticRetriever().fit(build_training_set(anns, cs, n_background=300))
    q = u[3, 4] / np.linalg.norm(u[3, 4])
    pruned_somewhere = False
    for scorer, thr in ((CosineScorer(q), 0.6), (CosineScorer(q), 0.9), (lr, 0.5), (lr, 0.9)):
        a, ta = scan_store(cs, scorer, thr)
        cs.unit_dots_above = None  # type: ignore[assignment]  # the plain scan
        b, tb = scan_store(cs, scorer, thr)
        del cs.unit_dots_above
        assert ta == tb
        np.testing.assert_array_equal(a.px, b.px)
        np.testing.assert_array_equal(a.py, b.py)
        np.testing.assert_allclose(a.score, b.score, atol=1e-6)
        w = np.asarray(scorer.weights, np.float32)[:, None]
        t = scan.dot_threshold(scorer, thr, w)
        for bx in (0, 1):
            d, live = cs.unit_dots_above(bx, 0, w, t)
            full = cs.unit_dots(bx, 0, w)
            kept = np.isfinite(d[:, 0])
            np.testing.assert_allclose(d[kept], full[kept], atol=1e-6)
            assert (full[~kept, 0] < t).all()  # only patches that cannot reach t are skipped
            pruned_somewhere |= live < 1.0
    assert pruned_somewhere


def test_dot_threshold_brackets_the_score_threshold() -> None:
    from satfinder.retrieval.scan import dot_threshold

    q = np.ones(4, np.float32) / 2
    assert dot_threshold(CosineScorer(q), 0.6, q[:, None]) == pytest.approx(0.6, abs=1e-6)
    lr = LogisticRetriever()
    lr.w, lr.b = np.full(4, 3.0, np.float32), -1.0
    t = dot_threshold(lr, 0.5, lr.w[:, None])  # sigmoid(s - 1) >= 0.5  <=>  s >= 1
    assert t < 1.0 and t == pytest.approx(1.0, abs=1e-6)
