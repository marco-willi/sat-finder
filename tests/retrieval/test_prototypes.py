import json
from pathlib import Path

import numpy as np
import pytest

from satfinder.features.schema import FeatureSchema
from satfinder.features.store import FeatureStore
from satfinder.retrieval.prototypes import PrototypeRetriever, build_query, cosine_scores

D = 8


def _store(
    tmp_path: Path, seed: int = 0, missing_tile: tuple[int, int] | None = None
) -> tuple[FeatureStore, np.ndarray]:
    """3x2 blocks of 1 tile (16x16 patches) with random features; returns the store and the full array."""
    s = FeatureSchema(dim=D, block_tiles=1)
    root = tmp_path / s.schema_id
    (root / "z18").mkdir(parents=True)
    (root / "schema.json").write_text(s.model_dump_json())
    rng = np.random.default_rng(seed)
    full = rng.standard_normal((32, 48, D)).astype(np.float16)  # (py, px): 2 x 3 blocks
    with (root / "blocks.jsonl").open("w") as f:
        for by in range(2):
            for bx in range(3):
                blk = full[by * 16 : (by + 1) * 16, bx * 16 : (bx + 1) * 16].copy()
                valid = 0 if (bx, by) == missing_tile else 1
                if not valid:
                    blk[:] = 0
                np.save(root / "z18" / f"{bx}_{by}.npy", blk)
                f.write(json.dumps({"bx": bx, "by": by, "valid": [valid]}) + "\n")
    return FeatureStore(root), full


def test_build_query_is_unit_and_negatives_push_away() -> None:
    pos = [np.array([1.0, 0, 0, 0])]
    q0 = build_query(pos)
    qn = build_query(pos, [np.array([1.0, 1.0, 0, 0])])
    assert np.linalg.norm(q0) == pytest.approx(1) and np.linalg.norm(qn) == pytest.approx(1)
    assert qn[1] < 0 < qn[0]  # pushed away from the negative direction
    with pytest.raises(ValueError):
        build_query([])


def test_cosine_scores_matches_reference() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((5, 7, D)).astype(np.float16)
    q = build_query([rng.standard_normal(D)])
    ref = (x.astype(np.float32) @ q) / np.linalg.norm(x.astype(np.float32), axis=-1)
    np.testing.assert_allclose(cosine_scores(x, q, chunk=4), ref, atol=1e-5)


def test_chunkwise_search_equals_whole_array(tmp_path: Path) -> None:
    store, full = _store(tmp_path)
    r = PrototypeRetriever(store)
    q = r.query(pos=[(3, 4), (20, 9)], neg=[(40, 30)])
    whole = cosine_scores(full, q)  # reference: everything in memory
    hits = r.search_all(q, k=25)
    top = np.argsort(whole.ravel())[::-1][:25]
    expect = [(int(i % 48), int(i // 48), float(whole.ravel()[i])) for i in top]
    assert [(h.px, h.py) for h in hits] == [(x, y) for x, y, _ in expect]
    np.testing.assert_allclose([h.score for h in hits], [s for *_, s in expect], atol=1e-5)
    # with a single positive and no negative, the query patch itself is the top hit (cosine 1)
    top1 = r.search_all(r.query(pos=[(3, 4)]), k=1)[0]
    assert (top1.px, top1.py) == (3, 4) and top1.score == pytest.approx(1.0, abs=1e-3)


def test_score_window_crosses_blocks_and_flags_invalid(tmp_path: Path) -> None:
    store, full = _store(tmp_path, missing_tile=(1, 1))
    r = PrototypeRetriever(store)
    q = r.query(pos=[(2, 2)])
    s, ok = r.score_window(q, 10, 10, 40, 28)  # spans 3x2 blocks
    ref = cosine_scores(full[10:28, 10:40], q)
    inside_missing = np.zeros_like(ok)
    inside_missing[16 - 10 : 28 - 10, 16 - 10 : 32 - 10] = True  # block (1,1)
    assert not ok[inside_missing].any() and ok[~inside_missing].all()
    assert np.isnan(s[inside_missing]).all()
    np.testing.assert_allclose(s[ok], ref[ok], atol=1e-5)


def test_search_skips_invalid_tiles(tmp_path: Path) -> None:
    store, _ = _store(tmp_path, missing_tile=(2, 0))
    r = PrototypeRetriever(store)
    q = r.query(pos=[(2, 2)])
    assert all(not (32 <= h.px < 48 and h.py < 16) for h in r.search_all(q, k=500))


def test_query_on_unextracted_patch_raises(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    with pytest.raises(LookupError):
        PrototypeRetriever(store).query(pos=[(999, 999)])


def test_inv_norms_sidecar_and_scores_match_direct_norm(tmp_path: Path) -> None:
    store, full = _store(tmp_path, missing_tile=(1, 0))
    inv = store.inv_norms(0, 0)
    ref = 1.0 / np.linalg.norm(full[:16, :16].astype(np.float32), axis=-1)
    np.testing.assert_allclose(inv, ref, rtol=1e-5)
    assert (tmp_path / next(iter(tmp_path.iterdir())).name / "z18" / "0_0.invn.npy").exists()
    assert (
        store.inv_norms(1, 0) == 0
    ).all()  # an empty (all-zero) block has no norm -> 0, not inf/nan
    np.testing.assert_allclose(
        store.read_inv_norms(10, 4, 26, 12)[:, :6], ref[4:12, 10:16], rtol=1e-5
    )
    q = build_query([full[3, 4].astype(np.float32)])
    np.testing.assert_allclose(
        cosine_scores(full[:16, :16], q, inv), cosine_scores(full[:16, :16], q), atol=1e-5
    )


def test_scan_equals_whole_array_thresholding(tmp_path: Path) -> None:
    store, full = _store(tmp_path, missing_tile=(2, 1))
    r = PrototypeRetriever(store)
    q = r.query(pos=[(3, 4), (20, 9)])
    whole = cosine_scores(full, q)
    whole[16:, 32:] = -np.inf  # the missing tile (block 2,1) must never be reported
    hits, applied = r.scan(q, min_score=0.2)
    ys, xs = np.nonzero(whole >= 0.2)
    assert applied == 0.2
    assert sorted(zip(hits.px.tolist(), hits.py.tolist(), strict=True)) == sorted(
        zip(xs.tolist(), ys.tolist(), strict=True)
    )
    np.testing.assert_allclose(np.sort(hits.score), np.sort(whole[ys, xs]), atol=1e-5)


def test_scan_caps_hits_and_reports_the_applied_threshold(tmp_path: Path) -> None:
    store, full = _store(tmp_path)
    r = PrototypeRetriever(store)
    q = r.query(pos=[(3, 4)])
    hits, applied = r.scan(
        q, min_score=-1.0, max_hits=100
    )  # everything qualifies, keep the best 100
    assert len(hits) == 100 and applied > -1.0
    best = np.sort(cosine_scores(full, q).ravel())[::-1][:100]
    np.testing.assert_allclose(np.sort(hits.score)[::-1], best, atol=1e-5)
    assert (hits.score >= applied).all()
    assert len(r.scan(q, min_score=2.0)[0]) == 0  # nothing above an impossible threshold
