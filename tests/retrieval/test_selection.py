import numpy as np
import pytest

from satfinder.proposals.base import Candidate
from satfinder.retrieval.selection import (
    apply_selection,
    candidate_vectors,
    mean_pairwise_distance,
    select_diverse,
    select_top,
    select_uncertain,
)


def cand(i: int, score: float, mean: float | None = None, patches=()) -> Candidate:
    return Candidate(
        id=f"c{i}", px0=i * 10, py0=0, px1=i * 10 + 2, py1=2, box=(0, 0, 1, 1), cx=i * 160.0, cy=0.0,
        lon=0.0, lat=0.0, area=4, max=score, mean=score if mean is None else mean, score=score, patches=tuple(patches),
    )  # fmt: skip


def test_top_and_uncertain() -> None:
    cs = [cand(0, 0.95), cand(1, 0.9), cand(2, 0.7), cand(3, 0.55), cand(4, 0.2)]
    assert [c.id for c in select_top(cs, 2)] == ["c0", "c1"]
    assert [c.id for c in select_uncertain(cs, 3, boundary=0.5)] == [
        "c3",
        "c2",
        "c4",
    ]  # |0.55-.5| < |0.7-.5| < |0.2-.5|
    # ties on distance are broken by the higher score, then id (deterministic)
    assert [c.id for c in select_uncertain([cand(0, 0.6), cand(1, 0.4)], 2, boundary=0.5)] == [
        "c0",
        "c1",
    ]


def test_diverse_covers_clusters_and_beats_top_on_pairwise_distance() -> None:
    rng = np.random.default_rng(0)
    centres = np.eye(6, dtype=np.float32)[:3]  # three visual kinds
    vecs, cs = [], []
    for i in range(
        30
    ):  # ranked: the first 20 are all the same kind (high scores), then two other kinds
        kind = 0 if i < 20 else 1 + (i % 2)
        v = centres[kind] + rng.standard_normal(6).astype(np.float32) * 0.05
        vecs.append(v / np.linalg.norm(v))
        cs.append(cand(i, 1.0 - i / 100))
    vecs = np.stack(vecs)
    top = select_top(cs, 6)
    div = select_diverse(cs, vecs, 6)
    idx = lambda lst: [int(c.id[1:]) for c in lst]  # noqa: E731
    assert div[0].id == "c0"  # always starts from the best candidate
    kinds_div = {0 if i < 20 else 1 + (i % 2) for i in idx(div)}
    assert kinds_div == {0, 1, 2}  # all three kinds are represented
    assert mean_pairwise_distance(vecs[idx(div)]) > 2 * mean_pairwise_distance(vecs[idx(top)])
    assert len(select_diverse(cs[:4], vecs[:4], 6)) == 4  # fewer candidates than k: return all


def test_mean_pairwise_distance_edge_cases() -> None:
    assert mean_pairwise_distance(np.zeros((1, 3), np.float32)) == 0.0
    v = np.array([[1, 0], [0, 1]], np.float32)
    assert mean_pairwise_distance(v) == pytest.approx(1.0)


def test_apply_selection_validates_mode() -> None:
    cs = [cand(0, 0.9)]
    assert apply_selection(cs, "top", 3, boundary=0.5) == cs
    with pytest.raises(ValueError, match="needs the feature store"):
        apply_selection(cs, "diverse", 3, boundary=0.5)
    with pytest.raises(ValueError, match="unknown"):
        apply_selection(cs, "random", 3, boundary=0.5)  # type: ignore[arg-type]


def test_candidate_vectors_are_unit_means_of_their_patches(tmp_path) -> None:
    from .test_linear import D, e, make_store

    full = np.zeros((16, 16, D), np.float32)
    full[0, 0], full[0, 1], full[5, 5] = 3 * e((0, 1)), 2 * e((1, 1)), 7 * e((2, 1))
    store = make_store(tmp_path, full)
    cs = [
        cand(0, 0.9, patches=[(0, 0), (1, 0)]),
        cand(1, 0.8, patches=[(5, 5)]),
        cand(2, 0.7, patches=[(999, 999)]),
        cand(3, 0.6),
    ]
    v = candidate_vectors(cs, store)
    expect0 = (e((0, 1)) + e((1, 1))) / np.linalg.norm(e((0, 1)) + e((1, 1)))
    np.testing.assert_allclose(v[0], expect0, atol=1e-3)
    np.testing.assert_allclose(v[1], e((2, 1)), atol=1e-3)
    assert not v[2].any() and not v[3].any()  # nothing extracted / no patches -> zero vector
    assert candidate_vectors([], store).shape == (0, D)
