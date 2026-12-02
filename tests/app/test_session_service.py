"""Scripted feedback loop with synthetic ground truth: negative labels must improve the ranking."""

from pathlib import Path

import numpy as np
import pytest

from satfinder.annotations.models import SessionParams
from satfinder.app.session_service import DiscoverySession, discover

from .world import TRUE, build_world


@pytest.fixture()
def world(tmp_path: Path):
    return build_world(tmp_path)


def kind_of(c, objects) -> str | None:
    for kind, (x0, y0, x1, y1) in objects:
        if x0 <= c.cx <= x1 and y0 <= c.cy <= y1:
            return kind
    return None


def average_precision(cands, objects, n_true: int) -> float:
    hits, ap = 0, 0.0
    for rank, c in enumerate(cands, 1):
        if kind_of(c, objects) in TRUE:
            hits += 1
            ap += hits / rank
    return ap / n_true if n_true else 0.0


def test_feedback_loop_improves_ranking_and_never_reproposes_labeled(world) -> None:
    store, objects = world
    n_true = sum(k in TRUE for k, _ in objects)
    easy_box = next(b for k, b in objects if k == "easy")
    ds = DiscoverySession(store, name="pools", params=SessionParams(min_score=0.6, max_area=None))

    ds.seed((easy_box[0] + 20, easy_box[1] + 20, easy_box[0] + 20, easy_box[1] + 20))  # one click
    r0 = ds.run()
    kinds0 = [kind_of(c, objects) for c in r0.candidates]
    assert {"easy", "water", "hard"} <= set(
        kinds0
    )  # seed alone retrieves everything incl. the confuser
    ap0 = average_precision(
        r0.candidates, objects, n_true - 1
    )  # the seed object itself is excluded
    # the confuser really does outrank the hard positives at first
    first_water = kinds0.index("water")
    assert first_water < kinds0.index("hard")

    # the "user" labels the first three water candidates negative and the first hard one positive
    water_ids = [c.id for c in r0.candidates if kind_of(c, objects) == "water"][:3]
    hard_ids = [c.id for c in r0.candidates if kind_of(c, objects) == "hard"][:1]
    ds.label(water_ids, "neg")
    ds.label(hard_ids, "pos")
    r1 = ds.run()
    kinds1 = [kind_of(c, objects) for c in r1.candidates]
    ap1 = average_precision(r1.candidates, objects, n_true - 1 - len(hard_ids))

    assert ap1 > ap0, (ap0, ap1)
    assert "water" not in kinds1[: kinds1.index("hard")] if "hard" in kinds1 else True
    assert kinds1.count("water") < kinds0.count("water")  # confusers fall below the threshold
    labeled = set(water_ids) | set(hard_ids)
    assert not labeled & {c.id for c in r1.candidates}  # labelled objects never reappear
    assert [i.index for i in ds.session.iterations] == [0, 1]
    assert (ds.session.iterations[1].n_pos, ds.session.iterations[1].n_neg) == (2, 3)
    assert ds.session.counts() == {"pos": 2, "neg": 3, "uncertain": 0}


def test_requires_a_positive_and_valid_candidate_ids(world) -> None:
    store, objects = world
    ds = DiscoverySession(store)
    with pytest.raises(ValueError, match="positive"):
        ds.run()
    with pytest.raises(RuntimeError):
        ds.label(["x"], "pos")
    ds.seed((200, 200, 200, 200))
    ds.run()
    with pytest.raises(KeyError):
        ds.label(["not-a-candidate"], "pos")


def test_uncertain_labels_hide_candidates_but_do_not_shape_the_query(world) -> None:
    store, objects = world
    easy_box = next(b for k, b in objects if k == "easy")
    ds = DiscoverySession(store, params=SessionParams(max_area=None))
    ds.seed((easy_box[0], easy_box[1], easy_box[0], easy_box[1]))
    r0 = ds.run()
    target = r0.candidates[0].id
    ds.label([target], "uncertain")
    r1 = ds.run()
    assert target not in {c.id for c in r1.candidates}
    assert r1.iteration.n_uncertain == 1 and r1.iteration.n_pos == 1
    # the query is unchanged, so the remaining candidates and their scores are identical
    assert [c.id for c in r1.candidates] == [c.id for c in r0.candidates if c.id != target]


def test_discover_is_stateless_and_deterministic(world) -> None:
    store, objects = world
    ds = DiscoverySession(store, params=SessionParams(max_area=None))
    ds.seed((objects[0][1][0], objects[0][1][1], objects[0][1][2], objects[0][1][3]))
    a = discover(store, ds.session.annotations, ds.session.params)
    b = discover(store, ds.session.annotations, ds.session.params)
    assert [c.id for c in a.candidates] == [c.id for c in b.candidates]
    assert a.iteration.threshold == 0.6 and a.iteration.n_hits > 0


def test_labelled_candidates_keep_their_hit_patches(world) -> None:
    store, objects = world
    ds = DiscoverySession(store, params=SessionParams(max_area=None))
    x0, y0, x1, y1 = next(b for k, b in objects if k == "easy")
    ds.seed((x0, y0, x0, y0))
    r = ds.run()
    c = r.candidates[0]
    (a,) = ds.label([c.id], "pos")
    assert a.patches == list(c.patches) and len(a.patches) == c.area and a.source == "candidate"
    ds.run()  # the loop uses the patch set (no error, labelled candidate not re-proposed)
    assert c.id not in {k.id for k in ds.last.candidates}


# --- Phase 2: classifier, selection modes, comparison ------------------------------------------------
def _seeded(world, **params):
    store, objects = world
    easy = next(b for k, b in objects if k == "easy")
    ds = DiscoverySession(store, params=SessionParams(max_area=None, **params))
    ds.seed((easy[0], easy[1], easy[0], easy[1]))
    return ds, objects


def test_auto_retriever_falls_back_to_prototype_until_two_per_class(world) -> None:
    ds, objects = _seeded(world)
    r = ds.run()
    assert r.iteration.info["retriever"] == "prototype" and r.iteration.info["fell_back"] is True
    water = [c.id for c in r.candidates if kind_of(c, objects) == "water"][:3]
    ds.label(water[:1], "neg")
    assert ds.run().iteration.info["retriever"] == "prototype"  # 1 pos, 1 neg: still too few
    ds.last = r  # label further candidates of the first run (later runs no longer list them)
    hard = [c.id for c in r.candidates if kind_of(c, objects) == "hard"][:1]
    ds.label(hard, "pos")
    ds.label(water[1:2], "neg")
    r = ds.run()  # 2 pos, 2 neg -> the classifier takes over
    assert r.iteration.info["retriever"] == "logistic" and r.iteration.info["fell_back"] is False
    assert {"n_pos", "n_neg", "n_bg", "train_ms", "converged"} <= set(r.iteration.info)
    assert r.iteration.info["train_ms"] < 5000 and r.iteration.info["converged"]


def test_forced_logistic_works_with_a_single_positive_and_forced_prototype_ignores_labels_count(
    world,
) -> None:
    ds, objects = _seeded(world, retriever="logistic")
    r = ds.run()  # 1 positive, background-only negatives
    assert r.iteration.info["retriever"] == "logistic" and len(r.candidates) > 0
    assert r.iteration.threshold == 0.5  # probability boundary
    ds.session.params.retriever = "prototype"
    assert ds.run().iteration.info["retriever"] == "prototype"


def test_classifier_ranking_beats_prototype_after_feedback(world) -> None:
    store, objects = world
    n_true = sum(k in TRUE for k, _ in objects)
    ds, _ = _seeded(world, min_prob=0.5)
    r0 = ds.run()
    ds.label([c.id for c in r0.candidates if kind_of(c, objects) == "water"][:3], "neg")
    ds.label([c.id for c in r0.candidates if kind_of(c, objects) == "hard"][:3], "pos")
    res = {name: ds.run() if False else None for name in ("prototype", "logistic")}
    from satfinder.app.session_service import compare

    cmp = compare(store, ds.session.annotations, ds.session.params)
    n_target = n_true - 1 - 3
    ap_p = average_precision(cmp.prototype.candidates, objects, n_target)
    ap_l = average_precision(cmp.logistic.candidates, objects, n_target)
    assert ap_l >= ap_p - 1e-9 and ap_l > 0.9, (ap_p, ap_l)
    assert min(cmp.agreement.values()) >= 0 and max(cmp.agreement.values()) <= 1
    assert cmp.rank_correlation is None or -1 <= cmp.rank_correlation <= 1
    assert all(
        i < len(cmp.prototype.candidates) and j < len(cmp.logistic.candidates) for i, j in cmp.pairs
    )
    assert len({j for _, j in cmp.pairs}) == len(cmp.pairs)  # one-to-one matching
    del res


def test_every_selection_mode_is_nms_clean_and_never_reproposes_labeled(world) -> None:
    import math

    ds, objects = _seeded(world, max_candidates=8, selection="top")
    r = ds.run()
    labeled_ids = [c.id for c in r.candidates[:2]]
    ds.label(labeled_ids, "uncertain")
    for mode in ("top", "uncertain", "diverse"):
        ds.session.params.selection = mode
        res = ds.run()
        cs = res.candidates
        assert 0 < len(cs) <= 8 and res.iteration.info["selection"] == mode
        assert not set(labeled_ids) & {c.id for c in cs}
        for i, a in enumerate(cs):
            for b in cs[i + 1 :]:
                assert math.hypot(a.cx - b.cx, a.cy - b.cy) >= ds.session.params.min_distance_px


def test_diverse_mode_is_more_diverse_and_uncertain_mode_is_closer_to_the_boundary(world) -> None:
    from satfinder.retrieval.selection import candidate_vectors, mean_pairwise_distance

    store, objects = world
    got = {}
    for mode in ("top", "uncertain", "diverse"):
        ds, _ = _seeded(world, max_candidates=6, selection=mode)
        got[mode] = ds.run()
    div = lambda r: mean_pairwise_distance(candidate_vectors(r.candidates, store))  # noqa: E731
    assert div(got["diverse"]) > div(got["top"])
    boundary = got["top"].iteration.info["boundary"]
    dist = lambda r: np.mean([abs(c.mean - boundary) for c in r.candidates])  # noqa: E731
    assert dist(got["uncertain"]) < dist(got["top"])
    assert kind_of(got["top"].candidates[0], objects) == "easy"  # exploit: the best match first


def test_discover_with_a_given_scorer_does_not_train_and_matches_training(world) -> None:
    from satfinder.annotations.models import Annotation
    from satfinder.app.session_service import train_logistic

    store, objects = world
    boxes = {k: [b for kk, b in objects if kk == k] for k in ("easy", "water", "hard")}
    anns = [
        Annotation(box=boxes["easy"][0], label="pos"),
        Annotation(box=boxes["hard"][0], label="pos"),
    ]
    anns += [Annotation(box=b, label="neg") for b in boxes["water"][:2]]
    params = SessionParams(max_area=None, retriever="logistic")
    trained = discover(store, anns, params)
    given = discover(store, anns, params, scorer=train_logistic(store, anns, params))
    assert "train_ms" in trained.iteration.info and "train_ms" not in given.iteration.info
    assert (
        given.iteration.info["retriever"] == "logistic" and given.iteration.info["trained"] is False
    )
    assert [c.id for c in given.candidates] == [c.id for c in trained.candidates]
    assert [c.score for c in given.candidates] == pytest.approx(
        [c.score for c in trained.candidates]
    )
