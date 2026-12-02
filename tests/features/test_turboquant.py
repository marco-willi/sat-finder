import math

import numpy as np
import pytest

from satfinder.features.codecs import build_codec
from satfinder.features.codecs.turboquant import (
    Rotate,
    TurboQuant,
    beta_pdf,
    lloyd_max_codebook,
    pack,
    unpack,
)


def unit_vectors(
    n: int, d: int, seed: int = 123
) -> np.ndarray:  # seed != Rotate's: data independent of Pi
    x = np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_beta_pdf_integrates_to_one_and_matches_the_normal_for_large_d() -> None:
    for d in (8, 64, 1024):
        t = np.linspace(-1, 1, 400001)
        assert np.trapezoid(beta_pdf(t, d), t) == pytest.approx(1.0, abs=1e-3)
    t = np.array([0.0, 0.02, 0.05])
    normal = np.exp(-(t**2) * 1024 / 2) * math.sqrt(1024 / (2 * math.pi))
    np.testing.assert_allclose(beta_pdf(t, 1024), normal, rtol=0.05)


@pytest.mark.parametrize("d", [256, 1024])
def test_codebook_matches_the_papers_centroids(d: int) -> None:
    # paper (Sec. 3.1): for large d the b=1 centroids are +-sqrt(2/pi)/sqrt(d) and the b=2 centroids
    # {+-0.453/sqrt(d), +-1.51/sqrt(d)}
    c1 = lloyd_max_codebook(d, 1)
    np.testing.assert_allclose(
        c1, [-math.sqrt(2 / math.pi / d), math.sqrt(2 / math.pi / d)], rtol=0.03
    )
    c2 = lloyd_max_codebook(d, 2)
    np.testing.assert_allclose(c2 * math.sqrt(d), [-1.51, -0.453, 0.453, 1.51], rtol=0.03)


def test_codebook_is_sorted_symmetric_and_sized() -> None:
    for bits in (1, 2, 3, 4, 6):
        c = lloyd_max_codebook(512, bits)
        assert len(c) == 2**bits and (np.diff(c) > 0).all()
        np.testing.assert_allclose(c, -c[::-1], atol=2e-4 / math.sqrt(512) * 10)


@pytest.mark.parametrize(("bits", "paper_mse"), [(1, 0.36), (2, 0.117), (3, 0.03), (4, 0.009)])
def test_mse_matches_the_papers_distortion(bits: int, paper_mse: float) -> None:
    """Theorem 1: D_mse = E||x - x~||^2 ~ 0.36, 0.117, 0.03, 0.009 for b = 1..4 (unit vectors)."""
    d = 512
    x = unit_vectors(2000, d)
    rot, tq = Rotate(0), TurboQuant(bits)
    rot.fit(x)
    tq.fit(x)
    y = rot.apply(x)
    xt = rot.inverse(tq.decode(tq.encode(y)))
    mse = float(((x - xt) ** 2).sum(axis=1).mean())
    assert mse == pytest.approx(paper_mse, rel=0.15)
    assert mse <= math.sqrt(3) * math.pi / 2 * 4.0**-bits + 1e-3  # the paper's upper bound


def test_rotation_is_orthogonal_and_preserves_geometry() -> None:
    x = unit_vectors(50, 64)
    r = Rotate(3)
    r.fit(x)
    np.testing.assert_allclose(r.pi @ r.pi.T, np.eye(64), atol=1e-5)
    y = r.apply(x)
    np.testing.assert_allclose(y @ y.T, x @ x.T, atol=1e-5)  # all inner products unchanged
    np.testing.assert_allclose(r.inverse(y), x, atol=1e-5)
    r2 = Rotate(3)
    r2.fit(x)
    np.testing.assert_array_equal(r.pi, r2.pi)  # deterministic from the seed
    r3 = Rotate(4)
    r3.fit(x)
    assert not np.allclose(r.pi, r3.pi)


@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("d", [8, 12, 33])
def test_pack_unpack_roundtrip(bits: int, d: int) -> None:
    idx = np.random.default_rng(bits * 100 + d).integers(0, 2**bits, size=(7, d)).astype(np.uint8)
    p = pack(idx, bits)
    assert p.shape[1] == math.ceil(d * bits / 8) or bits in (2, 4) or bits == 8
    np.testing.assert_array_equal(unpack(p, bits, d), idx)


def test_norms_are_kept_and_bytes_per_vector() -> None:
    x = unit_vectors(100, 64) * np.linspace(0.2, 5.0, 100, dtype=np.float32)[:, None]
    tq = TurboQuant(4)
    tq.fit(x)
    p = tq.encode(x)
    assert (
        p["data"].dtype == np.uint8
        and p["data"].shape == (100, 32)
        and p["norm"].dtype == np.float16
    )
    assert tq.bytes_per_vector(64) == 34
    np.testing.assert_allclose(
        np.linalg.norm(tq.decode(p), axis=1), np.linalg.norm(x, axis=1), rtol=0.1
    )
    assert (
        TurboQuant(3).bytes_per_vector(1024) == 384 + 2
        and TurboQuant(2).bytes_per_vector(1024) == 256 + 2
    )
    z = tq.decode(tq.encode(np.zeros((2, 64), np.float32)))
    assert z.shape == (2, 64) and not z.any()  # zero vectors stay zero


def test_inner_products_are_preserved_in_the_rotated_search_space() -> None:
    """Search runs on the dequantised *rotated* vectors: cosines must still match the original ones."""
    x = unit_vectors(300, 256)
    pipe = build_codec(
        {"id": "t", "stages": ["l2norm", {"rotate": {"seed": 0}}, {"tq": {"bits": 4}}]}
    ).fit(x)
    y = pipe.decode(pipe.encode(x))
    true = x @ x.T
    got = (y / np.linalg.norm(y, axis=1, keepdims=True)) @ (
        y / np.linalg.norm(y, axis=1, keepdims=True)
    ).T
    assert np.abs(got - true).mean() < 0.02
    assert np.corrcoef(got.ravel(), true.ravel())[0, 1] > 0.99
    q = x[0]
    top_true = set(np.argsort(-(x @ q))[:20])
    top_got = set(np.argsort(-(y @ pipe.decode(pipe.encode(q[None]))[0]))[:20])
    assert len(top_true & top_got) >= 16


@pytest.mark.parametrize("codec", ["tq2_1024", "tq3_1024", "tq4_1024", "pca256_tq4"])
def test_shipped_specs(codec: str) -> None:
    x = np.random.default_rng(0).standard_normal((3000, 128)).astype(np.float32)
    x = x * np.linspace(2, 0.2, 128) + 3
    pipe = build_codec(codec).fit(x)
    p = pipe.encode(x[:50])
    assert set(p) == {"data", "norm"} and pipe.decode(p).shape == (50, pipe.out_dim(128))
    assert pipe.bytes_per_vector(128) < 2 * 128
