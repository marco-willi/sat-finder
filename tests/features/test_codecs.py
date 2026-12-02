import numpy as np
import pytest

from satfinder.features.codecs import CodecPipeline, build_codec
from satfinder.features.codecs.pipeline import CODEC_DIR
from satfinder.features.codecs.stages import FP16, PCA, Int8, L2Norm

D = 128


def embeddings(n: int = 3000, rank: int = 24, seed: int = 0) -> np.ndarray:
    """DINO-like features: a large common mean, a low-rank signal and a little noise."""
    rng = np.random.default_rng(seed)
    mixing = rng.standard_normal((rank, D)) * np.linspace(2.0, 0.2, rank)[:, None]
    x = (
        3.0 * rng.standard_normal(D)
        + rng.standard_normal((n, rank)) @ mixing
        + 0.05 * rng.standard_normal((n, D))
    )
    return (x * 5.8 / np.linalg.norm(x, axis=1).mean()).astype(np.float32)


def cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_l2norm_and_zero_vectors() -> None:
    x = np.array([[3.0, 4.0], [0.0, 0.0]], np.float32)
    y = L2Norm().apply(x)
    np.testing.assert_allclose(y, [[0.6, 0.8], [0.0, 0.0]])


def test_fp16_roundtrip_is_within_half_precision() -> None:
    x = embeddings()
    q = FP16()
    out = q.decode(q.encode(x))
    assert (
        out.dtype == np.float32 and np.abs(out - x).max() < 2e-2 and q.bytes_per_vector(D) == 2 * D
    )
    assert cos(out, x).min() > 0.99999


def test_int8_per_dimension_reconstructs_unit_vectors() -> None:
    x = unit(embeddings())
    q = Int8("dim")
    q.fit(x)
    p = q.encode(x)
    assert p["data"].dtype == np.int8 and set(p) == {"data"}
    assert cos(q.decode(p), x).mean() > 0.9995 and cos(q.decode(p), x).min() > 0.995
    assert q.bytes_per_vector(D) == D
    assert np.abs(p["data"]).max() <= 127


def test_int8_granularity_tradeoff() -> None:
    rng = np.random.default_rng(1)
    # dimensions of very different scale: per-dimension scales win
    x = rng.standard_normal((2000, 32)).astype(np.float32) * np.logspace(-2, 1, 32).astype(
        np.float32
    )
    by_dim, by_vec = Int8("dim", clip_quantile=1.0), Int8("vector")
    by_dim.fit(x)
    err = lambda q: float(np.abs(q.decode(q.encode(x)) - x).mean(0)[:8].mean())  # noqa: E731  (error on the small dims)
    assert err(by_dim) < 0.2 * err(by_vec)
    # vectors of very different norm: per-vector scales win (and cost 2 bytes)
    y = (
        rng.standard_normal((2000, 32)).astype(np.float32)
        * np.logspace(-2, 1, 2000, dtype=np.float32)[:, None]
    )
    by_dim.fit(y)

    def rel(q) -> float:
        return float(
            np.mean(np.linalg.norm(q.decode(q.encode(y)) - y, axis=1) / np.linalg.norm(y, axis=1))
        )

    assert rel(by_vec) < 0.2 * rel(by_dim)
    assert by_vec.bytes_per_vector(32) == 34
    assert by_vec.encode(y[:5])["scale"].dtype == np.float16


def test_pca_components_variance_and_reconstruction() -> None:
    x = embeddings(rank=24)
    p = PCA(dim=32)
    p.fit(x)
    gram = p.components @ p.components.T
    np.testing.assert_allclose(gram, np.eye(32), atol=1e-4)  # orthonormal rows
    ev = p.explained_variance_ratio_
    assert (
        np.diff(ev) <= 1e-7
    ).all() and 0.95 < ev.sum() <= 1.0  # a rank-24 signal fits in 32 components
    y = p.apply(x)
    assert y.shape == (len(x), 32)
    assert cos(p.inverse(y), x).min() > 0.995
    assert PCA(dim=500).out_dim(D) == D  # cannot exceed the input dimension
    low = PCA(dim=4)
    low.fit(x)
    assert (
        cos(low.inverse(low.apply(x)), x).mean() < cos(p.inverse(y), x).mean()
    )  # fewer components, worse


@pytest.mark.parametrize(
    ("codec", "bytes_d", "min_cos"), [("fp16_1024", 2.0, 0.99999), ("int8_1024", 1.0, 0.999)]
)
def test_shipped_specs_sizes_and_quality(codec: str, bytes_d: float, min_cos: float) -> None:
    x = embeddings()
    pipe = build_codec(codec).fit(x)
    assert pipe.bytes_per_vector(D) == pytest.approx(bytes_d * D, abs=0.5)
    assert (
        cos(pipe.reconstruct(pipe.encode(x)), unit(x) if codec != "fp16_1024" else x).mean()
        > min_cos
    )


def test_pca_pipeline_ratio_and_quality() -> None:
    x = embeddings()
    pipe = build_codec(
        {"id": "t", "stages": ["l2norm", {"pca": {"dim": 32}}, {"int8": {"granularity": "dim"}}]}
    ).fit(x)
    assert pipe.out_dim(D) == 32 and pipe.bytes_per_vector(D) == 32
    assert pipe.bytes_per_vector(D) == FP16().bytes_per_vector(D) / 8  # 8x smaller than fp16
    payload = pipe.encode(x)
    assert payload["data"].shape == (len(x), 32) and payload["data"].dtype == np.int8
    assert cos(pipe.reconstruct(payload), unit(x)).mean() > 0.98
    meta = pipe.meta()
    assert meta["out_dim"] == 32 and 0.9 < meta["pca_explained_variance"] <= 1.0


def test_save_load_reproduces_encoding_exactly(tmp_path) -> None:
    x = embeddings()
    pipe = build_codec(
        {"id": "t", "stages": ["l2norm", {"pca": {"dim": 16}}, {"int8": {"granularity": "dim"}}]}
    ).fit(x)
    pipe.save(tmp_path)
    again = CodecPipeline.load(tmp_path)
    np.testing.assert_array_equal(again.encode(x[:50])["data"], pipe.encode(x[:50])["data"])
    np.testing.assert_allclose(again.decode(pipe.encode(x[:50])), pipe.decode(pipe.encode(x[:50])))
    assert again.id == "t" and again.meta()["bytes_per_vector"] == 16


def test_pipeline_errors() -> None:
    with pytest.raises(AssertionError):
        build_codec("fp16_1024").encode(np.zeros((2, 8), np.float32))  # not fitted
    with pytest.raises(FileNotFoundError, match="known"):
        build_codec("nope")
    with pytest.raises(ValueError, match="quantizer"):
        build_codec({"id": "x", "stages": ["l2norm", {"pca": {"dim": 8}}]})
    with pytest.raises(ValueError, match="unknown transform"):
        build_codec({"id": "x", "stages": ["whiten", "fp16"]})


# debias specs load a D=1024 basis from the data dir (covered by tests/features/test_debias.py)
GENERIC_SPECS = [p for p in sorted(CODEC_DIR.glob("*.yaml")) if "debias" not in p.read_text()]


@pytest.mark.parametrize("path", GENERIC_SPECS, ids=lambda p: p.stem)
def test_every_yaml_spec_builds_fits_and_roundtrips(path) -> None:
    x = embeddings(n=1500)
    pipe = build_codec(path.stem).fit(x)
    assert pipe.id == path.stem
    payload = pipe.encode(x[:100])
    assert len(next(iter(payload.values()))) == 100 and pipe.decode(payload).shape == (
        100,
        pipe.out_dim(D),
    )
    assert pipe.bytes_per_vector(D) <= 2 * D
