"""Interchangeable embedding codecs (fp16, int8, PCA, ...), composed into pipelines from YAML specs."""

from satfinder.features.codecs.pipeline import CodecPipeline, build_codec, load_spec

__all__ = ["CodecPipeline", "build_codec", "load_spec"]
