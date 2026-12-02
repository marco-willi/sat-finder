"""Smoke tests: package imports and region configs load."""

import importlib

import pytest

from satfinder.config import REGIONS_DIR, check_region_layer, load_region

SUBPACKAGES = [
    "imagery",
    "features",
    "features.codecs",
    "retrieval",
    "proposals",
    "annotations",
    "app",
    "eval",
]


@pytest.mark.parametrize("sub", SUBPACKAGES)
def test_subpackages_import(sub: str) -> None:
    importlib.import_module(f"satfinder.{sub}")


@pytest.mark.parametrize("name", sorted(p.stem for p in REGIONS_DIR.glob("*.yaml")))
def test_regions_load(name: str) -> None:
    region = load_region(name)
    assert region.name == name
    assert 18 <= region.zoom <= 20  # z21 tiles exist but carry hardly any extra detail
    if name.startswith("vienna"):
        assert region.source.layer == "lb2024"  # v1's default "lb" now serves Orthofoto 2025
    assert f"z{region.zoom}" in name or region.zoom == 18  # non-default zooms are in the name


def test_region_layer_check() -> None:
    check_region_layer(load_region("vienna_pilot_inner_z19"), "lb2024")
    with pytest.raises(ValueError, match="graz_central"):
        check_region_layer(load_region("vienna_pilot_inner"), "bmaporthofoto30cm")


def test_unknown_region() -> None:
    with pytest.raises(FileNotFoundError):
        load_region("nope")
