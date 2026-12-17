"""Tests for `workflow.scripts.extract_site_profiles`, on NZCVM's synthetic data."""

import dataclasses
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import pytest
import shapely
import xarray as xr
from nzcvm.config.layers import LayerConfig
from nzcvm.config.layers.backus import BackusAveragedLayerConfig
from nzcvm.config.layers.clamp import ClampLayerConfig

from workflow import defaults, sites, velocity_model
from workflow.bounding_box import BoundingBox
from workflow.crs import DEFAULT_CRS
from workflow.realisations import (
    DomainParameters,
    NZCVMSettings,
    RealisationMetadata,
)
from workflow.scripts.extract_site_profiles import extract_site_profiles

# Not in name order. The last is offshore in NZCVM's synthetic world.
STATIONS = {"ZULU": (-43.6, 172.2), "ALFA": (-43.5, 172.4), "MIKE": (-43.7, 173.0)}
# Keeps the Backus samples off the offshore model's layer interfaces, where float32
# rounding picks the side.
RESOLUTION = 230.0
DEPTHS = RESOLUTION * np.arange(9)


def _extract(directory: Path, settings: NZCVMSettings) -> xr.Dataset:
    """Extract the stations' profiles with the given NZCVM settings."""
    realisation = directory / "realisation.json"
    RealisationMetadata(
        name="test", version="1", defaults_version=defaults.DefaultsVersion.v26_7_1Hz
    ).write_to_realisation(realisation)
    domain = BoundingBox.from_centroid_bearing_extents(
        centroid=np.array([-43.6, 172.5]), bearing=0.0, extent_x=100.0, extent_y=40.0
    )
    DomainParameters(domain=domain, depth=10.0, duration=10.0).write_to_realisation(
        realisation
    )
    settings.write_to_realisation(realisation)

    latitude, longitude = np.array(list(STATIONS.values())).T
    table = pd.DataFrame(
        {"latitude": latitude, "longitude": longitude},
        index=pd.Index(list(STATIONS), name=sites.INDEX),
    )
    table = table.reindex(columns=list(sites.COLUMNS), fill_value=1.0)
    sites.write_sites(table, directory / "stations.parquet")

    output = directory / "profiles.h5"
    extract_site_profiles(
        realisation,
        directory / "stations.parquet",
        output,
        depth=DEPTHS[-1],
        resolution=RESOLUTION,
    )
    return xr.load_dataset(output, engine="h5netcdf")


@pytest.fixture(scope="module")
def profiles(
    tmp_path_factory: pytest.TempPathFactory, nzcvm_settings: NZCVMSettings
) -> xr.Dataset:
    """The stations' profiles, with the default layers."""
    return _extract(tmp_path_factory.mktemp("profiles"), nzcvm_settings)


def _rock_under_stations(
    settings: NZCVMSettings, *exclude: type[LayerConfig]
) -> Callable[[np.ndarray], dict[str, np.ndarray]]:
    """Read NZCVM at depths below every station, less the excluded layers.

    The result takes depths of any shape, and returns arrays of shape
    (station, *depths).
    """
    latitude, longitude = np.array(list(STATIONS.values())).T
    x, y = pyproj.Transformer.from_crs(4326, DEFAULT_CRS, always_xy=True).transform(
        longitude, latitude
    )
    query = velocity_model.point_query(
        settings,
        DEFAULT_CRS,
        shapely.MultiPoint(np.column_stack((x, y))),
        exclude=exclude,
        below_ground=True,
    )

    def read(depths: np.ndarray) -> dict[str, np.ndarray]:
        column = (-1,) + (1,) * depths.ndim
        return query(x.reshape(column), y.reshape(column), depths[np.newaxis])

    return read


def test_layout(profiles: xr.Dataset) -> None:
    """Stations keep their names and order, on a regular depth grid from the surface."""
    assert profiles["vs"].dims == profiles["rho"].dims == ("station", "depth")
    assert profiles["station"].values.tolist() == list(STATIONS)
    np.testing.assert_array_equal(
        np.column_stack((profiles["latitude"], profiles["longitude"])),
        list(STATIONS.values()),
    )
    np.testing.assert_array_equal(profiles["depth"], DEPTHS)
    units = {name: profiles[name].attrs["units"] for name in ("vs", "rho", "depth")}
    assert units == {"vs": "m/s", "rho": "kg/m^3", "depth": "m"}


def test_samples_average_their_layer(
    profiles: xr.Dataset, nzcvm_settings: NZCVMSettings
) -> None:
    """Each sample is the Backus average of the rock half-way to its neighbours, with
    the surface sample's layer starting at the ground, and then the clamp."""
    (backus,) = (
        layer
        for layer in nzcvm_settings.layers
        if isinstance(layer, BackusAveragedLayerConfig)
    )
    top = np.maximum(DEPTHS - RESOLUTION / 2, 0.0)
    thickness = DEPTHS + RESOLUTION / 2 - top
    fractions = (np.arange(backus.samples) + 0.5) / backus.samples
    read = _rock_under_stations(
        nzcvm_settings, BackusAveragedLayerConfig, ClampLayerConfig
    )
    rock = read(top[:, np.newaxis] + thickness[:, np.newaxis] * fractions)

    rho = rock["rho"].mean(axis=-1)
    compliance = (1 / (rock["rho"] * rock["vs"] ** 2)).mean(axis=-1)
    vs = 1 / np.sqrt(compliance * rho)

    min_vs = 500.0
    clamped = vs < min_vs
    assert clamped[:, 0].any() and not clamped.all()
    np.testing.assert_allclose(profiles["vs"], np.maximum(vs, min_vs), rtol=1e-3)
    np.testing.assert_allclose(
        profiles["rho"].values[~clamped], rho[~clamped], rtol=1e-3
    )


def test_samples_are_point_values_without_backus(
    tmp_path: Path, nzcvm_settings: NZCVMSettings
) -> None:
    """Without a Backus layer, each sample is NZCVM's value at its depth."""
    settings = dataclasses.replace(
        nzcvm_settings,
        layers=velocity_model.layers(nzcvm_settings, (BackusAveragedLayerConfig,)),
    )
    profiles = _extract(tmp_path, settings)
    rock = _rock_under_stations(settings)(DEPTHS)
    for name in ("vs", "rho"):
        np.testing.assert_allclose(profiles[name], rock[name], rtol=1e-3)
