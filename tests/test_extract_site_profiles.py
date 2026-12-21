"""Tests for `workflow.scripts.extract_site_profiles`, on NZCVM's synthetic data."""

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapely
import xarray as xr
from nzcvm.config.layers import LayerConfig
from nzcvm.config.layers.backus import BackusAveragedLayerConfig
from nzcvm.config.layers.clamp import ClampLayerConfig

from workflow import defaults, sites, velocity_model
from workflow.bounding_box import BoundingBox
from workflow.crs import DEFAULT_CRS, wgs_depth_to_projected
from workflow.realisations import (
    DomainParameters,
    NZCVMSettings,
    RealisationMetadata,
)
from workflow.scripts.extract_site_profiles import extract_site_profiles

# Not in name order. The last is offshore in NZCVM's synthetic world.
STATIONS = pd.DataFrame(
    {"latitude": [-43.6, -43.5, -43.7], "longitude": [172.2, 172.4, 173.0]},
    index=pd.Index(["ZULU", "ALFA", "MIKE"], name=sites.INDEX),
)
# Not a round number, to keep the Backus samples off the offshore model's layer
# interfaces, where float32 rounding picks the side.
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

    table = STATIONS.reindex(columns=list(sites.COLUMNS), fill_value=1.0)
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
    settings: NZCVMSettings, depths: np.ndarray, *exclude: type[LayerConfig]
) -> dict[str, np.ndarray]:
    """NZCVM, less the excluded layers, at depths below every station.

    Each component has the shape (station, *depths.shape).
    """
    points = wgs_depth_to_projected(STATIONS.to_numpy())
    query = velocity_model.point_query(
        settings,
        DEFAULT_CRS,
        shapely.MultiPoint(points),
        exclude=exclude,
        below_ground=True,
    )
    x, y = points.T.reshape(2, -1, *(1,) * depths.ndim)
    return query(x, y, depths[np.newaxis])


def test_layout(profiles: xr.Dataset) -> None:
    """Stations keep their names and order, on a regular depth grid from the surface."""
    assert profiles["vs"].dims == profiles["rho"].dims == ("station", "depth")
    assert profiles["station"].to_numpy().tolist() == STATIONS.index.tolist()
    for name in STATIONS:
        np.testing.assert_array_equal(profiles[name], STATIONS[name])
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
    rock = _rock_under_stations(
        nzcvm_settings,
        top[:, np.newaxis] + thickness[:, np.newaxis] * fractions,
        BackusAveragedLayerConfig,
        ClampLayerConfig,
    )

    rho = rock["rho"].mean(axis=-1)
    compliance = (1 / (rock["rho"] * rock["vs"] ** 2)).mean(axis=-1)
    vs = 1 / np.sqrt(compliance * rho)

    min_vs = 500.0  # the default clamp's
    clamped = vs < min_vs
    assert clamped[:, 0].any() and not clamped.all()
    assert profiles["vs"].to_numpy() == pytest.approx(np.maximum(vs, min_vs), rel=1e-3)
    # The clamp replaces the density where it raises Vs.
    assert profiles["rho"].to_numpy()[~clamped] == pytest.approx(
        rho[~clamped], rel=1e-3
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
    rock = _rock_under_stations(settings, DEPTHS)
    for name in ("vs", "rho"):
        assert profiles[name].to_numpy() == pytest.approx(rock[name], rel=1e-3)
