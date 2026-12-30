"""Tests for `workflow.velocity_model`, the realisation's NZCVM layers as a query."""

import dataclasses
import shutil
from pathlib import Path

import numpy as np
import pyproj
import pytest
import shapely
from nzcvm.config.layers.backus import BackusAveragedLayerConfig
from nzcvm.config.layers.offshore import OffshoreBasinConfig
from nzcvm.models.surface import Surface

from workflow import velocity_model
from workflow.crs import DEFAULT_CRS
from workflow.realisations import NZCVMSettings

# Inland in NZCVM's synthetic world, west of its coastline.
EASTING, NORTHING = pyproj.Transformer.from_crs(
    4326, DEFAULT_CRS, always_xy=True
).transform(172.2, -43.6)


@pytest.fixture(scope="module")
def query(nzcvm_settings: NZCVMSettings) -> velocity_model.PointQuery:
    """The default layers, less Backus averaging, around the inland point."""
    return velocity_model.point_query(
        nzcvm_settings,
        DEFAULT_CRS,
        shapely.Point(EASTING, NORTHING).buffer(5000.0),
        exclude=(BackusAveragedLayerConfig,),
    )


def test_layers_exclude_by_type(nzcvm_settings: NZCVMSettings) -> None:
    """Excluding a layer type drops it and keeps the rest."""
    kept = velocity_model.layers(nzcvm_settings, (BackusAveragedLayerConfig,))
    assert len(kept) == len(nzcvm_settings.layers) - 1
    assert not any(isinstance(layer, BackusAveragedLayerConfig) for layer in kept)


def test_layers_refuse_an_empty_pipeline(nzcvm_settings: NZCVMSettings) -> None:
    """A pipeline with no layers left is refused."""
    with pytest.raises(ValueError, match="at least one"):
        velocity_model.layers(dataclasses.replace(nzcvm_settings, layers=[]))


# Layer bottoms (m) of the Cant1D_v2 1D model, the offshore profile of NZVM
# (Velocity-Model `EPtomo2010subMod.c`) and velocity_modelling
# (`DEFAULT_OFFSHORE_1D_MODEL`). Its `.fd_modfile` gives each layer's bottom
# depth in km, not its thickness.
CANT1D_V2_BOTTOM_DEPTHS = [
    50, 100, 150, 200, 300, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000,
    2200, 2400, 2600, 2800, 3000, 3200, 3400, 3600, 3800, 4000, 4200, 4400,
    4600, 4800, 5000, 8000, 12000, 27000, 39000, 9999999,
]  # fmt: skip


def test_offshore_profile_is_cant1d_v2(nzcvm_settings: NZCVMSettings) -> None:
    """The offshore layer's `bottom_depth`s are Cant1D_v2's layer bottoms.

    nzcvm reads `bottom_depth` as the depth of each layer's base, so these are
    the model file's depths in metres, not a running sum of them.
    """
    (offshore,) = (
        layer
        for layer in nzcvm_settings.layers
        if isinstance(layer, OffshoreBasinConfig)
    )
    assert [layer.bottom_depth for layer in offshore.model] == CANT1D_V2_BOTTOM_DEPTHS


def test_query_reads_a_column(query: velocity_model.PointQuery) -> None:
    """Down a column, shaped as a grid, the synthetic tomography gets faster and
    denser. Points in the air read the ground beneath them, where the clamp's
    500 m/s floor holds."""
    elevations = np.array([-5000.0, -4000.0, *np.linspace(2000.0, 20000.0, 10)])
    shape = (3, 4)
    qualities = query(
        np.full(shape, EASTING), np.full(shape, NORTHING), elevations.reshape(shape)
    )
    assert all(values.shape == shape for values in qualities.values())
    vs, rho = qualities["vs"].ravel(), qualities["rho"].ravel()
    assert vs[0] == vs[1] >= 500.0
    assert np.all(np.diff(vs[2:]) > 0.0)
    assert np.all(np.diff(rho[2:]) > 0.0)


def test_query_reads_the_surface_once(
    nzcvm_settings: NZCVMSettings, tmp_path: Path
) -> None:
    """A query inside its geometry does not go back to the DEM on disk."""
    dem = shutil.copytree(nzcvm_settings.surface, tmp_path / "dem.zarr")
    query = velocity_model.point_query(
        dataclasses.replace(nzcvm_settings, surface=dem),
        DEFAULT_CRS,
        shapely.Point(EASTING, NORTHING).buffer(5000.0),
        exclude=(BackusAveragedLayerConfig,),
        below_ground=True,
    )
    east = EASTING + np.linspace(-4000.0, 4000.0, 5)
    north, depth = np.full(5, NORTHING), np.full(5, 1000.0)
    before = query(east, north, depth)
    shutil.rmtree(dem)
    np.testing.assert_array_equal(query(east, north, depth)["vs"], before["vs"])


def test_query_below_ground_hangs_from_the_topography(
    nzcvm_settings: NZCVMSettings, query: velocity_model.PointQuery
) -> None:
    """Depth below the ground reads the rock at the ground's elevation plus that
    depth, which inland, above sea level, is shallower than the same number read as
    elevation."""
    below = velocity_model.point_query(
        nzcvm_settings,
        DEFAULT_CRS,
        shapely.Point(EASTING, NORTHING).buffer(5000.0),
        exclude=(BackusAveragedLayerConfig,),
        below_ground=True,
    )
    ground = Surface.load(nzcvm_settings.surface).transform(
        np.array([EASTING]), np.array([NORTHING]), extrapolate=True
    )
    assert ground[0] < -100.0  # elevations are positive down
    depths = np.array([100.0, 1000.0, 5000.0])
    e, n = np.full(3, EASTING), np.full(3, NORTHING)
    for name in ("vs", "rho"):
        np.testing.assert_allclose(
            below(e, n, depths)[name], query(e, n, ground + depths)[name], rtol=1e-6
        )
    assert not np.allclose(below(e, n, depths)["vs"], query(e, n, depths)["vs"])
