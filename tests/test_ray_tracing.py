"""Tests for `workflow.ray_tracing`, the 3-D medium of the HF simulation."""

import dataclasses
from collections.abc import Callable

import numpy as np
import pytest
import shapely
from numpy.typing import ArrayLike
from nzcvm.config.layers.backus import BackusAveragedLayerConfig

import hf_simulation
from workflow import ray_tracing, velocity_model
from workflow.crs import DEFAULT_CRS, transformers
from workflow.realisations import NZCVMSettings

CENTRE_KM = np.array([1500.0, 5200.0])
"""Easting and northing of the station, in Canterbury."""
LEVELS = np.concatenate([np.arange(0.0, 2.0, 0.05), np.arange(2.0, 61.0)])
FINE = np.arange(0.0, 60.001, 0.01)
"""Levels of the station's column."""

type Speed = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def make_medium(speed: Speed, half_width_km: float = 100.0) -> ray_tracing.GridMedium:
    """A medium from its speed at east, north (from the station) and depth, in km."""
    across = np.arange(-half_width_km, half_width_km + 1.0, 2.0)
    vs = speed(*np.meshgrid(across, across, LEVELS, indexing="ij"))
    return ray_tracing.GridMedium(
        crs=DEFAULT_CRS,
        corner_km=(CENTRE_KM[0] - half_width_km, CENTRE_KM[1] - half_width_km),
        step_km=2.0,
        depth_km=LEVELS,
        slowness_s_km=1.0 / vs,
        density_g_cm3=1.8 + 0.2 * vs,
        qs=50.0 * vs,
        columns={
            (STATION.longitude_deg, STATION.latitude_deg): make_column(
                speed(np.zeros_like(FINE), np.zeros_like(FINE), FINE)
            )
        },
    )


def make_column(vs: np.ndarray) -> ray_tracing.Column:
    return ray_tracing.Column(FINE, 1.0 / vs, 1.8 + 0.2 * vs)


def place(east_km: np.ndarray, north_km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude of positions given from the station."""
    _, to_wgs84 = transformers(DEFAULT_CRS)
    return to_wgs84.transform(
        1000.0 * (CENTRE_KM[0] + east_km), 1000.0 * (CENTRE_KM[1] + north_km)
    )


STATION = hf_simulation.Station(
    *map(float, place(np.array(0.0), np.array(0.0))), kappa_s=0.045, q_exponent=0.6
)


def make_sources(
    east_km: ArrayLike, north_km: ArrayLike, depth_km: ArrayLike
) -> hf_simulation.Sources:
    longitude, latitude = place(np.array(east_km), np.array(north_km))
    return hf_simulation.Sources(
        longitude_deg=longitude,
        latitude_deg=latitude,
        depth_km=np.array(depth_km),
        area_km2=np.array(4.0),
        strike_deg=np.array(40.0),
        dip_deg=np.array(60.0),
        rake_deg=np.array(90.0),
        moment_n_m=np.array(1e17),
        rupture_time_s=np.array(0.0),
        rupture_speed_fraction=np.array(0.8),
        stress_drop_bars=np.array(50.0),
    )


def crust(depth_km: np.ndarray) -> np.ndarray:
    """A speed that rises steeply near the surface, as NZCVM's does."""
    knots = [0.0, 0.1, 0.3, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0]
    return np.interp(
        depth_km, knots, [0.5, 0.6, 0.9, 1.6, 2.4, 3.0, 3.5, 3.8, 4.0, 4.7]
    )


def test_rays_are_circles_where_speed_grows_steadily_with_depth() -> None:
    """The far, shallow sources' rays go down before they come up."""
    surface, growth = 2.0, 0.1
    medium = make_medium(lambda east, north, depth: surface + growth * depth)
    range_km = np.array([3.0, 10.0, 20.0, 40.0, 70.0, 90.0])
    depth = np.array([3.0, 10.0, 15.0, 8.0, 3.0, 12.0])
    rays = medium.trace(make_sources(-range_km, np.zeros(6), depth), STATION)

    speed = surface + growth * depth
    chord = np.hypot(range_km, depth)
    time = np.arccosh(1.0 + (growth * chord) ** 2 / (2.0 * speed * surface)) / growth
    # Each circle's centre is where the speed would be zero, `along` from the source.
    rise, top = speed / growth, surface / growth
    along = (range_km**2 + top**2 - rise**2) / (2.0 * range_km)
    radius = np.hypot(along, rise)
    np.testing.assert_allclose(rays.time_s, time, rtol=0.005)
    np.testing.assert_allclose(
        rays.length_km, 2.0 * radius * np.arcsin(chord / (2.0 * radius)), rtol=0.01
    )
    takeoff = np.arctan2(rise, along)
    assert takeoff.min() < np.pi / 2 < takeoff.max()
    np.testing.assert_allclose(rays.takeoff_rad, takeoff, atol=np.radians(1.0))


def test_flat_ground_agrees_with_the_1d_model() -> None:
    """With no change sideways, the medium answers as thin `Layers` do."""
    step = 0.01
    middle = np.arange(step / 2, 60.0, step)
    vs = crust(middle)
    layers = hf_simulation.Layers(
        np.full(middle.size, step), vs, 1.8 + 0.2 * vs, 50.0 * vs
    )
    medium = make_medium(lambda east, north, depth: crust(depth))
    # Near enough that the quickest ray goes straight up, the only kind `Layers` has.
    sources = make_sources(
        [2.0, 0.0, -8.0, 14.0], [0.0, 8.0, 8.0, -14.0], [3.005, 10.005, 15.005, 20.005]
    )
    np.testing.assert_allclose(
        medium.properties_at(sources), layers.properties_at(sources), rtol=0.01
    )
    found, expected = medium.trace(sources, STATION), layers.trace(sources, STATION)
    for name, tolerance in (("length_km", 0.01), ("time_s", 0.01), ("t_star_s", 0.01)):
        np.testing.assert_allclose(
            getattr(found, name), getattr(expected, name), rtol=tolerance, err_msg=name
        )
    for name in ("azimuth_rad", "takeoff_rad"):
        turn = getattr(found, name) - getattr(expected, name)
        np.testing.assert_allclose(np.sin(turn), 0.0, atol=0.05, err_msg=name)
        assert np.all(np.cos(turn) > 0.0)
    frequency = np.geomspace(0.02, 50.0, 40)
    np.testing.assert_allclose(
        medium.site_gain(sources, STATION, frequency),
        layers.site_gain(sources, STATION, frequency),
        rtol=0.02,
    )
    time_to_30m = np.sum(step / vs[middle < 0.03])
    assert medium.columns[
        STATION.longitude_deg, STATION.latitude_deg
    ].vs30 == pytest.approx(30.0 / time_to_30m, rel=0.02)


def test_rays_swing_towards_faster_ground() -> None:
    """Speed grows to the north, so a ray going east bows north, and arrives sooner
    than along the straight line. Turned round, it takes the same time."""
    medium = make_medium(lambda east, north, depth: 3.0 + 0.02 * np.maximum(north, -50))
    source = make_sources([-60.0], [0.0], [10.0])
    straight = make_medium(lambda east, north, depth: np.full_like(depth, 3.0))
    rays, chord = medium.trace(source, STATION), straight.trace(source, STATION)
    # A circle of radius 3 / 0.02 = 150 km leaves its 61 km chord at 11.7 degrees.
    swing = np.degrees(rays.azimuth_rad - chord.azimuth_rad)
    np.testing.assert_allclose(swing, -11.7, atol=1.5)
    np.testing.assert_allclose(chord.time_s, np.hypot(60.0, 10.0) / 3.0, rtol=1e-3)
    assert rays.time_s[0] < chord.time_s[0]


def test_rays_dive_out_of_a_slow_basin() -> None:
    """From inside a slow layer, the quickest ray goes through the fast ground below,
    and not straight along the layer."""
    medium = make_medium(lambda east, north, depth: np.where(depth < 3.0, 1.0, 4.0))
    rays = medium.trace(make_sources([-60.0], [0.0], [1.5]), STATION)
    # Along the fast ground, and through 1.5 km and 3 km of the layer at the critical angle.
    quickest = 60.0 / 4.0 + 4.5 * np.sqrt(1.0 - 1.0 / 4.0**2)
    assert rays.time_s[0] == pytest.approx(quickest, rel=0.05)


def test_rays_survive_abrupt_changes() -> None:
    """Where the speed jumps eightfold between columns, no ray is slower than the
    straight line, and none leaves the region."""
    rng = np.random.default_rng(0)
    speeds = rng.choice([0.5, 1.0, 4.0], (101, 101, LEVELS.size))
    medium = make_medium(lambda east, north, depth: speeds)
    east, north = rng.uniform(-60.0, 60.0, (2, 50))
    depth = rng.uniform(1.0, 30.0, 50)
    rays = medium.trace(make_sources(east, north, depth), STATION)
    chord = np.hypot(np.hypot(east, north), depth)
    assert np.all(rays.time_s < chord / 0.5)
    assert np.all((rays.length_km >= 0.99 * chord) & (rays.length_km < 2.0 * chord))


def test_a_string_rests_where_its_pull_balances_the_force() -> None:
    rng = np.random.default_rng(0)
    tension, force = rng.uniform(0.1, 10.0, (5, 8)), rng.normal(size=(3, 5, 7))
    moved = np.pad(ray_tracing._rest(tension, force), ((0, 0), (0, 0), (1, 1)))
    np.testing.assert_allclose(-np.diff(tension * np.diff(moved)), force, atol=1e-10)


def test_sample_holds_nzcvm_and_does_not_move_with_the_stations(
    nzcvm_settings: NZCVMSettings,
) -> None:
    longitude, latitude = np.array([172.0, 172.3]), np.array([-43.6, -43.4])
    rupture = dataclasses.replace(
        make_sources([0.0], [0.0], [70.0]),
        longitude_deg=np.array([172.1]),
        latitude_deg=np.array([-43.5]),
    )
    medium = ray_tracing.sample_medium(
        nzcvm_settings, DEFAULT_CRS, rupture, longitude, latitude
    )
    assert medium.depth_km[0] == 0.0 and medium.depth_km[-1] >= 80.0
    assert medium.slowness_s_km.max() <= 1.0 / 0.5  # the clamp's 500 m/s, in s/km
    assert 1.5 < medium.density_g_cm3.min() < medium.density_g_cm3.max() < 4.0
    np.testing.assert_allclose(medium.qs, 50.0 / medium.slowness_s_km, rtol=1e-4)

    query = velocity_model.point_query(
        nzcvm_settings,
        DEFAULT_CRS,
        shapely.box(1.4e6, 5.1e6, 1.6e6, 5.25e6),
        exclude=(BackusAveragedLayerConfig,),
        below_ground=True,
    )
    east, north = transformers(DEFAULT_CRS)[0].transform(longitude[1], latitude[1])
    column = medium.columns[longitude[1], latitude[1]]
    under = query(np.array(east), np.array(north), 1000.0 * column.depth_km)
    np.testing.assert_allclose(1000.0 / column.slowness_s_km, under["vs"], rtol=1e-5)
    np.testing.assert_allclose(1000.0 * column.density_g_cm3, under["rho"], rtol=1e-5)

    more = ray_tracing.sample_medium(
        nzcvm_settings,
        DEFAULT_CRS,
        rupture,
        np.append(longitude, 171.95),
        np.append(latitude, -43.65),
    )
    offset = (np.array(medium.corner_km) - more.corner_km) / ray_tracing.STEP_KM
    i, j = offset.astype(int)
    np.testing.assert_array_equal(offset, [i, j])
    assert i > 0 and j > 0
    nx, ny, _ = medium.slowness_s_km.shape
    np.testing.assert_array_equal(
        more.slowness_s_km[i : i + nx, j : j + ny], medium.slowness_s_km
    )
