"""Tests for `workflow.nzcvm_medium`, NZCVM as the medium of the HF simulation."""

import gc
import multiprocessing
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import shapely
from hypothesis import given, settings
from hypothesis import strategies as st
from nzcvm.config.layers.backus import BackusAveragedLayerConfig

import hf_simulation
from workflow import nzcvm_medium, velocity_model
from workflow.crs import DEFAULT_CRS, transformers
from workflow.realisations import NZCVMSettings

LONGITUDES = st.floats(171.8, 172.4)
LATITUDES = st.floats(-43.8, -43.3)
PLACES = st.lists(st.tuples(LONGITUDES, LATITUDES), min_size=1, max_size=5, unique=True)
STEPS_KM = st.sampled_from([1.1, 2.5])


def make_sources(
    longitude: float = 172.1, latitude: float = -43.5, depth_km: float = 10.0
) -> hf_simulation.Sources:
    """Two sources, 5 km apart in depth."""
    return hf_simulation.Sources(
        longitude_deg=np.full(2, longitude),
        latitude_deg=np.full(2, latitude),
        depth_km=np.array([depth_km, depth_km + 5.0]),
        area_km2=np.array(4.0),
        strike_deg=np.array(40.0),
        dip_deg=np.array(60.0),
        rake_deg=np.array(90.0),
        moment_n_m=np.array(1e17),
        rupture_time_s=np.array(0.0),
        rupture_speed_fraction=np.array(0.8),
        stress_drop_bars=np.array(50.0),
    )


def sample(
    nzcvm_settings: NZCVMSettings,
    places: list[tuple[float, float]],
    step_km: float = 5.0,
    num_threads: int = 1,
    sources: hf_simulation.Sources | None = None,
) -> nzcvm_medium.SharedGridMedium:
    longitude, latitude = np.array(places).T
    return nzcvm_medium.sample_medium(
        nzcvm_settings,
        DEFAULT_CRS,
        sources or make_sources(),
        longitude,
        latitude,
        step_km,
        num_threads,
    )


@pytest.fixture(scope="module")
def query(nzcvm_settings: NZCVMSettings) -> velocity_model.PointQuery:
    """NZCVM itself, over more ground than any grid here."""
    return velocity_model.point_query(
        nzcvm_settings,
        DEFAULT_CRS,
        shapely.box(1.4e6, 5.1e6, 1.6e6, 5.25e6),
        exclude=(BackusAveragedLayerConfig,),
        below_ground=True,
    )


def assert_is_nzcvm(
    query: velocity_model.PointQuery, points_km: np.ndarray, *values: np.ndarray
) -> None:
    """Compare slowness, density and Qs, if given, with NZCVM's.

    NZCVM steps at some of the grid's depths, where either side is right.
    """
    east, north, depth = 1000.0 * points_km
    sides = [query(east, north, depth + shift) for shift in (-0.01, 0.0, 0.01)]
    for value, name in zip(values, ("vs", "rho", "qs")):
        found = np.stack([side[name] for side in sides])
        ours = {"vs": 1000.0 / value, "rho": 1000.0 * value, "qs": value}[name]
        assert np.all(ours <= found.max(axis=0) * (1.0 + 1e-5)), name
        assert np.all(ours >= found.min(axis=0) * (1.0 - 1e-5)), name


@settings(max_examples=15, deadline=None)
@given(
    places=PLACES,
    longitude=LONGITUDES,
    latitude=LATITUDES,
    depth_km=st.floats(0.5, 230.0),
    step_km=STEPS_KM,
    num_threads=st.integers(1, 4),
    columns_per_query=st.integers(50, 5000),
)
def test_medium_is_nzcvm_around_the_sources_and_stations(
    nzcvm_settings: NZCVMSettings,
    query: velocity_model.PointQuery,
    places: list[tuple[float, float]],
    longitude: float,
    latitude: float,
    depth_km: float,
    step_km: float,
    num_threads: int,
    columns_per_query: int,
) -> None:
    """However the grid is split into queries and threads, each value is the one that
    NZCVM gives at that point."""
    rupture = make_sources(longitude, latitude, depth_km)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(nzcvm_medium, "COLUMNS_PER_QUERY", columns_per_query)
        medium = sample(nzcvm_settings, places, step_km, num_threads, rupture)

    nx, ny, _ = medium.slowness_s_km.shape
    east = medium.corner_km[0] + step_km * np.arange(nx)
    north = medium.corner_km[1] + step_km * np.arange(ny)
    to_grid, _ = transformers(DEFAULT_CRS)
    station_m = np.stack(to_grid.transform(*np.array(places).T))
    source_m = np.stack(to_grid.transform(longitude, latitude))[:, None]
    outline = np.concatenate([station_m, source_m], axis=1) / 1000.0
    for line, inside in zip((east, north), outline):
        assert line[0] <= inside.min() - nzcvm_medium.MARGIN_KM
        assert line[-1] >= inside.max() + nzcvm_medium.MARGIN_KM
    assert medium.depth_km[0] == 0.0
    assert medium.depth_km[-1] >= depth_km + 5.0 + nzcvm_medium.MARGIN_KM

    points = np.stack(np.meshgrid(east, north, medium.depth_km, indexing="ij"))
    assert_is_nzcvm(
        query, points, medium.slowness_s_km, medium.density_g_cm3, medium.qs
    )
    assert list(medium.columns) == places
    for (x, y), column in zip(station_m.T / 1000.0, medium.columns.values()):
        points = np.stack(np.broadcast_arrays(x, y, column.depth_km))
        assert_is_nzcvm(query, points, column.slowness_s_km, column.density_g_cm3)


@settings(max_examples=10, deadline=None)
@given(places=PLACES, more=PLACES, step_km=STEPS_KM)
def test_more_stations_extend_the_grid_and_do_not_move_it(
    nzcvm_settings: NZCVMSettings,
    places: list[tuple[float, float]],
    more: list[tuple[float, float]],
    step_km: float,
) -> None:
    some = sample(nzcvm_settings, places, step_km)
    every = sample(nzcvm_settings, list(dict.fromkeys(places + more)), step_km)

    offset = (np.array(some.corner_km) - every.corner_km) / step_km
    i, j = np.round(offset).astype(int)
    assert offset == pytest.approx([i, j], abs=1e-6)
    assert i >= 0 and j >= 0
    nx, ny, _ = some.slowness_s_km.shape
    np.testing.assert_allclose(
        every.slowness_s_km[i : i + nx, j : j + ny], some.slowness_s_km, rtol=1e-6
    )


PLACE = (172.0, -43.6)
FREQUENCY_HZ = np.geomspace(0.1, 50.0, 8)

_medium: nzcvm_medium.SharedGridMedium


def _keep(medium: nzcvm_medium.SharedGridMedium) -> None:
    global _medium
    _medium = medium


def _answers(medium: nzcvm_medium.SharedGridMedium) -> list[np.ndarray]:
    """Everything that a simulation asks of a medium."""
    rupture, station = make_sources(), hf_simulation.Station(*PLACE, 0.045, 0.6)
    rays = medium.trace(rupture, station)
    return [
        *medium.properties_at(rupture),
        rays.length_km,
        rays.time_s,
        rays.t_star_s,
        rays.azimuth_rad,
        rays.takeoff_rad,
        medium.site_gain(rupture, station, FREQUENCY_HZ),
    ]


def _worker_answers() -> list[np.ndarray]:
    return _answers(_medium)


@pytest.mark.parametrize("start_method", ["forkserver", "spawn"])
def test_a_worker_reads_the_memory_of_the_process_that_sampled_it(
    nzcvm_settings: NZCVMSettings, start_method: str
) -> None:
    """A worker gives the same answers. When the memory changes, so do the worker's
    answers, so it has no copy."""
    medium = sample(nzcvm_settings, [PLACE, (172.3, -43.4)])
    context = multiprocessing.get_context(start_method)
    with ProcessPoolExecutor(1, context, _keep, (medium,)) as pool:
        before = _answers(medium)
        for answer, expected in zip(
            pool.submit(_worker_answers).result(), before, strict=True
        ):
            np.testing.assert_array_equal(answer, expected)

        np.frombuffer(medium.memory, np.float32)[:] *= 2.0
        for answer, expected, old in zip(
            pool.submit(_worker_answers).result(),
            _answers(medium),
            before,
            strict=True,
        ):
            np.testing.assert_array_equal(answer, expected)
        speed, density, *_ = pool.submit(_worker_answers).result()
        np.testing.assert_allclose(speed, before[0] / 2.0, rtol=1e-6)
        np.testing.assert_allclose(density, before[1] * 2.0, rtol=1e-6)


def test_the_medium_is_never_copied_to_a_running_worker(
    nzcvm_settings: NZCVMSettings,
) -> None:
    medium = sample(nzcvm_settings, [PLACE])
    context = multiprocessing.get_context("forkserver")
    with (
        ProcessPoolExecutor(1, context) as pool,
        pytest.raises(RuntimeError, match="inheritance"),
    ):
        pool.submit(_answers, medium).result()


def test_the_medium_cannot_be_changed_by_a_reader(
    nzcvm_settings: NZCVMSettings,
) -> None:
    """A write by one worker would change the ground for all of them."""
    medium = sample(nzcvm_settings, [PLACE])
    column = medium.columns[PLACE]
    for values in (
        medium.slowness_s_km,
        medium.density_g_cm3,
        medium.qs,
        column.slowness_s_km,
    ):
        with pytest.raises(ValueError, match="read-only"):
            values[...] = 1.0


def test_the_memory_has_no_file_and_goes_with_the_medium(
    nzcvm_settings: NZCVMSettings, shared_memory: Callable[[], set[str]]
) -> None:
    """There is nothing to delete, even if the process is killed."""

    def files() -> set[Path]:
        return {
            path
            for root in ("/dev/shm", tempfile.gettempdir())
            for path in Path(root).glob("pym-*")
        }

    files_before, memory_before = files(), shared_memory()
    # Several megabytes. Python keeps smaller blocks to use again.
    medium = sample(nzcvm_settings, [PLACE], step_km=0.5)
    assert files() == files_before
    assert shared_memory() > memory_before
    del medium
    gc.collect()
    assert shared_memory() == memory_before


def test_a_failed_query_is_not_left_as_a_hole_in_the_grid(
    nzcvm_settings: NZCVMSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A thread's error stops the sampling, or its columns would stay zero."""

    def column_query(*_: object, **__: object) -> velocity_model.ColumnQuery:
        def query(
            x: np.ndarray, y: np.ndarray, depth: np.ndarray
        ) -> dict[str, np.ndarray]:
            if len(x) == 1:
                raise OSError("the model went away")
            shape = len(x), len(depth)
            return {name: np.full(shape, 1000.0) for name in ("vs", "rho", "qs")}

        return query

    monkeypatch.setattr(velocity_model, "column_query", column_query)
    # The one station's column is the only query of one column.
    with pytest.raises(OSError, match="went away"):
        sample(nzcvm_settings, [PLACE], num_threads=2)
