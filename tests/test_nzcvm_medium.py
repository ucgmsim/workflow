"""Tests for `workflow.nzcvm_medium`, NZCVM as the medium of the HF simulation."""

import dataclasses
import multiprocessing
import tempfile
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
from workflow.scripts import hf_sim

LONGITUDES = st.floats(171.8, 172.4)
LATITUDES = st.floats(-43.8, -43.3)
PLACES = st.lists(st.tuples(LONGITUDES, LATITUDES), min_size=1, max_size=5, unique=True)
COMPONENTS = ("vs", "rho", "qs")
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
) -> hf_simulation.GridMedium:
    longitude, latitude = np.array(places).T
    # The medium keeps its files' contents after they are deleted.
    with tempfile.TemporaryDirectory() as directory:
        return nzcvm_medium.sample_medium(
            Path(directory),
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


def read_sides(
    query: velocity_model.PointQuery,
    east_km: np.ndarray,
    north_km: np.ndarray,
    depth_km: np.ndarray,
) -> dict[str, np.ndarray]:
    """Read slowness, density and Qs half a metre above, at and below each depth.

    NZCVM steps at some depths and elevations. It rounds positions to half a metre, which
    moves the ground a little, so either side of a step is right.
    """
    sides = [
        query(1000.0 * east_km, 1000.0 * north_km, 1000.0 * depth_km + shift)
        for shift in (-0.5, 0.0, 0.5)
    ]
    vs, rho, qs = (np.stack([side[name] for side in sides]) for name in COMPONENTS)
    return {"slowness_s_km": 1000.0 / vs, "density_g_cm3": rho / 1000.0, "qs": qs}


@settings(max_examples=15, deadline=None)
@given(
    places=PLACES,
    longitude=LONGITUDES,
    latitude=LATITUDES,
    depth_km=st.floats(0.5, 230.0),
    step_km=STEPS_KM,
    num_threads=st.integers(1, 4),
    points_per_query=st.integers(5_000, 500_000),
    seed=st.integers(0, 2**32),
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
    points_per_query: int,
    seed: int,
) -> None:
    """However the grid is split into queries and threads, each value is within what NZCVM
    has between the levels above and below, and the vertical travel time, t* and mass are
    NZCVM's. The stations' columns are NZCVM at their levels."""
    rupture = make_sources(longitude, latitude, depth_km)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(nzcvm_medium, "POINTS_PER_QUERY", points_per_query)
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
    # Two levels at or below the deepest source, and no more.
    assert np.count_nonzero(medium.depth_km >= rupture.depth_km.max()) == 2

    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, nx, 60), rng.integers(0, ny, 60)
    levels = medium.depth_km
    samples = nzcvm_medium.SAMPLES_KM[nzcvm_medium.SAMPLES_KM <= levels[-1]]
    found = read_sides(query, east[i, None], north[j, None], samples)
    ours = {name: getattr(medium, name)[i, j] for name in found}
    for name, values in found.items():
        for k in range(len(levels)):
            near = (samples >= levels[max(k - 1, 0)]) & (
                samples <= levels[min(k + 1, len(levels) - 1)]
            )
            lowest = values[..., near].min(axis=(0, 2))
            highest = values[..., near].max(axis=(0, 2))
            assert np.all(ours[name][:, k] >= lowest * (1.0 - 1e-3)), name
            assert np.all(ours[name][:, k] <= highest * (1.0 + 1e-3)), name
    for total in (
        lambda ground: ground["slowness_s_km"],
        lambda ground: ground["slowness_s_km"] / ground["qs"],
        lambda ground: ground["density_g_cm3"],
    ):
        # Either side of a step is right, and in a shallow grid one step is much of the sum.
        sides = total(found)
        summed = np.trapezoid(total(ours), levels)
        assert np.all(summed >= np.trapezoid(sides.min(axis=0), samples) * (1.0 - 1e-3))
        assert np.all(summed <= np.trapezoid(sides.max(axis=0), samples) * (1.0 + 1e-3))

    assert list(medium.columns) == places
    for (x, y), column in zip(station_m.T / 1000.0, medium.columns.values()):
        under = read_sides(query, np.array(x), np.array(y), column.depth_km)
        for name in ("slowness_s_km", "density_g_cm3"):
            values = getattr(column, name)
            assert np.all(values >= under[name].min(axis=0) * (1.0 - 1e-3)), name
            assert np.all(values <= under[name].max(axis=0) * (1.0 + 1e-3)), name


@settings(max_examples=15, deadline=None)
@given(
    places=PLACES,
    longitude=LONGITUDES,
    latitude=LATITUDES,
    depth_km=st.one_of(
        st.floats(0.5, 230.0), st.sampled_from(nzcvm_medium.LEVELS_KM[4:40].tolist())
    ),
)
def test_a_deeper_grid_gives_the_same_rays(
    nzcvm_settings: NZCVMSettings,
    places: list[tuple[float, float]],
    longitude: float,
    latitude: float,
    depth_km: float,
) -> None:
    """The grid stops just below the deepest source, and no ray needs more."""
    rupture = make_sources(longitude, latitude, depth_km)
    medium = sample(nzcvm_settings, places, sources=rupture)
    # The same columns, made deeper by moving one source down.
    far_down = dataclasses.replace(
        rupture, depth_km=rupture.depth_km + np.array([0.0, 60.0])
    )
    deeper = sample(nzcvm_settings, places, sources=far_down)
    assert len(deeper.depth_km) > len(medium.depth_km)
    for place in places:
        station = hf_simulation.Station(*place, 0.045, 0.6)
        rays, expected = (m.trace(rupture, station) for m in (medium, deeper))
        for field in dataclasses.fields(rays):
            np.testing.assert_allclose(
                getattr(rays, field.name),
                getattr(expected, field.name),
                rtol=1e-6,
                err_msg=field.name,
            )
    for ours, theirs in zip(
        medium.properties_at(rupture), deeper.properties_at(rupture), strict=True
    ):
        np.testing.assert_allclose(ours, theirs, rtol=1e-6)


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


def _answers(medium: hf_simulation.GridMedium) -> list[np.ndarray]:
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


def _worker_answers(directory: Path) -> list[np.ndarray]:
    return _answers(hf_sim._open_medium(directory))


def test_a_worker_maps_the_files_and_opens_them_once(
    nzcvm_settings: NZCVMSettings, tmp_path: Path
) -> None:
    """A worker gives the same answers. When the files change, so do the worker's answers,
    so it has no copy, and it does not need them all to be there again."""
    # Two of the stations are at the same place.
    longitude, latitude = np.array([PLACE, (172.3, -43.4), PLACE]).T
    medium = nzcvm_medium.sample_medium(
        tmp_path, nzcvm_settings, DEFAULT_CRS, make_sources(), longitude, latitude, 5.0
    )
    context = multiprocessing.get_context("forkserver")
    with ProcessPoolExecutor(1, context) as pool:
        before = _answers(medium)
        for answer, expected in zip(
            pool.submit(_worker_answers, tmp_path).result(), before, strict=True
        ):
            np.testing.assert_array_equal(answer, expected)

        for name in (nzcvm_medium.GRID, nzcvm_medium.COLUMNS):
            np.load(tmp_path / name, mmap_mode="r+")[:] *= 2.0
        (tmp_path / nzcvm_medium.LAYOUT).unlink()
        answers = pool.submit(_worker_answers, tmp_path).result()
        speed, density, _, time, _, _, _, gain = answers
        np.testing.assert_allclose(speed, before[0] / 2.0, rtol=1e-6)
        np.testing.assert_allclose(density, before[1] * 2.0, rtol=1e-6)
        assert np.all(time > 1.5 * before[3])
        np.testing.assert_array_equal(gain, _answers(medium)[-1])
        assert not np.allclose(gain, before[-1])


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


def test_a_new_file_has_all_of_its_space(tmp_path: Path) -> None:
    """Or a disk that fills up later would kill the process with a bus error."""
    path = tmp_path / "values.npy"
    nzcvm_medium._create(path, np.float32, (3, 1000, 1000))
    assert 512 * path.stat().st_blocks >= path.stat().st_size > 12_000_000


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
            return {name: np.full(shape, 1000.0) for name in COMPONENTS}

        return query

    monkeypatch.setattr(velocity_model, "column_query", column_query)
    # The one station's column is the only query of one column.
    with pytest.raises(OSError, match="went away"):
        sample(nzcvm_settings, [PLACE], num_threads=2)
