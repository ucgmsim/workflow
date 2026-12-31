import dataclasses
import gc
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import threadpoolctl
import xarray as xr
from hypothesis import given
from hypothesis import strategies as st

import hf_simulation
from source_modelling import sources
from workflow import defaults, nzcvm_medium, sites
from workflow.bounding_box import BoundingBox
from workflow.crs import DEFAULT_CRS
from workflow.defaults import DefaultsVersion
from workflow.realisations import (
    DomainParameters,
    HFConfig,
    HFVelocityModel1D,
    NZCVMSettings,
    RealisationMetadata,
    RuptureVelocity,
    Seeds,
    SourceConfig,
)
from workflow.scripts import generate_stoch, hf_sim

VERSION = DefaultsVersion.v26_7_1Hz
SLAB = defaults.source_overrides(VERSION, "slab", 50.0)


def test_event_config_leaves_out_the_stress_parameter() -> None:
    """Sources may differ in the stress parameter, which `generate-stoch` applies per
    subfault, and share the rest."""
    hf_config = dataclasses.replace(
        HFConfig.read_from_defaults(VERSION),
        segments={
            "slab": SLAB["hf"],
            "crustal": {"source": {"stress_drop_bars": 1.0}},
        },
    )
    config = hf_sim._event_config(hf_config, ["slab", "crustal"])
    assert config.source == {
        "corner_frequency_constant": 2.1,
        "corner_frequency_alpha": 0.1,
        "rupture_velocity": {"sigma": 0.1},
    }
    assert "stress_drop_bars" in hf_config.source


def test_event_config_refuses_sources_that_differ() -> None:
    """The simulation takes one `hf`, less the stress parameter, for the whole event."""
    hf_config = dataclasses.replace(
        HFConfig.read_from_defaults(VERSION),
        segments={"slab": {"source": {"corner_frequency_constant": 3.0}}},
    )
    with pytest.raises(ValueError, match=r"sources' hf differ") as error:
        hf_sim._event_config(hf_config, ["slab", "crustal"])
    assert "slab:" in str(error.value) and "crustal:" in str(error.value)


def test_event_config_refuses_segments_of_no_source() -> None:
    hf_config = dataclasses.replace(
        HFConfig.read_from_defaults(VERSION), segments={"elsewhere": SLAB["hf"]}
    )
    with pytest.raises(ValueError, match="elsewhere"):
        hf_sim._event_config(hf_config, ["slab"])


def _write_stoch(
    stoch_ffp: Path, sources: list[str | None], seed: int = 3
) -> dict[str, xr.Dataset]:
    """Write a stoch file of small random planes, each with the given `source` (none if
    None), and return its planes."""
    rng = np.random.default_rng(seed)
    shapes = [(2, 3), (1, 4)]
    planes = {
        f"plane_{i}": xr.Dataset(
            {
                name: (("dip", "strike"), rng.uniform(1, 100, shape).astype(np.float32))
                for name in ("moment", "rise_time", "rupture_time", "stress_drop")
            },
            attrs={
                "longitude": 172.0 + i,
                "latitude": -43.0 - i,
                "strike": 45.5,
                "dip": 60.25,
                "rake": 92.7,
                "dtop": 1.5,
                "shypo": 0.25,
                "dhypo": 1.0,
            }
            | ({"source": source} if source is not None else {}),
        )
        for i, (shape, source) in enumerate(zip(shapes, sources, strict=True))
    }
    xr.DataTree.from_dict(
        {"/": xr.Dataset(attrs={"dx": 1.25, "dy": 1.5}), **planes}
    ).to_netcdf(stoch_ffp, engine="h5netcdf")
    return planes


def test_read_stoch_matches_the_engine_that_wrote_the_file(tmp_path: Path) -> None:
    """`generate-stoch` writes with h5netcdf, but `read_stoch` reads with netCDF4. Both
    give the same planes, in SRF order, whether or not a plane has a `source`."""
    header = pd.DataFrame(
        {
            "elon": 172.0 + np.arange(12) / 7,
            "elat": -43.0,
            "nstk": 4,
            "ndip": 2,
            "len": 4.0,
            "wid": 2.0,
            "stk": 45.5,
            "dip": 60.25,
            "dtop": 1.5,
            "shyp": 0.25,
            "dhyp": 1.0,
        }
    )
    rng = np.random.default_rng(0)
    points = pd.DataFrame(
        {
            name: rng.uniform(1, 100, 12 * 8)
            for name in ("slip", "rake", "rise", "tinit", "moment")
        }
    )
    stoch = generate_stoch.convert_srf_to_stoch(
        header, points, 1.25, 1.5, [50.0] * 12, ["crustal"] * 12
    )
    del stoch["plane_3"].attrs["source"]
    stoch_ffp = tmp_path / "stoch.h5"
    stoch.to_netcdf(stoch_ffp, engine="h5netcdf")

    dx, dy, planes = hf_sim.read_stoch(stoch_ffp)

    assert (dx, dy) == (1.25, 1.5)
    with xr.open_datatree(stoch_ffp, engine="h5netcdf") as tree:
        assert len(planes) == len(tree.children) == 12
        for i, plane in enumerate(planes):
            expected = tree[f"plane_{i}"].to_dataset()
            xr.testing.assert_identical(plane, expected)
            assert plane.dtypes == expected.dtypes
            assert {name: type(value) for name, value in plane.attrs.items()} == {
                name: type(value) for name, value in expected.attrs.items()
            }
    assert [i for i, plane in enumerate(planes) if "source" not in plane.attrs] == [3]


RUPTURE_VELOCITIES = dataclasses.replace(
    RuptureVelocity.read_from_defaults(VERSION),
    segments={"slab": SLAB["rupture_velocity"]},
).for_sources(["crustal", "slab"])


def _build_sources(
    stoch_ffp: Path,
    rupture_velocities: dict[str, RuptureVelocity] = RUPTURE_VELOCITIES,
    sigma: float = 0.1,
    seed: int = 1,
) -> hf_simulation.Sources:
    return hf_sim._build_sources(
        stoch_ffp, rupture_velocities, sigma, np.random.default_rng(seed)
    )


def test_build_sources_reads_every_plane_of_the_stoch_file(tmp_path: Path) -> None:
    """The planes' subfaults follow each other, in SRF order, down dip then along strike."""
    stoch_ffp = tmp_path / "stoch.h5"
    planes = _write_stoch(stoch_ffp, ["crustal", "crustal"])

    table = _build_sources(stoch_ffp)

    for field, name in [
        ("moment_n_m", "moment"),
        ("rupture_time_s", "rupture_time"),
        ("stress_drop_bars", "stress_drop"),
    ]:
        expected = np.concatenate(
            [plane[name].values.ravel() for plane in planes.values()]
        )
        np.testing.assert_array_equal(getattr(table, field), expected)
    assert (table.area_km2 == 1.25 * 1.5).all()
    assert (table.strike_deg == 45.5).all()
    assert (table.dip_deg == 60.25).all()
    assert (table.rake_deg == 92.7).all()

    # The first plane is 2 by 3 cells and the second 1 by 4.
    down_dip = np.array([0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 0.5, 0.5, 0.5, 0.5]) * 1.5
    np.testing.assert_allclose(
        table.depth_km, 1.5 + down_dip * np.sin(np.radians(60.25))
    )
    # A row is centred on the plane's origin, but for its distance down dip.
    np.testing.assert_allclose(table.longitude_deg[:3].mean(), 172.0, atol=0.01)
    np.testing.assert_allclose(table.latitude_deg[6:].mean(), -44.0, atol=0.01)


def test_build_sources_rejects_a_stoch_file_without_moment(tmp_path: Path) -> None:
    """An older file holds only slip, whose moment depends on rigidity it does not have."""
    stoch_ffp = tmp_path / "stoch.h5"
    planes = _write_stoch(stoch_ffp, ["crustal", "crustal"])
    old = {name: plane.rename(moment="slip") for name, plane in planes.items()}
    xr.DataTree.from_dict(
        {"/": xr.Dataset(attrs={"dx": 1.25, "dy": 1.5}), **old}
    ).to_netcdf(stoch_ffp, engine="h5netcdf")

    with pytest.raises(ValueError, match="Regenerate it with generate-stoch"):
        _build_sources(stoch_ffp)


def test_build_sources_gives_each_plane_its_sources_rupture_velocity(
    tmp_path: Path,
) -> None:
    stoch_ffp = tmp_path / "stoch.h5"
    _write_stoch(stoch_ffp, ["crustal", "slab"])

    speed = _build_sources(stoch_ffp, sigma=0.0).rupture_speed_fraction

    # Every subfault is shallower than 5 km, so in the shallow weak zone.
    crustal, slab = (RUPTURE_VELOCITIES[name] for name in ("crustal", "slab"))
    np.testing.assert_allclose(speed[:6], crustal.rvfrac * crustal.rvfrac_shal)
    np.testing.assert_allclose(speed[6:], slab.rvfrac * slab.rvfrac_shal)
    assert speed[0] != speed[-1]


def test_build_sources_takes_what_sources_share_for_a_plane_of_no_source(
    tmp_path: Path,
) -> None:
    """A plane from an SRF, which does not say its source, could be any of them."""
    stoch_ffp = tmp_path / "stoch.h5"
    _write_stoch(stoch_ffp, ["crustal", None])

    with pytest.raises(ValueError, match=r"sources' rupture_velocity differ"):
        _build_sources(stoch_ffp)

    slab = RUPTURE_VELOCITIES["slab"]
    table = _build_sources(stoch_ffp, {"crustal": slab, "slab": slab}, sigma=0.0)
    np.testing.assert_allclose(
        table.rupture_speed_fraction, slab.rvfrac * slab.rvfrac_shal
    )


def test_deep_weak_zone_starts_below_the_deepest_hypocentre_of_any_plane(
    tmp_path: Path,
) -> None:
    """Where one plane nucleates decides the zone for all of them."""
    stoch_ffp = tmp_path / "stoch.h5"
    planes = _write_stoch(stoch_ffp, ["crustal", "crustal"])
    for plane in planes.values():
        plane.attrs |= {"dip": 90.0, "dtop": 17.0, "dhypo": -999.0}
    tree = {"/": xr.Dataset(attrs={"dx": 1.25, "dy": 1.5}), **planes}
    crustal = RUPTURE_VELOCITIES["crustal"]

    xr.DataTree.from_dict(tree).to_netcdf(stoch_ffp, engine="h5netcdf")
    # Subfaults at 17.75 and 19.25 km are between 15 and 20 km, where it fades in.
    assert (
        _build_sources(stoch_ffp, sigma=0.0).rupture_speed_fraction < crustal.rvfrac
    ).all()

    planes["plane_1"].attrs["dhypo"] = 3.0
    xr.DataTree.from_dict(tree).to_netcdf(stoch_ffp, engine="h5netcdf")
    np.testing.assert_allclose(
        _build_sources(stoch_ffp, sigma=0.0).rupture_speed_fraction, crustal.rvfrac
    )


def test_rupture_speed_scatter_is_fixed_by_the_generator(tmp_path: Path) -> None:
    stoch_ffp = tmp_path / "stoch.h5"
    _write_stoch(stoch_ffp, ["crustal", "crustal"])

    def scatter(sigma: float, seed: int) -> np.ndarray:
        table = _build_sources(stoch_ffp, sigma=sigma, seed=seed)
        return np.log(table.rupture_speed_fraction / (0.8 * 0.6))

    first = scatter(0.1, 1)
    np.testing.assert_array_equal(first, scatter(0.1, 1))
    np.testing.assert_allclose(scatter(0.2, 1), 2 * first)
    # Every subfault of every plane has its own.
    assert len(np.unique(first)) == 10
    assert not np.isclose(first, scatter(0.1, 2)).any()


def test_build_layers_truncates_the_model_at_the_moho() -> None:
    """The first layer at the Moho speed becomes the half-space."""
    velocity_model = HFVelocityModel1D(
        model=pd.DataFrame(
            {
                "thickness": [1.0, 2.0, 3.0, 4.0],
                "Vp": [3.0, 5.0, 6.0, 8.0],
                "Vs": [1.5, 2.8, 3.5, 4.6],
                "rho": [2.1, 2.5, 2.7, 3.3],
                "Qp": [100.0, 200.0, 400.0, 500.0],
                "Qs": [50.0, 100.0, 200.0, 250.0],
            }
        )
    )
    layers = hf_sim._build_layers(velocity_model)
    np.testing.assert_array_equal(layers.thickness_km, [1.0, 2.0, 3.0, np.inf])
    np.testing.assert_array_equal(layers.vs_km_s, [1.5, 2.8, 3.5, 4.6])
    np.testing.assert_array_equal(layers.density_g_cm3, [2.1, 2.5, 2.7, 3.3])
    np.testing.assert_array_equal(layers.qs, [50.0, 100.0, 200.0, 250.0])

    velocity_model.vs_moho = 3.5
    layers = hf_sim._build_layers(velocity_model)
    np.testing.assert_array_equal(layers.thickness_km, [1.0, 2.0, np.inf])
    np.testing.assert_array_equal(layers.qs, [50.0, 100.0, 200.0])


HF_SEED = 7
GRID_STEP_KM = 5.0
STATIONS = pd.DataFrame(
    {
        "latitude": [-43.2, -43.4, -43.6, -43.1, -43.9],
        "longitude": [172.1, 172.4, 172.6, 172.9, 172.2],
        "kappa_s": [0.03, 0.045, 0.06, 0.045, 0.02],
        "q_frequency_exponent": [0.5, 0.6, 0.7, 0.6, 0.6],
    },
    index=pd.Index(["AAAA", "BBBB", "CCCC", "DDDD", "EEEE"], name=sites.INDEX),
).reindex(columns=list(sites.COLUMNS), fill_value=500.0)


@pytest.fixture
def event(tmp_path: Path, nzcvm_settings: NZCVMSettings) -> Path:
    """A directory with the inputs `hf-sim` reads: two small planes and five stations.

    The record is 39.999 s at 0.01 s, which rounds to 4000 samples but truncates to 3999.
    No constant is a default of the package's, so that one left to it would show.
    """
    realisation = tmp_path / "realisation.json"
    point = sources.Point.from_lat_lon_depth(
        np.array([-43.0, 172.0, 5000.0]),
        length_m=1000.0,
        width_m=1000.0,
        strike=45.0,
        dip=60.0,
        dip_dir=135.0,
    )
    for section in (
        RealisationMetadata(name="test", version="1", defaults_version=VERSION),
        SourceConfig({"crustal": point}),
        Seeds(1, 1, 1, 1, hf_seed=HF_SEED),
        nzcvm_settings,
        HFConfig(
            source={
                "stress_drop_bars": 50.0,
                "corner_frequency_constant": 2.5,
                "corner_frequency_alpha": 0.3,
                "rupture_velocity": {"sigma": 0.2},
            },
            path={"path_duration_model": 12},
            record={"dt": 0.01},
        ),
        DomainParameters(
            domain=BoundingBox.from_centroid_bearing_extents(
                np.array([-43.5, 172.5]), bearing=0.0, extent_x=100.0, extent_y=100.0
            ),
            depth=10.0,
            duration=39.999,
        ),
    ):
        section.write_to_realisation(realisation)
    planes = _write_stoch(tmp_path / "stoch.h5", ["crustal", "crustal"])
    for plane in planes.values():
        plane["moment"] *= 1e15
        plane["rupture_time"] /= 100.0
        plane.attrs |= {"longitude": 172.0, "latitude": -43.0}
    xr.DataTree.from_dict(
        {"/": xr.Dataset(attrs={"dx": 1.25, "dy": 1.5}), **planes}
    ).to_netcdf(tmp_path / "stoch.h5", engine="h5netcdf")
    return tmp_path


def _run_hf(
    event: Path,
    stations: pd.DataFrame = STATIONS,
    velocity_model: hf_sim.VelocityModel = hf_sim.VelocityModel.ONE_D,
    grid_step_km: float = GRID_STEP_KM,
) -> xr.Dataset:
    """Run `hf-sim`, on a grid of NZCVM coarse enough to sample quickly."""
    sites.write_sites(stations, event / "stations.parquet")
    hf_sim.run_hf(
        event / "realisation.json",
        event / "stoch.h5",
        event / "stations.parquet",
        event / "realisation.hf",
        velocity_model,
        grid_step_km=grid_step_km,
    )
    return xr.load_dataset(event / "realisation.hf")


@pytest.mark.parametrize("velocity_model", hf_sim.VelocityModel)
def test_hf_sim_writes_each_stations_own_simulation(
    event: Path,
    nzcvm_settings: NZCVMSettings,
    tmp_path: Path,
    velocity_model: hf_sim.VelocityModel,
) -> None:
    """Each record is `simulate`'s for that station's site and seed, with the shared
    rupture and the realisation's constants, in the format bb-sim reads."""
    dataset = _run_hf(event, STATIONS, velocity_model)

    assert dataset.attrs == {
        "start_sec": 0.0,
        "dt": 0.01,
        "nt": 4000,
        "units": "cm/s^2",
    }
    waveform = dataset["waveform"]
    assert waveform.dims == ("component", "station", "time")
    assert waveform.shape == (3, 5, 4000)
    assert waveform.dtype == np.float32
    assert waveform["component"].values.tolist() == ["000", "090", "ver"]
    np.testing.assert_allclose(waveform["time"], np.arange(4000) * 0.01)
    assert set(dataset.data_vars) == {
        "waveform",
        "latitude",
        "longitude",
        "seed",
        "vref",
        "kappa_s",
        "q_frequency_exponent",
    }

    rupture = _build_sources(event / "stoch.h5", sigma=0.2, seed=HF_SEED)
    if velocity_model is hf_sim.VelocityModel.NZCVM:
        medium = nzcvm_medium.sample_medium(
            tmp_path,
            nzcvm_settings,
            DEFAULT_CRS,
            rupture,
            STATIONS["longitude"].to_numpy(),
            STATIONS["latitude"].to_numpy(),
            step_km=GRID_STEP_KM,
        )
        vref = [column.vs30 for column in medium.columns.values()]
    else:
        layers = HFVelocityModel1D.read_from_defaults(VERSION)
        medium = hf_sim._build_layers(layers)
        vref = [layers.vs30] * len(STATIONS)
    np.testing.assert_allclose(dataset["vref"].sel(station=STATIONS.index), vref)
    seeds = hf_simulation.station_seeds(HF_SEED, STATIONS.index.to_list())
    for (name, site), seed in zip(STATIONS.iterrows(), seeds):
        assert dataset["seed"].sel(station=name).item() == seed
        station = hf_simulation.Station(
            site["longitude"],
            site["latitude"],
            site["kappa_s"],
            site["q_frequency_exponent"],
        )
        expected = hf_simulation.simulate(
            rupture,
            medium,
            station,
            hf_simulation.BOORE_THOMPSON_2015,
            duration_s=39.999,
            dt_s=0.01,
            rng=np.random.default_rng(seed),
            c0=2.5,
            c_alpha=0.3,
        )
        record = waveform.sel(station=name, component=list(hf_simulation.COMPONENTS))
        assert np.abs(expected).max() > 0
        np.testing.assert_allclose(record, expected, atol=1e-5 * np.abs(expected).max())


@pytest.mark.parametrize("velocity_model", hf_sim.VelocityModel)
def test_hf_sim_does_not_depend_on_chunks_or_station_order(
    event: Path,
    monkeypatch: pytest.MonkeyPatch,
    velocity_model: hf_sim.VelocityModel,
) -> None:
    whole = _run_hf(event, STATIONS, velocity_model)

    monkeypatch.setattr(hf_sim, "TARGET_CHUNK_BYTES", 1)
    monkeypatch.setattr(hf_sim.utils, "get_available_cores", lambda: 1)
    xr.testing.assert_identical(whole, _run_hf(event, STATIONS[::-1], velocity_model))

    some = _run_hf(event, STATIONS.iloc[[3, 1]], velocity_model)
    xr.testing.assert_identical(whole.sel(station=some["station"]), some)


def test_hf_sim_deletes_the_grid_when_it_ends_and_when_it_fails(
    event: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scratch = tmp_path_factory.mktemp("scratch")
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    written = []
    sample_medium = nzcvm_medium.sample_medium

    def spy(directory: Path, *args: Any, **kwargs: Any) -> hf_simulation.GridMedium:
        medium = sample_medium(directory, *args, **kwargs)
        written.append((directory / nzcvm_medium.GRID).is_relative_to(scratch))
        return medium

    def left() -> list[str]:
        """List the grid's files, and those deleted but still mapped, which take space."""
        gc.collect()
        maps = Path("/proc/self/maps").read_text().splitlines()
        return [str(path) for path in scratch.glob("hf-sim-*")] + [
            line for line in maps if "/hf-sim-" in line
        ]

    monkeypatch.setattr(nzcvm_medium, "sample_medium", spy)
    _run_hf(event, STATIONS[:1], hf_sim.VelocityModel.NZCVM)
    assert left() == []

    with xr.open_datatree(event / "stoch.h5") as tree:
        still = tree.load()
    for name in still.children:
        still[name]["moment"] *= 0.0
    still.to_netcdf(event / "stoch.h5", engine="h5netcdf")
    # Raised in a worker.
    with pytest.raises(ValueError, match="moment_n_m is zero"):
        _run_hf(event, STATIONS[:1], hf_sim.VelocityModel.NZCVM)
    assert left() == []
    assert written == [True, True]


def test_hf_sim_never_sends_the_grid_to_a_worker(
    event: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It would arrive as a copy, which takes gigabytes in each worker."""

    def refuse(_: object) -> None:
        raise AssertionError("the grid was pickled")

    monkeypatch.setattr(hf_simulation.GridMedium, "__reduce__", refuse)
    _run_hf(event, STATIONS, hf_sim.VelocityModel.NZCVM)


@pytest.mark.parametrize(
    ("model", "path_duration"),
    [
        (0, hf_simulation.GRAVES_PITARKA_2010),
        (11, hf_simulation.BOORE_THOMPSON_2014),
        (12, hf_simulation.BOORE_THOMPSON_2015),
    ],
)
def test_every_path_duration_model_of_the_schema_has_its_duration(
    model: int, path_duration: hf_simulation.PathDuration
) -> None:
    hf_config = HFConfig.read_from_defaults(VERSION).to_dict()
    hf_config["path"]["path_duration_model"] = model
    config = HFConfig.from_dict(hf_config)
    assert hf_sim.PATH_DURATIONS[config.path["path_duration_model"]] is path_duration


STATION_STRATEGY = st.text(
    min_size=0, max_size=8, alphabet=st.characters(codec="ascii")
)


def test_station_seeds() -> None:
    seed = hf_simulation.station_seeds(0, ["station"])
    assert seed.dtype == np.uint64
    assert seed.shape == (1,)
    # Seeds should be referentially transparent: i.e. depend only on the seed and station name
    seed_1 = hf_simulation.station_seeds(0, ["station"])
    assert seed.item() == seed_1.item()


@given(
    # Non-negative: SeedSequence rejects negative entropy, which `station_seeds` says.
    seed=st.integers(min_value=0, max_value=(1 << 31) - 1),
    stations=st.lists(STATION_STRATEGY, min_size=1, unique=True),
)
def test_station_seeds_on_name_only(seed: int, stations: list[str]) -> None:
    station_seeds = hf_simulation.station_seeds(seed, stations)

    # check that station hashes depend on name only and not the order that the stations are supplied in
    reordered_station_seeds = hf_simulation.station_seeds(seed, stations[::-1])
    assert (reordered_station_seeds[::-1] == station_seeds).all()

    # Check the subset property: If we hash the station seed on its own, the station seed remains the same.
    # Note a station seed that was derived from stations order in a
    # sorted list of stations would pass the first test, but not this
    # one.
    for station, expected_seed in zip(stations, station_seeds):
        assert hf_simulation.station_seeds(seed, [station]).item() == expected_seed


def test_a_chunk_is_simulated_on_one_blas_thread() -> None:
    """Several BLAS threads in each worker would compete for the cores."""
    threads = []

    def simulate(**_: object) -> np.ndarray:
        threads.extend(
            library["num_threads"]
            for library in threadpoolctl.threadpool_info()
            if library["user_api"] == "blas"
        )
        return np.zeros((3, 2))

    station = {"longitude": 172.0, "latitude": -43.0, "kappa_s": 0.045}
    station |= {"q_frequency_exponent": 0.6, "seed": 1}
    chunk = xr.Dataset(
        {name: ("station", [value]) for name, value in station.items()},
        coords={"station": ["A"]},
    )
    with threadpoolctl.threadpool_limits(limits=2, user_api="blas"):
        hf_sim._simulate_chunk(
            chunk, np.arange(2), simulate, hf_simulation.Layers(*np.ones((4, 1)))
        )
    assert set(threads) == {1}
