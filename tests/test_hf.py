import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from hypothesis import given
from hypothesis import strategies as st

import hf_simulation
from hf_simulation import (
    FaultSegment,
    HfConfig,
    PathDurationModel,
    Ray,
    RecordParameters,
    Simulator,
    SlipModel,
    VelocityModel1D,
)
from workflow import defaults
from workflow.defaults import DefaultsVersion
from workflow.realisations import (
    HFConfig,
    RuptureVelocity,
)
from workflow.scripts import generate_stoch, hf_sim


def test_build_config_mirrors_the_realisation() -> None:
    """The realisation's `hf` section reaches `hf_simulation.HfConfig` unchanged.

    The two structures mirror each other group for group, so `build_config` is a splat plus
    the two values the realisation deliberately does not carry: the record duration, which
    the domain computes, and the rupture-velocity multipliers, which live in their own
    section because SRF generation reads them too. The per-subfault stress drop is left
    out, to be broadcast elsewhere. This pins all three parts of that.
    """
    hf_config = HFConfig(
        source={
            "stress_drop_bars": 50.0,
            "corner_frequency_constant": 2.5,
            "corner_frequency_alpha": 0.1,
            "rupture_velocity": {"sigma": 0.1},
        },
        path={"rayset": [1, 2], "path_duration_model": 11},
        site={"fmax_hz": 20.0},
        record={"dt": 0.005},
    )
    rupture_velocity = RuptureVelocity(
        rvfrac=0.8,
        rvfrac_shal=0.7,
        rvfrac_deep=0.9,
        shallow_depth=1.0,
        shallow_transition_range=1,
        deep_depth=2.0,
        deep_transition_range=1,
        rvfrac_slip_sig=None,
    )
    # A bounding box is not needed to read one field off it.
    domain = SimpleNamespace(duration=100.0)

    config = hf_sim._build_config(hf_config, rupture_velocity, domain, ["a"])  # ty: ignore[invalid-argument-type]

    # Splatted through unchanged.
    assert config.source.corner_frequency_constant == 2.5
    assert config.site.fmax_hz == 20.0
    assert config.record.dt == 0.005
    # Ints become the enums the simulation takes.
    assert config.path.rayset == (Ray.DIRECT, Ray.MOHO_REFLECTION)
    assert config.path.path_duration_model is PathDurationModel.BOORE_THOMPSON_2014
    # Injected, because the `hf` section does not carry them.
    assert config.record.duration_s == 100.0
    assert config.source.rupture_velocity.fraction == 0.8
    assert config.source.rupture_velocity.shallow == 0.7
    assert config.source.rupture_velocity.deep == 0.9
    # ... but the sigma does come from the `hf` section.
    assert config.source.rupture_velocity.sigma == 0.1
    # Left out: generate-stoch writes it per subfault into the slip model instead.
    assert not hasattr(config.source, "stress_drop_bars")


VERSION = DefaultsVersion.v26_7_1Hz
SLAB = defaults.source_overrides(VERSION, "slab", 50.0)


def test_build_config_takes_the_values_every_source_shares() -> None:
    """Sources may differ in rupture velocity, which each segment takes for itself, and
    in the stress parameter, which `generate-stoch` applies per subfault. The event's
    rupture velocity is the section's own."""
    rupture_velocity = dataclasses.replace(
        RuptureVelocity.read_from_defaults(VERSION),
        segments={"slab": SLAB["rupture_velocity"]},
    )
    hf_config = dataclasses.replace(
        HFConfig.read_from_defaults(VERSION),
        segments={
            "slab": SLAB["hf"],
            "crustal": {"source": {"stress_drop_bars": 1.0}},
        },
    )
    config = hf_sim._build_config(
        hf_config,
        rupture_velocity,
        SimpleNamespace(duration=100.0),  # ty: ignore[invalid-argument-type]
        ["slab", "crustal"],
    )
    assert config.source.rupture_velocity.fraction == rupture_velocity.rvfrac
    assert config.source.rupture_velocity.shallow == rupture_velocity.rvfrac_shal


def test_build_config_refuses_sources_that_differ() -> None:
    """The simulation takes one `hf`, less the stress parameter, for the whole event."""
    hf_config = dataclasses.replace(
        HFConfig.read_from_defaults(VERSION),
        segments={"slab": {"source": {"corner_frequency_constant": 3.0}}},
    )
    with pytest.raises(ValueError, match=r"sources' hf differ") as error:
        hf_sim._build_config(
            hf_config,
            RuptureVelocity.read_from_defaults(VERSION),
            SimpleNamespace(duration=100.0),  # ty: ignore[invalid-argument-type]
            ["slab", "crustal"],
        )
    assert "slab:" in str(error.value) and "crustal:" in str(error.value)


def test_build_config_refuses_segments_of_no_source() -> None:
    hf_config = dataclasses.replace(
        HFConfig.read_from_defaults(VERSION), segments={"elsewhere": SLAB["hf"]}
    )
    with pytest.raises(ValueError, match="elsewhere"):
        hf_sim._build_config(
            hf_config,
            RuptureVelocity.read_from_defaults(VERSION),
            SimpleNamespace(duration=100.0),  # ty: ignore[invalid-argument-type]
            ["slab"],
        )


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
                for name in (
                    "slip",
                    "moment",
                    "rise_time",
                    "rupture_time",
                    "stress_drop",
                )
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


@pytest.fixture
def recorded_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    """FaultSegment, SlipModel and the taper are opaque, so record what they are given."""
    monkeypatch.setattr(hf_sim, "FaultSegment", dict)
    monkeypatch.setattr(hf_sim, "SlipModel", list)
    monkeypatch.setattr(hf_sim, "RuptureVelocityTaper", dict)


RUPTURE_VELOCITIES = dataclasses.replace(
    RuptureVelocity.read_from_defaults(VERSION),
    segments={"slab": SLAB["rupture_velocity"]},
).for_sources(["crustal", "slab"])


@pytest.mark.usefixtures("recorded_segments")
def test_build_slip_model_reads_every_grid_from_the_stoch_file(tmp_path: Path) -> None:
    """Each plane of the slip model, stress parameter included, comes from the file."""
    stoch_ffp = tmp_path / "stoch.h5"
    planes = _write_stoch(stoch_ffp, ["crustal", "crustal"])

    segments = cast(
        list[dict[str, Any]],
        hf_sim._build_slip_model(stoch_ffp, RUPTURE_VELOCITIES, 0.1),
    )

    assert len(segments) == len(planes)
    for segment, plane in zip(segments, planes.values()):
        assert segment["longitude_deg"] == plane.attrs["longitude"]
        assert segment["strike_deg"] == plane.attrs["strike"]
        assert segment["rake_deg"] == plane.attrs["rake"]
        assert segment["subfault_length_km"] == 1.25
        assert segment["subfault_width_km"] == 1.5
        for keyword, name in [
            ("moment_n_m", "moment"),
            ("rise_time_s", "rise_time"),
            ("rupture_time_s", "rupture_time"),
            ("stress_drop_bars", "stress_drop"),
        ]:
            assert segment[keyword].dtype == np.float32
            np.testing.assert_array_equal(segment[keyword], plane[name].values)


@pytest.mark.usefixtures("recorded_segments")
def test_build_slip_model_refuses_a_stoch_file_without_moments(tmp_path: Path) -> None:
    """A stoch file from before `generate-stoch` wrote moments has only slip, which
    the simulation no longer takes."""
    stoch_ffp = tmp_path / "stoch.h5"
    planes = _write_stoch(stoch_ffp, ["crustal", "crustal"])
    xr.DataTree.from_dict(
        {
            "/": xr.Dataset(attrs={"dx": 1.25, "dy": 1.5}),
            **{name: plane.drop_vars("moment") for name, plane in planes.items()},
        }
    ).to_netcdf(stoch_ffp, engine="h5netcdf", mode="w")

    with pytest.raises(ValueError, match="regenerate it with generate-stoch"):
        hf_sim._build_slip_model(stoch_ffp, RUPTURE_VELOCITIES, 0.1)


@pytest.mark.usefixtures("recorded_segments")
def test_build_slip_model_gives_each_segment_its_sources_rupture_velocity(
    tmp_path: Path,
) -> None:
    stoch_ffp = tmp_path / "stoch.h5"
    _write_stoch(stoch_ffp, ["crustal", "slab"])

    segments = cast(
        list[dict[str, Any]],
        hf_sim._build_slip_model(stoch_ffp, RUPTURE_VELOCITIES, 0.2),
    )

    for segment, source in zip(segments, ["crustal", "slab"]):
        rupture_velocity = RUPTURE_VELOCITIES[source]
        assert segment["rupture_velocity"] == {
            "fraction": rupture_velocity.rvfrac,
            "shallow": rupture_velocity.rvfrac_shal,
            "deep": rupture_velocity.rvfrac_deep,
            "sigma": 0.2,
        }
    assert segments[0]["rupture_velocity"] != segments[1]["rupture_velocity"]


@pytest.mark.usefixtures("recorded_segments")
def test_build_slip_model_takes_what_sources_share_for_a_plane_of_no_source(
    tmp_path: Path,
) -> None:
    """A plane from an SRF, which does not say its source, could be any of them."""
    stoch_ffp = tmp_path / "stoch.h5"
    _write_stoch(stoch_ffp, ["crustal", None])

    with pytest.raises(ValueError, match=r"sources' rupture_velocity differ"):
        hf_sim._build_slip_model(stoch_ffp, RUPTURE_VELOCITIES, 0.1)

    agreeing = {
        "crustal": RUPTURE_VELOCITIES["slab"],
        "slab": RUPTURE_VELOCITIES["slab"],
    }
    segments = cast(
        list[dict[str, Any]], hf_sim._build_slip_model(stoch_ffp, agreeing, 0.1)
    )
    assert (
        segments[1]["rupture_velocity"]["fraction"] == RUPTURE_VELOCITIES["slab"].rvfrac
    )


def test_simulate_chunk_passes_each_station_its_own_kappa_and_q() -> None:
    """A block simulates each station with the kappa and Q from its own site."""
    segment = FaultSegment(
        longitude_deg=173.0,
        latitude_deg=-43.0,
        strike_deg=220.0,
        dip_deg=70.0,
        rake_deg=160.0,
        top_depth_km=0.0,
        subfault_length_km=1.5,
        subfault_width_km=1.5,
        hypocentre_along_strike_km=0.0,
        hypocentre_down_dip_km=1.5,
        # 50 cm of slip over the subfault at a rigidity of 30 GPa.
        moment_n_m=np.full((3, 4), 3.4e16, np.float32),
        rise_time_s=np.full((3, 4), 0.5, np.float32),
        rupture_time_s=np.zeros((3, 4), np.float32),
        stress_drop_bars=np.full((3, 4), 50.0, np.float32),
    )
    simulator = Simulator(
        SlipModel([segment]),
        VelocityModel1D(
            thickness_km=np.array([1.0, 2.0, 0.0], np.float32),
            vp_km_s=np.array([3.0, 5.0, 6.0]),
            vsh_km_s=np.array([1.5, 2.8, 3.5]),
            density_g_cm3=np.array([2.1, 2.5, 2.7]),
            quality_factor_p=np.array([100.0, 200.0, 400.0], np.float32),
            quality_factor_s=np.array([50.0, 100.0, 200.0], np.float32),
            vs_moho_km_s=999.9,
        ),
        HfConfig(record=RecordParameters(duration_s=40.0)),
    )
    names = ["CHCH", "LINC"]
    latitude = np.array([-43.4, -43.6], np.float32)
    longitude = np.array([172.6, 172.4], np.float32)
    seeds = hf_simulation.station_seeds(1234, names)
    kappa_s = np.array([0.03, 0.06], np.float32)
    q_frequency_exponent = np.array([0.5, 0.7], np.float32)
    chunk = xr.Dataset(
        {
            "latitude": ("station", latitude),
            "longitude": ("station", longitude),
            "seed": ("station", seeds),
            "kappa_s": ("station", kappa_s),
            "q_frequency_exponent": ("station", q_frequency_exponent),
        },
        coords={"station": names},
    )
    # The default 0.005 s sample interval over the 40 s record.
    time = np.arange(8000) * 0.005

    chunked = hf_sim._simulate_chunk(chunk, time, simulator)
    direct = simulator.run_stations(
        latitude_deg=latitude,
        longitude_deg=longitude,
        station_seed=seeds,
        kappa_s=kappa_s,
        q_frequency_exponent=q_frequency_exponent,
    )
    assert np.abs(direct).max() > 0
    np.testing.assert_array_equal(
        chunked.sel(component=list(hf_simulation.COMPONENTS)).values, direct
    )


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
