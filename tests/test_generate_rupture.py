"""Tests for `generate-rupture`, which draws a realisation's rupture with the generator."""

import dataclasses
import io
import json
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import shapely
import tomli_w
from nzcvm.config.layers.backus import BackusAveragedLayerConfig
from nzcvm.models.surface import Surface

from rupture_generator import cli
from rupture_generator import config as rupture_config
from rupture_generator.formats import fields
from rupture_generator.geometry import geometry_from_geojson
from rupture_generator.rupture.generator import first_arrival, generate
from rupture_generator.rupture.source import magnitude_from_moment
from source_modelling import sources, srf
from source_modelling.magnitude_scaling import BoldM
from workflow import crs, defaults, velocity_model
from workflow.realisations import (
    HFConfig,
    Magnitudes,
    NZCVMSettings,
    Rakes,
    RealisationMetadata,
    RuptureGenerationConfig,
    RupturePropagationConfig,
    RuptureVelocity,
    Seeds,
    SourceConfig,
    VelocityModel1D,
)
from workflow.scripts import generate_rupture, generate_stoch
from workflow.scripts.hf_sim import read_stoch

VERSION = defaults.DefaultsVersion.v26_7_1Hz


def _fault(
    trace: list[tuple[float, float]],
    dip: float,
    dip_dir: float,
    bottom_km: float = 12.0,
) -> sources.Fault:
    """A fault hung from a (latitude, longitude) trace, as realisation-gen nshm-rupture builds them."""
    return sources.Fault.from_trace_points(
        np.array(trace), 0.0, bottom_km, dip, dip_dir=dip_dir
    )


# A bent fault dipping south-west, and one given in the other order and dipping
# north-east, which source_modelling turns round so it dips to the right of its trace.
SOUTH_WEST = _fault([(-42.0, 172.0), (-42.05, 172.1), (-42.08, 172.2)], 60.0, 200.0)
NORTH_EAST = _fault([(-42.1, 172.25), (-42.15, 172.35)], 45.0, 30.0)
VERTICAL = _fault([(-42.0, 172.0), (-42.05, 172.1)], 90.0, 0.0)


@pytest.mark.parametrize(
    "fault", [SOUTH_WEST, NORTH_EAST, VERTICAL], ids=["sw", "ne", "vertical"]
)
def test_section_rebuilds_the_realisation_corners(fault: sources.Fault) -> None:
    """The generator hangs the section where source_modelling hung the fault."""
    feature = generate_rupture.fault_section("fault", fault)
    charts = geometry_from_geojson(
        io.StringIO(json.dumps({"type": "FeatureCollection", "features": [feature]})),
        "EPSG:2193",
    )
    nodes = charts["fault"].nodes  # (top/bottom, trace point, east/north/depth) km
    trace = np.vstack([fault.planes[0].bounds[0]] + [p.bounds[1] for p in fault.planes])
    bottom = np.vstack(
        [fault.planes[0].bounds[3]] + [p.bounds[2] for p in fault.planes]
    )
    # The trace, in the same order, is exact. The bottom edge moves by metres, because
    # each plane here turns the dip direction into a bearing at its own start and the
    # generator hangs them all from the first plane's.
    for row, expected, atol_m in zip(nodes, (trace, bottom), (1e-3, 10.0)):
        # bounds are (easting, northing, depth) in metres.
        np.testing.assert_allclose(row[:, 0] * 1000.0, expected[:, 0], atol=atol_m)
        np.testing.assert_allclose(row[:, 1] * 1000.0, expected[:, 1], atol=atol_m)
        np.testing.assert_allclose(row[:, 2] * 1000.0, expected[:, 2], atol=1e-3)


@pytest.mark.parametrize("defaults_version", list(defaults.DefaultsVersion))
def test_defaults_are_rupture_generator_tables(
    defaults_version: defaults.DefaultsVersion,
) -> None:
    """Every defaults version's tables pass the generator's strict reader.

    The correlation lengths are the generator's own defaults: Graves & Pitarka's hybrid
    for slip, and Mai & Beroza (2002) everywhere for rake and the perturbation.
    """
    rupture_generation = RuptureGenerationConfig.read_from_defaults(defaults_version)
    decoded = rupture_config._DECODER.decode(
        {
            "seed": 1,
            "geometry": {"path": "f.geojson", "crs": "EPSG:2193", "spacing_km": 1.0},
            "hypocentre": {"segment": "a", "strike_fraction": 0.5, "dip_fraction": 0.5},
            "medium": {
                "bottom_depth_km": [1.0],
                "shear_speed_km_s": [3.0],
                "density_g_cm3": [2.7],
            },
            "source": {
                "type": "finite",
                "magnitude": 6.0,
                "rake_deg": 90.0,
            },
            **{
                table: getattr(rupture_generation, table)
                for table in ("slip", "rise", "rake", "perturbation", "pulse")
            },
            "propagation": {"type": "sampled", "model": rupture_generation.jump},
        }
    )
    assert decoded.perturbation.blend_sigma == 4.0
    assert decoded.slip.noise == rupture_config.GP_HYBRID
    assert decoded.rake.noise == rupture_config.STATIONARY
    assert decoded.perturbation.noise == rupture_config.STATIONARY


def _write_realisation(
    path: Path,
    faults: dict[str, sources.IsSource],
    tree: dict[str, str | None],
) -> None:
    RealisationMetadata(
        name="test", version="1", tag="test", defaults_version=VERSION
    ).write_to_realisation(path)
    SourceConfig(source_geometries=faults).write_to_realisation(path)
    RupturePropagationConfig(
        rupture_causality_tree=tree, jump_points={}, hypocentre=np.array([0.3, 0.6])
    ).write_to_realisation(path)
    Magnitudes(
        magnitudes={name: BoldM(6.0 + 0.1 * i) for i, name in enumerate(faults)}
    ).write_to_realisation(path)
    Rakes(rakes={name: 90.0 for name in faults}).write_to_realisation(path)
    Seeds.random_seeds().write_to_realisation(path)
    rupture_generation = RuptureGenerationConfig.read_from_defaults(VERSION)
    # Coarse enough to draw in a test.
    dataclasses.replace(rupture_generation, spacing_km=1.0).write_to_realisation(path)


@pytest.mark.parametrize("initial", ["sw", "ne"])
def test_generated_rupture_matches_realisation(tmp_path: Path, initial: str) -> None:
    """The input draws a rupture with the realisation's moments and hypocentre."""
    realisation_ffp = tmp_path / "realisation.json"
    other = "ne" if initial == "sw" else "sw"
    faults: dict[str, sources.IsSource] = {"sw": SOUTH_WEST, "ne": NORTH_EAST}
    _write_realisation(realisation_ffp, faults, {initial: None, other: initial})
    geometry_path = tmp_path / "rupture" / "faults.geojson"
    rupture_path = tmp_path / "rupture.toml"
    geometry_path.parent.mkdir()

    generate_rupture.write_rupture_input(realisation_ffp, geometry_path, rupture_path)

    document = tomllib.loads(rupture_path.read_text())
    assert document["geometry"]["path"] == "rupture/faults.geojson"
    assert document["propagation"] == {
        "type": "predetermined",
        "parents": {other: initial},
        "model": RuptureGenerationConfig.read_from_defaults(VERSION).jump,
    }
    # A hypocentre at 7 km leaves the deep tapers where they are.
    assert "segments" not in document
    assert document["seed"] == Seeds.read_from_realisation(realisation_ffp).genslip_seed

    scenario = rupture_config.build(rupture_config.load(rupture_path))
    drawn = generate(
        scenario.realisation,
        scenario.medium,
        scenario.sources,
        scenario.model,
        seed=scenario.seed,
        jump_propagation_model=scenario.jump_model,
    )
    # The generator refuses slip whose moment strays from its source's, so each fault's
    # source carrying the realisation's magnitude is each fault drawn at it.
    magnitudes = Magnitudes.read_from_realisation(realisation_ffp).magnitudes
    assert set(drawn) == set(faults)
    for name, source in scenario.sources.items():
        assert magnitude_from_moment(source.moment_nm) == pytest.approx(
            magnitudes[name]
        )

    # The front leaves from the realisation's hypocentre.
    segment = drawn[initial]
    centres = segment.geometry.centres
    first = np.unravel_index(np.argmin(segment.onset_s), segment.onset_s.shape)
    hypocentre = crs.wgs_depth_to_projected(
        faults[initial].fault_coordinates_to_wgs_depth_coordinates(
            np.array([0.3, 0.6])
        ),
        faults[initial].crs,
    )
    east, north, depth = centres[first] * 1000.0
    assert np.hypot(east - hypocentre[0], north - hypocentre[1]) < 1000.0
    assert depth == pytest.approx(hypocentre[2], abs=1000.0)


def _point(depth_m: float, dip: float = 60.0) -> sources.Point:
    return sources.Point.from_lat_lon_depth(
        np.array([-42.0, 172.0, depth_m]),
        length_m=3000.0,
        width_m=2000.0,
        strike=40.0,
        dip=dip,
        dip_dir=130.0,
    )


@pytest.mark.parametrize("dip", [60.0, 90.0])
def test_point_source_is_drawn_on_its_patch(dip: float) -> None:
    """A point source becomes the plane it stands for, centred on it."""
    point = _point(5000.0, dip)
    plane = generate_rupture.point_plane(point)
    assert plane.length == pytest.approx(3.0)
    assert plane.width == pytest.approx(2.0)
    assert plane.strike == pytest.approx(40.0, abs=0.1)
    assert plane.dip == pytest.approx(dip)
    assert plane.top_m == pytest.approx(point.top_m)
    np.testing.assert_allclose(
        crs.wgs_depth_to_projected(plane.centroid, plane.crs),
        point.bounds,
        atol=1.0,
    )


def test_shallow_point_source_patch_stays_underground() -> None:
    """A patch that would break the surface is lowered until its top is at it."""
    plane = generate_rupture.point_plane(_point(500.0))
    assert plane.top_m == pytest.approx(0.0, abs=1e-6)
    assert plane.width == pytest.approx(2.0)


def test_point_source_realisation_draws(tmp_path: Path) -> None:
    """A point-source realisation writes input the generator draws."""
    realisation_ffp = tmp_path / "realisation.json"
    _write_realisation(realisation_ffp, {"point": _point(8000.0)}, {"point": None})
    rupture_path = tmp_path / "rupture.toml"
    generate_rupture.write_rupture_input(
        realisation_ffp, tmp_path / "faults.geojson", rupture_path
    )
    scenario = rupture_config.build(rupture_config.load(rupture_path))
    drawn = generate(
        scenario.realisation,
        scenario.medium,
        scenario.sources,
        scenario.model,
        seed=scenario.seed,
    )
    assert set(drawn) == {"point"}
    assert "propagation" not in tomllib.loads(rupture_path.read_text())


PROFILE = {
    "type": "profile",
    "depth_km": [5.0, 8.0, 15.0, 20.0],
    "values": [2, 1, 1, 2],
}


@pytest.mark.parametrize(
    ("profile", "depth_km", "expected"),
    [
        (PROFILE, 10.0, None),
        (PROFILE, 15.0, None),
        (PROFILE, 18.0, [5.0, 8.0, 18.0, 23.0]),
        ({"type": "constant", "value": 1.0}, 18.0, None),
        ({"type": "profile", "depth_km": [1.0, 2.0], "values": [1, 2]}, 18.0, None),
    ],
)
def test_deepened_taper(
    profile: dict, depth_km: float, expected: list[float] | None
) -> None:
    """The deep taper starts no shallower than the hypocentre, and keeps its width."""
    deepened = generate_rupture.deepened_taper(profile, depth_km)
    if expected is None:
        assert deepened is None
    else:
        assert deepened == profile | {"depth_km": expected}


def test_deep_hypocentre_moves_initial_fault_tapers() -> None:
    """Only the fault the rupture starts on has its deep tapers moved."""
    deep = _fault([(-42.0, 172.0), (-42.05, 172.1)], 90.0, 0.0, bottom_km=30.0)
    rupture_velocity = RuptureVelocity.read_from_defaults(VERSION)
    rupture = generate_rupture.build_rupture(
        RuptureGenerationConfig.read_from_defaults(VERSION),
        {"deep": deep, "other": NORTH_EAST},
        RupturePropagationConfig(
            rupture_causality_tree={"deep": None, "other": "deep"},
            jump_points={},
            # 24 km down a vertical fault 30 km wide.
            hypocentre=np.array([0.5, 0.8]),
        ),
        Magnitudes(magnitudes={"deep": BoldM(6.5), "other": BoldM(6.0)}),
        Rakes(rakes={"deep": 90.0, "other": 90.0}),
        VelocityModel1D.read_from_defaults(VERSION),
        rupture_velocity,
        Seeds.random_seeds(),
        Path("faults.geojson"),
    )
    segments = rupture["segments"]
    assert set(segments) == {"deep"}
    assert segments["deep"]["rise"]["factor"]["depth_km"] == pytest.approx(
        [5.0, 8.0, 24.0, 29.0]
    )
    assert segments["deep"]["speed"]["factor"]["depth_km"] == pytest.approx(
        [5.0, 8.0, 24.0, 29.0]
    )
    # The global tables are the defaults, for the other fault.
    assert rupture["rise"]["factor"]["depth_km"] == [5.0, 8.0, 15.0, 20.0]
    assert rupture["speed"]["factor"]["depth_km"] == [5.0, 8.0, 15.0, 20.0]


def test_slip_dependent_rupture_speed_is_refused(tmp_path: Path) -> None:
    """genslip's rvfrac_slip_sig has no counterpart in the generator."""
    rupture_velocity = RuptureVelocity.read_from_defaults(VERSION)
    with pytest.raises(ValueError, match="rvfrac_slip_sig"):
        generate_rupture.build_rupture(
            RuptureGenerationConfig.read_from_defaults(VERSION),
            {"a": NORTH_EAST},
            RupturePropagationConfig(
                rupture_causality_tree={"a": None},
                jump_points={},
                hypocentre=np.array([0.5, 0.5]),
            ),
            Magnitudes(magnitudes={"a": BoldM(6.0)}),
            Rakes(rakes={"a": 90.0}),
            VelocityModel1D(
                model=pd.DataFrame(
                    {
                        "thickness": [1.0],
                        "Vp": [5.0],
                        "Vs": [3.0],
                        "rho": [2.7],
                        "Qp": [100.0],
                        "Qs": [50.0],
                    }
                )
            ),
            dataclasses.replace(rupture_velocity, rvfrac_slip_sig=0.1),
            Seeds.random_seeds(),
            Path("faults.geojson"),
        )


def _two_fault_rupture(
    rupture_generation: RuptureGenerationConfig,
) -> dict:
    rupture_velocity = RuptureVelocity.read_from_defaults(VERSION)
    return generate_rupture.build_rupture(
        rupture_generation,
        {"sw": SOUTH_WEST, "ne": NORTH_EAST},
        RupturePropagationConfig(
            rupture_causality_tree={"sw": None, "ne": "sw"},
            jump_points={},
            hypocentre=np.array([0.3, 0.6]),
        ),
        Magnitudes(magnitudes={"sw": BoldM(6.5), "ne": BoldM(6.0)}),
        Rakes(rakes={"sw": 90.0, "ne": 90.0}),
        VelocityModel1D.read_from_defaults(VERSION),
        rupture_velocity,
        Seeds.random_seeds(),
        Path("faults.geojson"),
    )


@pytest.mark.parametrize("propagation", ["predetermined", "sampled", "likeliest"])
def test_propagation_type_is_written(propagation: str) -> None:
    """Only `predetermined` states the realisation's tree; the others leave it out."""
    rupture_generation = dataclasses.replace(
        RuptureGenerationConfig.read_from_defaults(VERSION), propagation=propagation
    )
    rupture = _two_fault_rupture(rupture_generation)
    expected = {"type": propagation, "model": rupture_generation.jump}
    if propagation == "predetermined":
        expected["parents"] = {"ne": "sw"}
    assert rupture["propagation"] == expected
    # The hypocentre, the generator's root, is the realisation's either way.
    assert rupture["hypocentre"]["segment"] == "sw"
    rupture_config._DECODER.decode(rupture | {"seed": 1})


@pytest.mark.parametrize("propagation", ["predetermined", "sampled", "likeliest"])
def test_single_fault_has_no_propagation(propagation: str) -> None:
    """A single fault has no tree, whatever the propagation type."""
    rupture_generation = dataclasses.replace(
        RuptureGenerationConfig.read_from_defaults(VERSION), propagation=propagation
    )
    assert (
        generate_rupture.propagation_table(
            rupture_generation,
            RupturePropagationConfig(
                rupture_causality_tree={"a": None},
                jump_points={},
                hypocentre=np.array([0.5, 0.5]),
            ),
            1,
        )
        is None
    )


@pytest.mark.parametrize("reach", ["sampled", "reference"])
def test_reach_passes_through(reach: str) -> None:
    """The jump table's `reach` reaches the generator's model unchanged."""
    defaults_ = RuptureGenerationConfig.read_from_defaults(VERSION)
    rupture_generation = dataclasses.replace(
        defaults_, jump=defaults_.jump | {"reach": reach}
    )
    rupture = _two_fault_rupture(rupture_generation)
    assert rupture["propagation"]["model"]["reach"] == reach
    decoded = rupture_config._DECODER.decode(rupture | {"seed": 1})
    assert decoded.propagation is not None
    assert decoded.propagation.model.reach == reach


def test_defaults_leave_propagation_and_reach_to_the_generator() -> None:
    """No defaults version sets either key, so each reads as before they existed."""
    for version in defaults.DefaultsVersion:
        rupture_generation = RuptureGenerationConfig.read_from_defaults(version)
        assert rupture_generation.propagation == "predetermined"
        assert "reach" not in rupture_generation.jump
        assert "propagation" not in rupture_generation.to_dict()


def test_old_realisation_reads_as_predetermined(tmp_path: Path) -> None:
    """A section written before `propagation` existed states the realisation's tree."""
    realisation_ffp = tmp_path / "realisation.json"
    _write_realisation(
        realisation_ffp, {"sw": SOUTH_WEST, "ne": NORTH_EAST}, {"sw": None, "ne": "sw"}
    )
    section = json.loads(realisation_ffp.read_text())["rupture_generation"]
    assert "propagation" not in section
    assert "reach" not in section["jump"]

    rupture_path = tmp_path / "rupture.toml"
    generate_rupture.write_rupture_input(
        realisation_ffp, tmp_path / "faults.geojson", rupture_path
    )
    propagation = tomllib.loads(rupture_path.read_text())["propagation"]
    assert propagation["type"] == "predetermined"
    assert propagation["parents"] == {"ne": "sw"}
    assert "reach" not in propagation["model"]


def test_chosen_propagation_round_trips(tmp_path: Path) -> None:
    """A non-default propagation is written to the realisation and read back."""
    realisation_ffp = tmp_path / "realisation.json"
    RealisationMetadata(
        name="test", version="1", tag="test", defaults_version=VERSION
    ).write_to_realisation(realisation_ffp)
    defaults_ = RuptureGenerationConfig.read_from_defaults(VERSION)
    chosen = dataclasses.replace(
        defaults_, propagation="likeliest", jump=defaults_.jump | {"reach": "reference"}
    )
    chosen.write_to_realisation(realisation_ffp)
    section = json.loads(realisation_ffp.read_text())["rupture_generation"]
    assert section["propagation"] == "likeliest"
    assert section["jump"]["reach"] == "reference"
    assert RuptureGenerationConfig.read_from_realisation(realisation_ffp) == chosen


def _write_multi_fault_input(
    tmp_path: Path, propagation: str, reach: str | None = None
) -> Path:
    """Write a two-fault realisation with these keys, and its generator input."""
    realisation_ffp = tmp_path / "realisation.json"
    # The realisation's tree starts on `sw`, which the generator roots its own at.
    _write_realisation(
        realisation_ffp, {"sw": SOUTH_WEST, "ne": NORTH_EAST}, {"sw": None, "ne": "sw"}
    )
    rupture_generation = RuptureGenerationConfig.read_from_realisation(realisation_ffp)
    jump = rupture_generation.jump | ({} if reach is None else {"reach": reach})
    dataclasses.replace(
        rupture_generation, propagation=propagation, jump=jump
    ).write_to_realisation(realisation_ffp)
    rupture_path = tmp_path / "rupture.toml"
    generate_rupture.write_rupture_input(
        realisation_ffp, tmp_path / "faults.geojson", rupture_path
    )
    return rupture_path


@pytest.mark.parametrize("propagation", ["sampled", "likeliest"])
def test_generator_draws_its_own_tree(tmp_path: Path, propagation: str) -> None:
    """`rupture-generator` draws the input end to end, with every fault in the SRF."""
    rupture_path = _write_multi_fault_input(tmp_path, propagation, "reference")
    srf_path = tmp_path / "realisation.srf"
    subprocess.run(
        [sys.executable, "-m", "rupture_generator.cli", rupture_path, srf_path],
        check=True,
    )
    assert srf_path.stat().st_size > 0

    scenario = rupture_config.build(rupture_config.load(rupture_path))
    # Two faults have one tree, rooted at the realisation's hypocentre.
    assert dict(scenario.realisation.tree) == {"sw": None, "ne": "sw"}


def _jumping_with(seed: int) -> Callable[..., Any]:
    """A jump rule drawing from its own generator, in place of the jump stream's."""

    def rule(*args: Any) -> Any:
        return first_arrival(*args[:-1], np.random.default_rng(seed))

    return rule


@pytest.mark.parametrize("reach", ["sampled", "reference"])
def test_reference_reach_starts_children_whatever_the_jump_stream(
    tmp_path: Path, reach: str
) -> None:
    """Under `reach = "reference"` the child's onsets don't depend on the jump's draws.

    Under `"sampled"` they do, so the comparison has something to fix.
    """
    scenario = rupture_config.build(
        rupture_config.load(_write_multi_fault_input(tmp_path, "likeliest", reach))
    )
    onsets = [
        generate(
            scenario.realisation,
            scenario.medium,
            scenario.sources,
            scenario.model,
            seed=scenario.seed,
            jump_rule=_jumping_with(jump_seed),
            jump_propagation_model=scenario.jump_model,
        )["ne"].onset_s
        for jump_seed in range(4)
    ]
    same = [np.array_equal(onsets[0], other) for other in onsets[1:]]
    assert all(same) if reach == "reference" else not all(same)


def test_medium_converts_units_and_reads_once() -> None:
    """Shear speed and density at the same positions cost one query, in km/s and
    g/cm^3, with positions passed on as metres in the realisation's CRS."""
    calls = []

    def query(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict[str, np.ndarray]:
        calls.append(np.stack([x, y, z], axis=-1))
        return {"vs": np.full(x.shape, 3500.0), "rho": np.full(x.shape, 2700.0)}

    medium = generate_rupture.nzcvm_medium(query)
    positions = np.array([[[1570.0, 5180.0, 10.0]]])
    np.testing.assert_allclose(medium.rigidity_pa(positions), 2.7 * 3.5**2 * 1e9)
    np.testing.assert_allclose(calls, [positions * 1000.0])
    medium.shear_speed_km_s(positions + 1.0)
    assert len(calls) == 2


def test_fields_carry_the_velocity_model_and_each_source(
    tmp_path: Path, nzcvm_settings: NZCVMSettings
) -> None:
    """Every point has the shear speed and density NZCVM gives at it, and
    `generate-stoch` gives each plane its own source's stress parameter."""
    realisation_ffp = tmp_path / "realisation.json"
    # Two faults in NZCVM's synthetic world, so the rupture jumps between them. The
    # first is traced in two legs, so it is two planes.
    _write_realisation(
        realisation_ffp,
        {
            "sw": _fault(
                [(-43.50, 172.20), (-43.525, 172.25), (-43.55, 172.30)], 60.0, 200.0
            ),
            "ne": _fault([(-43.58, 172.35), (-43.63, 172.45)], 45.0, 30.0),
        },
        {"sw": None, "ne": "sw"},
    )
    nzcvm_settings.write_to_realisation(realisation_ffp)
    fields_ffp = tmp_path / "realisation.h5"
    generate_rupture.generate_rupture(realisation_ffp, fields_ffp)
    assert fields_ffp.with_suffix(".toml").exists()

    points = fields.read_points(fields_ffp)
    easting, northing, depth = crs.wgs_depth_to_projected(
        np.c_[points.lat_deg, points.lon_deg, points.depth_km * 1000.0],
        crs.DEFAULT_CRS,
    ).T
    # SW4 hangs the SRF's depths from the topography, so the rock is read at the
    # ground's elevation (positive down) plus each point's depth.
    ground = Surface.load(nzcvm_settings.surface).transform(
        easting, northing, extrapolate=True
    )
    assert np.median(ground) < -50.0  # inland and above sea level, so it matters
    expected = velocity_model.point_query(
        nzcvm_settings,
        crs.DEFAULT_CRS,
        shapely.MultiPoint(np.c_[easting, northing]).convex_hull.buffer(1000.0),
        exclude=(BackusAveragedLayerConfig,),
    )(easting, northing, ground + depth)
    # The points hold single precision, as the SRF does.
    np.testing.assert_allclose(
        points.shear_speed_km_s, expected["vs"] / 1000.0, rtol=1e-3
    )
    np.testing.assert_allclose(
        points.density_g_cm3, expected["rho"] / 1000.0, rtol=1e-3
    )
    assert len(np.unique(points.shear_speed_km_s)) > 1

    dataclasses.replace(
        HFConfig.read_from_defaults(VERSION),
        segments={"ne": {"source": {"stress_drop_bars": 85.0}}},
    ).write_to_realisation(realisation_ffp)
    stoch_ffp = tmp_path / "stoch.h5"
    generate_stoch.generate_stoch(realisation_ffp, fields_ffp, stoch_ffp)
    planes = read_stoch(stoch_ffp)[2]
    assert [plane.attrs["source"] for plane in planes] == ["sw", "sw", "ne"]
    assert [float(plane.stress_drop.max()) for plane in planes] == [50.0, 50.0, 85.0]

    # The generator's own converter makes an SRF the workflow's readers accept.
    srf_ffp = tmp_path / "realisation.srf"
    assert cli.to_srf([str(fields_ffp), str(srf_ffp)]) == 0
    assert len(srf.read_srf(srf_ffp).header) == 3


def test_stoch_from_fields_matches_stoch_from_their_srf(tmp_path: Path) -> None:
    """A fields file and the SRF `rupture-to-srf` makes of it give the same stoch."""
    realisation_ffp = tmp_path / "realisation.json"
    _write_realisation(realisation_ffp, {"sw": SOUTH_WEST}, {"sw": None})
    rupture_ffp = tmp_path / "rupture.toml"
    generate_rupture.write_rupture_input(
        realisation_ffp, tmp_path / "faults.geojson", rupture_ffp
    )
    fields_ffp, srf_ffp = tmp_path / "rupture.h5", tmp_path / "rupture.srf"
    assert cli.main([str(rupture_ffp), str(fields_ffp)]) == 0
    assert cli.to_srf([str(fields_ffp), str(srf_ffp)]) == 0
    stochs = []
    for ffp in (fields_ffp, srf_ffp):
        generate_stoch.generate_stoch(realisation_ffp, ffp, ffp.with_suffix(".stoch"))
        stochs.append(read_stoch(ffp.with_suffix(".stoch")))

    (fields_dx, fields_dy, from_fields), (srf_dx, srf_dy, from_srf) = stochs
    # The SRF holds its plane headers in single precision, and the fields file its
    # geography in double, so the plane geometry agrees to single precision.
    assert (fields_dx, fields_dy) == pytest.approx((srf_dx, srf_dy), rel=1e-6)
    assert len(from_fields) == len(from_srf) == 2  # one per leg
    for fields_plane, srf_plane in zip(from_fields, from_srf, strict=True):
        assert fields_plane.attrs.pop("source") == "sw"
        assert fields_plane.attrs == pytest.approx(srf_plane.attrs, rel=1e-6)
        for name, grid in fields_plane.data_vars.items():
            if name == "moment":
                # The SRF holds the shear speed in cm/s, rounded to single precision.
                np.testing.assert_allclose(
                    grid.values, srf_plane[name].values, rtol=1e-6
                )
            else:
                np.testing.assert_array_equal(grid.values, srf_plane[name].values)


INTERFACE = defaults.source_overrides(VERSION, "interface", 20.0)


def _draw(rupture_path: Path) -> tuple[rupture_config.Scenario, Any]:
    scenario = rupture_config.build(rupture_config.load(rupture_path))
    return scenario, generate(
        scenario.realisation,
        scenario.medium,
        scenario.sources,
        scenario.model,
        seed=scenario.seed,
        jump_propagation_model=scenario.jump_model,
    )


def test_sources_are_drawn_with_their_own_tables(tmp_path: Path) -> None:
    """An interface source beside a crustal one is drawn with its own slip, rise and
    rupture speed, through the generator's strict reader."""
    realisation_ffp = tmp_path / "realisation.json"
    _write_realisation(
        realisation_ffp, {"sw": SOUTH_WEST, "ne": NORTH_EAST}, {"sw": None, "ne": "sw"}
    )
    crustal_path = tmp_path / "crustal.toml"
    generate_rupture.write_rupture_input(
        realisation_ffp, tmp_path / "faults.geojson", crustal_path
    )
    for config in (
        RuptureGenerationConfig.read_from_realisation(realisation_ffp),
        RuptureVelocity.read_from_defaults(VERSION),
    ):
        dataclasses.replace(
            config, segments={"ne": INTERFACE[config._config_key]}
        ).write_to_realisation(realisation_ffp)
    rupture_path = tmp_path / "rupture.toml"

    generate_rupture.write_rupture_input(
        realisation_ffp, tmp_path / "faults.geojson", rupture_path
    )

    config = rupture_config.load(rupture_path)
    assert set(config.segments) == {"ne"}
    interface = config.segments["ne"]
    assert interface.slip is not None and interface.rise is not None
    assert interface.slip.coefficient_of_variation == 0.85
    assert interface.rise.coefficient_of_variation == 0.85
    assert interface.speed is not None and interface.speed.velocity_fraction == 0.75
    assert config.slip.coefficient_of_variation == 0.75
    assert config.speed.velocity_fraction == 0.8

    # Drawn, the interface's front is 0.75 / 0.8 as fast as the crustal defaults draw it
    # where neither tapers it (8 to 15 km), and the crustal fault is drawn as before.
    scenario, drawn = _draw(rupture_path)
    _, crustal = _draw(crustal_path)
    assert isinstance(scenario.model, dict)
    assert scenario.model["ne"].slip == interface.slip
    depth = drawn["ne"].geometry.centres[..., 2]
    untapered = (depth > 8.0) & (depth < 15.0)
    assert untapered.any()
    np.testing.assert_allclose(
        drawn["ne"].speed_km_s[untapered],
        0.75 / 0.8 * crustal["ne"].speed_km_s[untapered],
    )
    np.testing.assert_array_equal(drawn["sw"].slip_m, crustal["sw"].slip_m)


def test_initial_fault_tapers_deepen_from_its_own_tables() -> None:
    """The fault the rupture starts on deepens its own tapers, and keeps its own tables."""
    deep = _fault([(-42.0, 172.0), (-42.05, 172.1)], 90.0, 0.0, bottom_km=30.0)
    rupture_generation = dataclasses.replace(
        RuptureGenerationConfig.read_from_defaults(VERSION),
        segments={"deep": {"rise": {"slip_coefficient": 0.9}}},
    )
    rupture_velocity = dataclasses.replace(
        RuptureVelocity.read_from_defaults(VERSION),
        segments={"deep": {"rvfrac": 0.7, "deep_depth": 20.0}},
    )
    rupture = generate_rupture.build_rupture(
        rupture_generation,
        {"deep": deep, "other": NORTH_EAST},
        RupturePropagationConfig(
            rupture_causality_tree={"deep": None, "other": "deep"},
            jump_points={},
            # 24 km down a vertical fault 30 km wide.
            hypocentre=np.array([0.5, 0.8]),
        ),
        Magnitudes(magnitudes={"deep": BoldM(6.5), "other": BoldM(6.0)}),
        Rakes(rakes={"deep": 90.0, "other": 90.0}),
        VelocityModel1D.read_from_defaults(VERSION),
        rupture_velocity,
        Seeds.random_seeds(),
        Path("faults.geojson"),
    )
    (initial,) = rupture["segments"].values()
    assert initial["rise"] == {
        "slip_coefficient": 0.9,
        "factor": rupture["rise"]["factor"] | {"depth_km": [5.0, 8.0, 24.0, 29.0]},
    }
    # Its own deep taper, from 17.5 to 22.5 km, starts at the hypocentre.
    assert initial["speed"]["velocity_fraction"] == 0.7
    assert initial["speed"]["factor"]["depth_km"] == pytest.approx(
        [5.0, 8.0, 24.0, 29.0]
    )
    assert rupture["speed"]["velocity_fraction"] == 0.8


def test_segments_of_no_source_are_refused() -> None:
    """A rupture speed for a source the realisation doesn't have fails loudly."""
    with pytest.raises(ValueError, match="elsewhere"):
        generate_rupture.build_rupture(
            RuptureGenerationConfig.read_from_defaults(VERSION),
            {"a": NORTH_EAST},
            RupturePropagationConfig(
                rupture_causality_tree={"a": None},
                jump_points={},
                hypocentre=np.array([0.5, 0.5]),
            ),
            Magnitudes(magnitudes={"a": BoldM(6.0)}),
            Rakes(rakes={"a": 90.0}),
            VelocityModel1D.read_from_defaults(VERSION),
            dataclasses.replace(
                RuptureVelocity.read_from_defaults(VERSION),
                segments={"elsewhere": INTERFACE["rupture_velocity"]},
            ),
            Seeds.random_seeds(),
            Path("faults.geojson"),
        )


ROUGH = {"amplitude_ratio": 0.005}
"""Graves & Pitarka's roughness, genslip's `alpha_rough` on the Broadband Platform."""


def test_smooth_realisation_is_unchanged(tmp_path: Path) -> None:
    """Without `roughness`, the realisation and the rupture file are as before it existed,
    and the generator draws smooth faults."""
    for version in defaults.DefaultsVersion:
        rupture_generation = RuptureGenerationConfig.read_from_defaults(version)
        assert rupture_generation.roughness == {}
        assert "roughness" not in rupture_generation.to_dict()

    realisation_ffp = tmp_path / "realisation.json"
    _write_realisation(realisation_ffp, {"ne": NORTH_EAST}, {"ne": None})
    assert (
        "roughness" not in json.loads(realisation_ffp.read_text())["rupture_generation"]
    )
    rupture_path = tmp_path / "rupture.toml"
    generate_rupture.write_rupture_input(
        realisation_ffp, tmp_path / "faults.geojson", rupture_path
    )
    assert "roughness" not in tomllib.loads(rupture_path.read_text())
    assert rupture_config.load(rupture_path).roughness.amplitude_ratio == 0.0


def test_roughness_reaches_the_generator(tmp_path: Path) -> None:
    """`roughness` round-trips through the realisation, becomes the rupture file's
    `[roughness]`, and moves the faults the generator draws on."""
    smooth_ffp = tmp_path / "smooth.json"
    _write_realisation(smooth_ffp, {"ne": NORTH_EAST}, {"ne": None})
    rough_ffp = tmp_path / "rough.json"
    rough_ffp.write_text(smooth_ffp.read_text())
    rough = dataclasses.replace(
        RuptureGenerationConfig.read_from_realisation(smooth_ffp), roughness=ROUGH
    )
    rough.write_to_realisation(rough_ffp)
    assert json.loads(rough_ffp.read_text())["rupture_generation"]["roughness"] == ROUGH
    assert RuptureGenerationConfig.read_from_realisation(rough_ffp) == rough

    drawn = {}
    for name, realisation_ffp in (("smooth", smooth_ffp), ("rough", rough_ffp)):
        rupture_path = tmp_path / f"{name}.toml"
        generate_rupture.write_rupture_input(
            realisation_ffp, tmp_path / f"{name}.geojson", rupture_path
        )
        _, drawn[name] = _draw(rupture_path)
    assert tomllib.loads(rupture_path.read_text())["roughness"] == ROUGH
    assert rupture_config.load(rupture_path).roughness == rupture_config.Roughness(
        amplitude_ratio=0.005
    )

    # Same seed, so only the roughness differs: the subfaults move by tens of metres,
    # and the slip drawn on them changes with them.
    smooth_centres = drawn["smooth"]["ne"].geometry.centres
    rough_centres = drawn["rough"]["ne"].geometry.centres
    shift_km = np.linalg.norm(rough_centres - smooth_centres, axis=-1)
    assert 0.0 < shift_km.max() < 1.0
    assert not np.array_equal(drawn["rough"]["ne"].slip_m, drawn["smooth"]["ne"].slip_m)


def test_source_roughness_passes_through(tmp_path: Path) -> None:
    """A source's own `roughness` is its `[segments.<name>.roughness]`."""
    rupture_generation = dataclasses.replace(
        RuptureGenerationConfig.read_from_defaults(VERSION),
        roughness=ROUGH,
        segments={"ne": {"roughness": {"keep_depth": True}}},
    )
    rupture = _two_fault_rupture(rupture_generation)
    assert rupture["roughness"] == ROUGH
    assert rupture["segments"]["ne"]["roughness"] == {"keep_depth": True}
    # The generator's reader starts the source's table from the global one.
    rupture_path = tmp_path / "rupture.toml"
    rupture_path.write_text(tomli_w.dumps(rupture))
    loaded = rupture_config.load(rupture_path)
    assert loaded.roughness == rupture_config.Roughness(amplitude_ratio=0.005)
    assert loaded.segments["ne"].roughness == rupture_config.Roughness(
        amplitude_ratio=0.005, keep_depth=True
    )
