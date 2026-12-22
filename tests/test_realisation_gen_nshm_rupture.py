"""Tests for the NSHM fault rupture realisation writer and its command."""

import importlib.resources
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from pyproj import Geod
from scipy.cluster.hierarchy import DisjointSet
from typer.testing import CliRunner, Result

from nshmdb import constants as nshmdb_constants
from nshmdb.read import NSHMDB, FaultSection
from source_modelling import magnitude_scaling, moment
from source_modelling.sources import Fault, Plane
from workflow import crs as realisation_crs
from workflow import defaults
from workflow.realisation_gen import nshm
from workflow.realisations import (
    Magnitudes,
    Rakes,
    RealisationMetadata,
    RupturePropagationConfig,
    SourceConfig,
)
from workflow.scripts import realisation_gen


class _DatabaseReachedError(Exception):
    """Raised by the mocked database to stop generation once it is reached."""


def test_creates_missing_realisation_directory(tmp_path: Path) -> None:
    """The realisation's parent directory is created before the first write."""

    class StopDatabase:
        def rupture(self, *_args: object, **_kwargs: object) -> None:
            raise _DatabaseReachedError

    realisation_ffp = tmp_path / "new_dir" / "realisation.json"

    with pytest.raises(_DatabaseReachedError):
        nshm.write_fault_rupture_realisation(
            StopDatabase(),  # ty: ignore[invalid-argument-type]
            1,
            realisation_ffp,
            defaults.DefaultsVersion.v26_7_1Hz,
        )

    metadata = RealisationMetadata.read_from_realisation(realisation_ffp)
    assert metadata.name == "Rupture 1"


_X0, _Y0 = 1_570_000.0, 5_180_000.0
# A 10 km grid-north trace, (easting, northing) in EPSG:2193.
_TRACE = np.array([[_X0, _Y0], [_X0, _Y0 + 10_000]])


def _vertical_fault() -> Fault:
    return Fault([Plane.from_projected_trace(_TRACE, 0, 15_000, 90, dip_dir_grid=0)])


def _dipping_fault() -> Fault:
    return Fault([Plane.from_projected_trace(_TRACE, 0, 15_000, 60, dip_dir_grid=90)])


def test_find_hypocentre_on_vertical_fault_with_dhypo() -> None:
    """A lat/lon on a vertical fault is located when dhypo supplies the depth."""
    fault = _vertical_fault()
    lat, lon, _ = fault.fault_coordinates_to_wgs_depth_coordinates(np.array([0.5, 0.0]))
    fault_name, hypocentre = nshm.find_fault_and_hypocentre(
        {"vertical": fault}, lat, lon, dhypo=0.3
    )
    assert fault_name == "vertical"
    assert hypocentre == pytest.approx([0.5, 0.3], abs=1e-6)


def test_find_hypocentre_on_vertical_fault_without_dhypo() -> None:
    """Without dhypo, a lat/lon on a vertical fault asks for a depth."""
    fault = _vertical_fault()
    lat, lon, _ = fault.fault_coordinates_to_wgs_depth_coordinates(np.array([0.5, 0.0]))
    with pytest.raises(ValueError, match="dhypo"):
        nshm.find_fault_and_hypocentre({"vertical": fault}, lat, lon)


def test_find_hypocentre_skips_vertical_fault_not_containing_point() -> None:
    """A vertical fault the point is not on does not trigger the depth error."""
    other = Fault(
        [
            Plane.from_projected_trace(
                _TRACE + np.array([50_000.0, 0.0]), 0, 15_000, 90, dip_dir_grid=0
            )
        ]
    )
    dipping = _dipping_fault()
    lat, lon, _ = dipping.fault_coordinates_to_wgs_depth_coordinates(
        np.array([0.5, 0.0])
    )
    fault_name, hypocentre = nshm.find_fault_and_hypocentre(
        {"other": other, "dipping": dipping}, lat, lon
    )
    assert fault_name == "dipping"
    assert hypocentre == pytest.approx([0.5, 0.0], abs=1e-4)


def test_find_hypocentre_on_dipping_fault() -> None:
    """Dipping faults are located from lat/lon alone, as before."""
    fault = _dipping_fault()
    lat, lon, _ = fault.fault_coordinates_to_wgs_depth_coordinates(np.array([0.5, 0.0]))
    fault_name, hypocentre = nshm.find_fault_and_hypocentre(
        {"dipping": fault}, lat, lon
    )
    assert fault_name == "dipping"
    assert hypocentre == pytest.approx([0.5, 0.0], abs=1e-4)


def test_find_hypocentre_not_on_any_fault() -> None:
    """A point on no fault still reports that it is not on any fault."""
    with pytest.raises(ValueError, match="not on any fault"):
        nshm.find_fault_and_hypocentre(
            {"vertical": _vertical_fault(), "dipping": _dipping_fault()},
            -40.0,
            170.0,
        )


# A small NSHM database in the schema that nshmdb.read reads. Fault "Alpha" has
# three fault sections in a line, fault "Beta" one, 2 km east of Alpha's end.
# The ids follow the nshmdb scheme: component_id * 1000000 + the NSHM number.
# The script reads no rates, so the database has no branches and no rates.
_CRUSTAL = 1_000_000
_FAULTS = {"Alpha": 10, "Beta": 11}  # name: nshm_parent_id
_SECTIONS = [
    # (nshm_fault_id, fault, name, trace (lon, lat), rake)
    (0, "Alpha", "Alpha 0", [[172.0, -43.5], [172.05, -43.45]], 170.0),
    (1, "Alpha", "Alpha 1", [[172.05, -43.45], [172.1, -43.4]], -170.0),
    (2, "Alpha", "Alpha 2", [[172.1, -43.4], [172.15, -43.35]], 180.0),
    (3, "Beta", "Beta 0", [[172.175, -43.35], [172.225, -43.3]], 90.0),
]
_RUPTURES = {
    # nshm_rupture_index: nshm_fault_ids in rupture order
    7: [0, 1, 2, 3],
    8: [0, 2],  # skips Alpha 1
    9: [3],
}


@pytest.fixture
def nshm_db(tmp_path: Path) -> Path:
    """Write a crustal NSHM database with fault sections and ruptures."""
    db_path = tmp_path / "nshmdb.db"
    schema = (importlib.resources.files("nshmdb.schema") / "schema.sql").read_text()
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript(schema)
        db.execute(
            "INSERT INTO metadata VALUES ('schema_version', ?)",
            (str(nshmdb_constants.SCHEMA_VERSION),),
        )
        db.execute(
            "INSERT INTO component VALUES (1, 'crustal', 'Active Shallow Crust')"
        )
        db.executemany(
            "INSERT INTO fault VALUES (?, 1, ?, ?)",
            [(_CRUSTAL + parent, parent, name) for name, parent in _FAULTS.items()],
        )
        db.executemany(
            "INSERT INTO fault_section VALUES (?, ?, ?, ?, ?, 60.0, 115.0, ?, 0.0, 15.0)",
            [
                (
                    _CRUSTAL + nshm_fault_id,
                    _CRUSTAL + _FAULTS[fault],
                    nshm_fault_id,
                    name,
                    json.dumps(trace),
                    rake,
                )
                for nshm_fault_id, fault, name, trace, rake in _SECTIONS
            ],
        )
        for index, sections in _RUPTURES.items():
            db.execute(
                "INSERT INTO fault_rupture VALUES (?, 1, ?, 7.0, 180.0, 100.0, 20.0)",
                (_CRUSTAL + index, index),
            )
            db.executemany(
                "INSERT INTO fault_rupture_section VALUES (?, ?, ?)",
                [
                    (_CRUSTAL + index, position, _CRUSTAL + section)
                    for position, section in enumerate(sections)
                ],
            )
    return db_path


@pytest.fixture
def db(nshm_db: Path) -> Iterator[NSHMDB]:
    """The open NSHM database."""
    with NSHMDB(nshm_db) as db:
        yield db


def _section(fault_name: str, name: str, rake: float = 90.0) -> FaultSection:
    return FaultSection(
        fault_section_id=0,
        nshm_fault_id=0,
        fault_name=fault_name,
        name=name,
        trace=np.zeros((2, 2)),
        dip=60.0,
        dip_direction=90.0,
        rake=rake,
        upper_depth=0.0,
        lower_depth=10.0,
    )


def test_mean_rake_wraps() -> None:
    """Rakes either side of 180 degrees average to 180, not 0."""
    rake = nshm.mean_rake([_section("A", "a", 170.0), _section("A", "b", -170.0)])
    assert abs((rake + 180) % 360 - 180) == pytest.approx(180)


def test_draw_initial_fault_in_proportion_to_area() -> None:
    """A fault with a tenth of the area is drawn a tenth as often."""
    short_trace = np.array([[_X0, _Y0], [_X0, _Y0 + 1_000]])
    faults = {
        "long": _vertical_fault(),
        "short": Fault(
            [Plane.from_projected_trace(short_trace, 0, 15_000, 90, dip_dir_grid=0)]
        ),
    }
    assert faults["long"].area() == pytest.approx(10 * faults["short"].area())

    np.random.seed(1)
    draws = [nshm.draw_initial_fault(faults) for _ in range(10_000)]
    # The standard error of the proportion is about 0.003.
    assert draws.count("short") / len(draws) == pytest.approx(1 / 11, abs=0.015)

    np.random.seed(1)
    assert [nshm.draw_initial_fault(faults) for _ in range(100)] == draws[:100]


def test_generate_realisation_from_database(db: NSHMDB, tmp_path: Path) -> None:
    """A rupture from the database becomes a realisation in EPSG:2193."""
    realisation_ffp = tmp_path / "realisation.json"
    nshm.write_fault_rupture_realisation(
        db, _CRUSTAL + 7, realisation_ffp, defaults.DefaultsVersion.v26_7_1Hz
    )

    source_config = SourceConfig.read_from_realisation(realisation_ffp)
    assert source_config.crs == realisation_crs.DEFAULT_CRS
    faults = source_config.source_geometries
    assert set(faults) == {"Alpha", "Beta"}
    for fault in faults.values():
        assert fault.crs == realisation_crs.DEFAULT_CRS
    alpha, beta_fault = faults["Alpha"], faults["Beta"]
    assert isinstance(alpha, Fault)
    assert isinstance(beta_fault, Fault)
    # The top edge follows the stored trace, in (lon, lat).
    np.testing.assert_allclose(alpha.corners[0, :2], [-43.5, 172.0], atol=1e-9)
    beta = beta_fault.planes[0]
    np.testing.assert_allclose(beta.corners[0, :2], [-43.35, 172.175], atol=1e-9)
    np.testing.assert_allclose(beta.corners[1, :2], [-43.3, 172.225], atol=1e-9)
    # The planes dip 60 degrees in the true direction 115 degrees.
    geod = Geod(ellps="WGS84")
    top, bottom = beta.corners[0], beta.corners[3]
    azimuth, _, distance = geod.inv(top[1], top[0], bottom[1], bottom[0])
    assert azimuth % 360 == pytest.approx(115.0, abs=0.01)
    assert distance == pytest.approx(15_000 / np.tan(np.radians(60)), rel=1e-3)

    rakes = Rakes.read_from_realisation(realisation_ffp)
    assert rakes["Alpha"] == pytest.approx(180.0)
    assert rakes["Beta"] == pytest.approx(90.0)
    assert set(Magnitudes.read_from_realisation(realisation_ffp).magnitudes) == {
        "Alpha",
        "Beta",
    }
    propagation = RupturePropagationConfig.read_from_realisation(realisation_ffp)
    assert set(propagation.rupture_causality_tree) == {"Alpha", "Beta"}


def test_generate_realisation_with_skipped_sections(db: NSHMDB, tmp_path: Path) -> None:
    """A rupture that skips a fault section has one source for each part."""
    realisation_ffp = tmp_path / "realisation.json"
    nshm.write_fault_rupture_realisation(
        db,
        _CRUSTAL + 8,
        realisation_ffp,
        defaults.DefaultsVersion.v26_7_1Hz,
        initial_fault="Alpha (1)",
        jump_cutoff=20,
    )
    source_config = SourceConfig.read_from_realisation(realisation_ffp)
    assert set(source_config.source_geometries) == {"Alpha (1)", "Alpha (2)"}


def test_generate_realisation_missing_rupture(db: NSHMDB, tmp_path: Path) -> None:
    """A rupture the database does not have raises a KeyError."""
    with pytest.raises(KeyError, match="No rupture with fault_rupture_id 1001234"):
        nshm.write_fault_rupture_realisation(
            db,
            _CRUSTAL + 1234,
            tmp_path / "realisation.json",
            defaults.DefaultsVersion.v26_7_1Hz,
        )


def test_generate_realisation_unknown_initial_fault(db: NSHMDB, tmp_path: Path) -> None:
    """An initial fault that is not in the rupture raises a ValueError."""
    with pytest.raises(ValueError, match="Initial fault 'Alpha' not found"):
        nshm.write_fault_rupture_realisation(
            db,
            _CRUSTAL + 9,
            tmp_path / "realisation.json",
            defaults.DefaultsVersion.v26_7_1Hz,
            initial_fault="Alpha",
        )


def test_generate_realisation_rejects_lone_latitude(db: NSHMDB, tmp_path: Path) -> None:
    """A latitude without a longitude raises a ValueError."""
    with pytest.raises(ValueError, match="Both latitude and longitude"):
        nshm.write_fault_rupture_realisation(
            db,
            _CRUSTAL + 7,
            tmp_path / "realisation.json",
            defaults.DefaultsVersion.v26_7_1Hz,
            lat_hypo=-43.5,
        )


def _invoke(nshm_db: Path, rupture_id: int, tmp_path: Path, *options: str) -> Result:
    return CliRunner().invoke(
        realisation_gen.app,
        [
            "nshm-rupture",
            str(nshm_db),
            str(rupture_id),
            str(tmp_path / "realisation.json"),
            defaults.DefaultsVersion.v26_7_1Hz,
            *options,
        ],
    )


def test_command_unknown_rupture_exits_with_code_1(
    nshm_db: Path, tmp_path: Path
) -> None:
    """The command reports an unknown rupture and exits with code 1."""
    result = _invoke(nshm_db, _CRUSTAL + 1234, tmp_path)
    assert result.exit_code == 1
    assert f"No rupture with fault_rupture_id {_CRUSTAL + 1234} in {nshm_db}." in (
        result.output
    )


def test_command_unknown_initial_fault_exits_with_code_1(
    nshm_db: Path, tmp_path: Path
) -> None:
    """The command reports an unknown initial fault and exits with code 1."""
    result = _invoke(nshm_db, _CRUSTAL + 9, tmp_path, "--initial-fault", "Alpha")
    assert result.exit_code == 1
    assert "Initial fault 'Alpha' not found in rupture" in result.output


def test_command_lone_latitude_exits_with_code_1(nshm_db: Path, tmp_path: Path) -> None:
    """The command reports a lone latitude and exits with code 1."""
    result = _invoke(nshm_db, _CRUSTAL + 7, tmp_path, "--lat-hypo", "-43.5")
    assert result.exit_code == 1
    assert "Both latitude and longitude must be supplied." in result.output


def _vertical_fault_of_length(length: float) -> Fault:
    """A vertical 15 km deep fault with a grid-north trace ``length`` metres long."""
    trace = np.array([[_X0, _Y0], [_X0, _Y0 + length]])
    return Fault([Plane.from_projected_trace(trace, 0, 15_000, 90, dip_dir_grid=0)])


def _magnitude_estimation_faults() -> dict[str, Fault]:
    """Two faults of 300 km² and 600 km²."""
    return {
        "a": _vertical_fault_of_length(20_000),
        "b": _vertical_fault_of_length(40_000),
    }


@pytest.mark.parametrize("merged", [False, True])
def test_default_magnitude_estimation_conserves_moment(merged: bool) -> None:
    """The per-fault moments sum to the Leonard (2014) moment of the total area."""
    faults = _magnitude_estimation_faults()
    components = DisjointSet(list(faults))
    if merged:
        components.merge("a", "b")
    rake = 0.0

    magnitudes = nshm.default_magnitude_estimation(
        faults, components, rake, nshm.SamplingStrategy.maximising
    )

    total_area = sum(fault.area() for fault in faults.values())
    expected_magnitude = magnitude_scaling.area_to_magnitude(
        magnitude_scaling.ScalingRelation.LEONARD2014,
        total_area,
        rake,
        random=False,
    )
    total_moment = sum(
        moment.magnitude_to_moment(magnitude, bold_m=True)
        for magnitude in magnitudes.values()
    )
    assert total_moment == pytest.approx(
        moment.magnitude_to_moment(expected_magnitude, bold_m=True)
    )


def test_default_magnitude_estimation_splits_components_by_area_to_three_halves() -> (
    None
):
    """Separate components share the moment in proportion to ``area ** 1.5``."""
    faults = _magnitude_estimation_faults()
    components = DisjointSet(list(faults))

    magnitudes = nshm.default_magnitude_estimation(
        faults, components, 0.0, nshm.SamplingStrategy.maximising
    )

    moment_ratio = moment.magnitude_to_moment(
        magnitudes["a"], bold_m=True
    ) / moment.magnitude_to_moment(magnitudes["b"], bold_m=True)
    assert moment_ratio == pytest.approx(
        (faults["a"].area() / faults["b"].area()) ** 1.5
    )


def test_default_magnitude_estimation_splits_component_by_fault_area() -> None:
    """Faults in one component share its moment in proportion to their area."""
    faults = _magnitude_estimation_faults()
    components = DisjointSet(list(faults))
    components.merge("a", "b")

    magnitudes = nshm.default_magnitude_estimation(
        faults, components, 0.0, nshm.SamplingStrategy.maximising
    )

    moment_ratio = moment.magnitude_to_moment(
        magnitudes["a"], bold_m=True
    ) / moment.magnitude_to_moment(magnitudes["b"], bold_m=True)
    assert moment_ratio == pytest.approx(faults["a"].area() / faults["b"].area())
