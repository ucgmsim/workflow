"""Tests for the nshm2022-to-realisation script."""

import importlib.resources
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import typer
from pyproj import Geod

from nshmdb.read import FaultSection, Rupture
from source_modelling.sources import Fault, Plane
from workflow import crs as realisation_crs
from workflow import defaults
from workflow.realisations import (
    Magnitudes,
    Rakes,
    RealisationMetadata,
    RupturePropagationConfig,
    SourceConfig,
)
from workflow.scripts import nshm2022_to_realisation


class _DatabaseReachedError(Exception):
    """Raised by the mocked database to stop generation once it is reached."""


def test_creates_missing_realisation_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The realisation's parent directory is created before the first write."""

    def stop(*_args: object, **_kwargs: object) -> None:
        raise _DatabaseReachedError

    monkeypatch.setattr(nshm2022_to_realisation, "NSHMDB", stop)
    realisation_ffp = tmp_path / "new_dir" / "realisation.json"

    with pytest.raises(_DatabaseReachedError):
        nshm2022_to_realisation.generate_realisation(
            tmp_path / "db.db",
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
    fault_name, hypocentre = nshm2022_to_realisation.find_fault_and_hypocentre(
        {"vertical": fault}, lat, lon, dhypo=0.3
    )
    assert fault_name == "vertical"
    assert hypocentre == pytest.approx([0.5, 0.3], abs=1e-6)


def test_find_hypocentre_on_vertical_fault_without_dhypo() -> None:
    """Without dhypo, a lat/lon on a vertical fault asks for a depth."""
    fault = _vertical_fault()
    lat, lon, _ = fault.fault_coordinates_to_wgs_depth_coordinates(np.array([0.5, 0.0]))
    with pytest.raises(ValueError, match="dhypo"):
        nshm2022_to_realisation.find_fault_and_hypocentre({"vertical": fault}, lat, lon)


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
    fault_name, hypocentre = nshm2022_to_realisation.find_fault_and_hypocentre(
        {"other": other, "dipping": dipping}, lat, lon
    )
    assert fault_name == "dipping"
    assert hypocentre == pytest.approx([0.5, 0.0], abs=1e-4)


def test_find_hypocentre_on_dipping_fault() -> None:
    """Dipping faults are located from lat/lon alone, as before."""
    fault = _dipping_fault()
    lat, lon, _ = fault.fault_coordinates_to_wgs_depth_coordinates(np.array([0.5, 0.0]))
    fault_name, hypocentre = nshm2022_to_realisation.find_fault_and_hypocentre(
        {"dipping": fault}, lat, lon
    )
    assert fault_name == "dipping"
    assert hypocentre == pytest.approx([0.5, 0.0], abs=1e-4)


def test_find_hypocentre_not_on_any_fault() -> None:
    """A point on no fault still reports that it is not on any fault."""
    with pytest.raises(ValueError, match="not on any fault"):
        nshm2022_to_realisation.find_fault_and_hypocentre(
            {"vertical": _vertical_fault(), "dipping": _dipping_fault()},
            -40.0,
            170.0,
        )


# A small NSHM database in the schema that nshmdb.read reads. Fault "Alpha" has
# three fault sections in a line, fault "Beta" one, 2 km east of Alpha's end.
_SECTIONS = [
    # (nshm_id, fault, name, trace (lon, lat), rake)
    (0, "Alpha", "Alpha 0", [[172.0, -43.5], [172.05, -43.45]], 170.0),
    (1, "Alpha", "Alpha 1", [[172.05, -43.45], [172.1, -43.4]], -170.0),
    (2, "Alpha", "Alpha 2", [[172.1, -43.4], [172.15, -43.35]], 180.0),
    (3, "Beta", "Beta 0", [[172.175, -43.35], [172.225, -43.3]], 90.0),
]
_RUPTURES = {
    # nshm_id: (sections in rupture order, rate in each of two branches)
    7: ([0, 1, 2, 3], (1e-3, 3e-3)),
    8: ([0, 2], (2e-3, 0.0)),  # skips Alpha 1
    9: ([3], (5e-4, 5e-4)),
}
_WEIGHTS = (0.25, 0.75)


@pytest.fixture
def nshm_db(tmp_path: Path) -> Path:
    """Write a crustal NSHM database with two branches."""
    db_path = tmp_path / "nshmdb.db"
    schema = (importlib.resources.files("nshmdb.schema") / "schema.sql").read_text()
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript(schema)
        db.execute(
            "INSERT INTO component VALUES (1, 'crustal', 'Active Shallow Crust', 'rs')"
        )
        db.execute("INSERT INTO point_source_rate_set VALUES (1, 1, 'nrml')")
        for branch_id, weight in enumerate(_WEIGHTS, start=1):
            db.execute(
                "INSERT INTO fault_rate_set VALUES (?, 1, ?)",
                (branch_id, f"inv{branch_id}"),
            )
            db.execute(
                "INSERT INTO branch (branch_id, component_id, weight, fault_rate_set_id,"
                " point_source_rate_set_id, nshm_tag) VALUES (?, 1, ?, ?, 1, ?)",
                (branch_id, weight, branch_id, f"tag{branch_id}"),
            )
        db.executemany(
            "INSERT INTO fault VALUES (?, 1, ?, ?)", [(1, 10, "Alpha"), (2, 11, "Beta")]
        )
        db.executemany(
            "INSERT INTO fault_section VALUES (?, ?, ?, ?, ?, 60.0, 115.0, ?, 0.0, 15.0, 0.0, 1.0)",
            [
                (
                    nshm_id + 1,
                    1 if fault == "Alpha" else 2,
                    nshm_id,
                    name,
                    json.dumps(trace),
                    rake,
                )
                for nshm_id, fault, name, trace, rake in _SECTIONS
            ],
        )
        for rupture_id, (nshm_id, (sections, rates)) in enumerate(
            _RUPTURES.items(), start=1
        ):
            db.execute(
                "INSERT INTO rupture VALUES (?, 1, ?, 7.0, 180.0, 100.0, 20.0)",
                (rupture_id, nshm_id),
            )
            db.executemany(
                "INSERT INTO rupture_section VALUES (?, ?, ?)",
                [
                    (rupture_id, position, section + 1)
                    for position, section in enumerate(sections)
                ],
            )
            db.executemany(
                "INSERT INTO rupture_rate VALUES (?, ?, ?)",
                [
                    (branch_id, rupture_id, rate)
                    for branch_id, rate in enumerate(rates, start=1)
                    if rate > 0
                ],
            )
    return db_path


def _section(fault_name: str, name: str, rake: float = 90.0) -> FaultSection:
    return FaultSection(
        0, fault_name, name, np.zeros((2, 2)), 60.0, 90.0, rake, 0.0, 10.0
    )


def test_fault_sections_crustal() -> None:
    """Each crustal fault, and each part of a split one, gets its fault's sections."""
    alpha = [_section("Alpha", "a0"), _section("Alpha", "a2")]
    beta = [_section("Beta", "b0")]
    rupture = Rupture("crustal", 1, 7.0, 90.0, 1.0, 1.0, [*alpha, *beta])
    assert nshm2022_to_realisation.fault_sections(
        rupture, ["Alpha (1)", "Alpha (2)", "Beta"]
    ) == {"Alpha (1)": alpha, "Alpha (2)": alpha, "Beta": beta}


def test_fault_sections_crustal_name_with_parenthesis() -> None:
    """A fault name that itself ends in parentheses is not taken for a part."""
    sections = [_section("Wairau (offshore)", "w0")]
    rupture = Rupture("crustal", 1, 7.0, 90.0, 1.0, 1.0, sections)
    assert nshm2022_to_realisation.fault_sections(rupture, ["Wairau (offshore)"]) == {
        "Wairau (offshore)": sections
    }


def test_fault_sections_subduction() -> None:
    """Each subduction fault section is its own fault."""
    first, second = _section("Hikurangi", "s1"), _section("Hikurangi", "s2")
    rupture = Rupture("hikurangi", 1, 8.0, 90.0, 1.0, 1.0, [first, second])
    assert nshm2022_to_realisation.fault_sections(
        rupture, ["Hikurangi: s1", "Hikurangi: s2"]
    ) == {"Hikurangi: s1": [first], "Hikurangi: s2": [second]}


def test_mean_rake_wraps() -> None:
    """Rakes either side of 180 degrees average to 180, not 0."""
    rake = nshm2022_to_realisation.mean_rake(
        [_section("A", "a", 170.0), _section("A", "b", -170.0)]
    )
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
    draws = [nshm2022_to_realisation.draw_initial_fault(faults) for _ in range(10_000)]
    # The standard error of the proportion is about 0.003.
    assert draws.count("short") / len(draws) == pytest.approx(1 / 11, abs=0.015)

    np.random.seed(1)
    assert [
        nshm2022_to_realisation.draw_initial_fault(faults) for _ in range(100)
    ] == draws[:100]


def test_generate_realisation_from_database(nshm_db: Path, tmp_path: Path) -> None:
    """A rupture from the database becomes a realisation in EPSG:2193."""
    realisation_ffp = tmp_path / "realisation.json"
    nshm2022_to_realisation.generate_realisation(
        nshm_db, 7, realisation_ffp, defaults.DefaultsVersion.v26_7_1Hz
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


def test_generate_realisation_with_skipped_sections(
    nshm_db: Path, tmp_path: Path
) -> None:
    """A rupture that skips a fault section has one source for each part."""
    realisation_ffp = tmp_path / "realisation.json"
    nshm2022_to_realisation.generate_realisation(
        nshm_db,
        8,
        realisation_ffp,
        defaults.DefaultsVersion.v26_7_1Hz,
        initial_fault="Alpha (1)",
        jump_cutoff=20,
    )
    source_config = SourceConfig.read_from_realisation(realisation_ffp)
    assert set(source_config.source_geometries) == {"Alpha (1)", "Alpha (2)"}


def test_generate_realisation_missing_rupture(nshm_db: Path, tmp_path: Path) -> None:
    """A rupture the database does not have stops with an error."""
    with pytest.raises(typer.Exit):
        nshm2022_to_realisation.generate_realisation(
            nshm_db,
            1234,
            tmp_path / "realisation.json",
            defaults.DefaultsVersion.v26_7_1Hz,
        )


def test_generate_realisation_unknown_initial_fault(
    nshm_db: Path, tmp_path: Path
) -> None:
    """An initial fault that is not in the rupture stops with an error."""
    with pytest.raises(typer.Exit):
        nshm2022_to_realisation.generate_realisation(
            nshm_db,
            9,
            tmp_path / "realisation.json",
            defaults.DefaultsVersion.v26_7_1Hz,
            initial_fault="Alpha",
        )
