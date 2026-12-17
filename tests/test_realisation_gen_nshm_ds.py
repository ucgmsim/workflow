"""Tests for the NSHM DS rupture realisation writer and its command."""

import importlib.resources
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gm_models.constants import TectType
from nshmdb import constants as nshmdb_constants
from nshmdb.read import NSHMDB
from source_modelling import focal_mechanism, magnitude_scaling, sources
from source_modelling.moment import BoldM
from workflow import defaults
from workflow.realisation_gen import common, nshm
from workflow.realisations import (
    EmpiricalParameters,
    Magnitudes,
    Rakes,
    RealisationMetadata,
    RupturePropagationConfig,
    SourceConfig,
)
from workflow.scripts import realisation_gen

VERSION = defaults.DefaultsVersion.v26_7_1Hz

# name: (ds_source_id, component_id, component, lon, lat, lower depth, strike, dip, rake, depth, magnitude)
_SOURCES = {
    "crustal": (1_000_001, 1, "crustal", 172.0, -43.5, 15.0, 30.0, 60.0, 90.0, 8.0, 6.5),
    "hikurangi": (2_000001, 2, "hikurangi", 177.0, -39.0, 40.0, 200.0, 15.0, 90.0, 20.0, 7.5),
    "hikurangi_surface": (2_000002, 2, "hikurangi", 177.0, -39.0, 40.0, 200.0, 15.0, 90.0, 0.0, 7.5),
    "slab": (4_000001, 4, "slab", 175.0, -38.0, 100.0, 40.0, 50.0, -90.0, 80.0, 7.0),
    "slab_east": (4_000002, 4, "slab", -179.9, -38.0, 100.0, 40.0, 50.0, -90.0, 80.0, 7.0),
    "puysegur_shallow": (3_000001, 3, "puysegur", 166.0, -46.0, 5.0, 40.0, 20.0, 90.0, 8.0, 7.0),
}  # fmt: skip
_COMPONENTS = {1: "crustal", 2: "hikurangi", 3: "puysegur", 4: "slab"}


def _rupture_id(name: str) -> int:
    """The ds_rupture_id of the only plane and depth of a source (ranks 1 and 1)."""
    source_id, *_, magnitude = _SOURCES[name]
    return source_id * 100_000 + round(magnitude * 100) * 100 + 11


@pytest.fixture
def nshm_db(tmp_path: Path) -> Path:
    """Write an NSHM database with one DS source per `_SOURCES` entry."""
    db_path = tmp_path / "nshmdb.db"
    schema = (importlib.resources.files("nshmdb.schema") / "schema.sql").read_text()
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript(schema)
        db.execute(
            "INSERT INTO metadata VALUES ('schema_version', ?)",
            (str(nshmdb_constants.SCHEMA_VERSION),),
        )
        for component_id, component in _COMPONENTS.items():
            db.execute(
                "INSERT INTO component VALUES (?, ?, ?)",
                (component_id, component, component),
            )
            db.execute(
                "INSERT INTO branch (branch_id, component_id, weight, ds_rate_set_id, nshm_tag)"
                " VALUES (?, ?, 1.0, ?, 'tag')",
                (component_id * 100 + 1, component_id, component_id * 100 + 1),
            )
        for (
            source_id,
            component_id,
            _,
            lon,
            lat,
            lower,
            strike,
            dip,
            rake,
            depth,
            magnitude,
        ) in _SOURCES.values():
            db.execute(
                "INSERT INTO ds_source VALUES (?, ?, ?, ?, ?, 0.0, ?, NULL)",
                (source_id, component_id, f"src{source_id}", lon, lat, lower),
            )
            db.execute(
                "INSERT INTO ds_nodal_plane VALUES (?, ?, ?, ?, 1.0)",
                (source_id, strike, dip, rake),
            )
            db.execute(
                "INSERT INTO ds_hypocentre_depth VALUES (?, ?, 1.0)", (source_id, depth)
            )
            db.execute(
                "INSERT INTO ds_mfd_bin VALUES (?, ?, ?, 0.01)",
                (component_id * 100 + 1, source_id, magnitude),
            )
    return db_path


def _run(nshm_db: Path, name: str, tmp_path: Path) -> Path:
    realisation_ffp = tmp_path / "out" / "realisation.json"
    with NSHMDB(nshm_db) as db:
        nshm.write_ds_rupture_realisation(
            db, _rupture_id(name), realisation_ffp, VERSION
        )
    return realisation_ffp


def test_missing_rupture(nshm_db: Path, tmp_path: Path) -> None:
    """An unknown ds_rupture_id raises a KeyError and writes nothing."""
    realisation_ffp = tmp_path / "realisation.json"
    with (
        NSHMDB(nshm_db) as db,
        pytest.raises(KeyError, match="No DS rupture with ds_rupture_id"),
    ):
        nshm.write_ds_rupture_realisation(
            db, 4_999_999_000_000, realisation_ffp, VERSION
        )
    assert not realisation_ffp.exists()


def test_command_missing_rupture(nshm_db: Path, tmp_path: Path) -> None:
    """The command reports an unknown ds_rupture_id and exits with code 1."""
    realisation_ffp = tmp_path / "realisation.json"
    result = CliRunner().invoke(
        realisation_gen.app,
        ["nshm-ds", str(nshm_db), "4999999000000", str(realisation_ffp), VERSION],
    )
    assert result.exit_code == 1
    assert f"No DS rupture with ds_rupture_id 4999999000000 in {nshm_db}." in (
        result.output
    )
    assert not realisation_ffp.exists()


@pytest.mark.parametrize(
    ("name", "tectonic_type", "tect_type"),
    [
        ("crustal", focal_mechanism.TectonicType.CRUSTAL, TectType.ACTIVE_SHALLOW),
        (
            "hikurangi",
            focal_mechanism.TectonicType.INTERFACE,
            TectType.SUBDUCTION_INTERFACE,
        ),
        ("slab", focal_mechanism.TectonicType.SLAB, TectType.SUBDUCTION_SLAB),
    ],
)
def test_realisation_per_tectonic_type(
    nshm_db: Path,
    tmp_path: Path,
    name: str,
    tectonic_type: focal_mechanism.TectonicType,
    tect_type: TectType,
) -> None:
    """The realisation has the DS rupture's magnitude, rake and plane, centred on its location."""
    _, _, _, lon, lat, _, strike, dip, rake, depth, magnitude = _SOURCES[name]
    realisation_ffp = _run(nshm_db, name, tmp_path)

    metadata = RealisationMetadata.read_from_realisation(realisation_ffp)
    assert metadata.name == f"DS rupture {_rupture_id(name)}"
    assert metadata.tag == "nshm-ds"
    assert metadata.region == "nz"
    source_name = metadata.name
    assert Magnitudes.read_from_realisation(realisation_ffp).magnitudes == {
        source_name: pytest.approx(magnitude)
    }
    assert Rakes.read_from_realisation(realisation_ffp).rakes == {source_name: rake}
    assert (
        EmpiricalParameters.read_from_realisation(realisation_ffp).tect_type
        == tect_type
    )
    assert RupturePropagationConfig.read_from_realisation(
        realisation_ffp
    ).hypocentre == pytest.approx([0.5, 0.5])

    (fault,) = SourceConfig.read_from_realisation(
        realisation_ffp
    ).source_geometries.values()
    assert isinstance(fault, sources.Fault)
    (plane,) = fault.planes
    assert plane.centroid == pytest.approx([lat, lon, depth * 1000], abs=1e-3)
    assert plane.strike == pytest.approx(strike, abs=0.5)
    assert plane.dip == pytest.approx(dip, abs=0.5)
    length, _ = magnitude_scaling.magnitude_to_length_width(
        common.SCALING_RELATIONS[tectonic_type],
        BoldM(magnitude),
        rake,
    )
    assert plane.length == pytest.approx(length, rel=1e-3)


def test_surface_plane_is_shifted_down(nshm_db: Path, tmp_path: Path) -> None:
    """A plane above the surface moves down to depth 0, with a warning."""
    with pytest.warns(UserWarning, match="Shifting the plane down"):
        realisation_ffp = _run(nshm_db, "hikurangi_surface", tmp_path)
    (fault,) = SourceConfig.read_from_realisation(
        realisation_ffp
    ).source_geometries.values()
    assert fault.bounds[:, 2].min() == pytest.approx(0, abs=1e-6)


def test_warns_below_lower_seismogenic_depth(nshm_db: Path, tmp_path: Path) -> None:
    """A plane that reaches below the lower seismogenic depth is kept, with a warning."""
    with pytest.warns(UserWarning, match="lower seismogenic depth"):
        realisation_ffp = _run(nshm_db, "puysegur_shallow", tmp_path)
    assert realisation_ffp.exists()


def test_slab_source_east_of_180(nshm_db: Path, tmp_path: Path) -> None:
    """A slab source with lon < 0 passes the EPSG:2193 check and keeps its location."""
    realisation_ffp = _run(nshm_db, "slab_east", tmp_path)
    (fault,) = SourceConfig.read_from_realisation(
        realisation_ffp
    ).source_geometries.values()
    assert isinstance(fault, sources.Fault)
    lat, lon, depth = fault.planes[0].centroid
    assert (lat, depth) == pytest.approx((-38.0, 80_000), abs=1e-3)
    assert (lon - -179.9 + 180) % 360 - 180 == pytest.approx(0, abs=1e-6)
