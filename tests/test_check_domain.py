"""Tests for the check_domain script."""

from pathlib import Path

import numpy as np
import pytest
import srf
import typer

from workflow import crs as realisation_crs
from workflow.bounding_box import BoundingBox
from workflow.defaults import DefaultsVersion
from workflow.realisations import DomainParameters, RealisationMetadata, Resolution
from workflow.scripts import check_domain

RESOLUTION_KM = 10.0
DEPTH_KM = 40.0
FAULT_DEPTH_KM = 5.0


@pytest.fixture
def domain() -> BoundingBox:
    """A 100 km x 100 km domain around Christchurch."""
    return BoundingBox.from_centroid_bearing_extents(
        np.array([-43.53, 172.63]), 0.0, 100.0, 100.0
    )


def _write_inputs(
    tmp_path: Path, domain: BoundingBox, trace: np.ndarray
) -> tuple[Path, Path, Path]:
    """Write a realisation, a vertical two-point SRF along ``trace`` (easting,
    northing in the domain's CRS), and a velocity model."""
    realisation_ffp = tmp_path / "realisation.json"
    RealisationMetadata(
        name="Test_REL01", version="1", defaults_version=DefaultsVersion.v26_7_1Hz
    ).write_to_realisation(realisation_ffp)
    domain_parameters = DomainParameters(domain=domain, depth=DEPTH_KM, duration=60.0)
    domain_parameters.write_to_realisation(realisation_ffp)
    Resolution(resolution=RESOLUTION_KM).write_to_realisation(realisation_ffp)

    lat_lon = realisation_crs.projected_to_wgs_depth(trace, domain.crs)
    n = len(lat_lon)
    values = {
        "lon": lat_lon[:, 1],
        "lat": lat_lon[:, 0],
        "dep": np.full(n, FAULT_DEPTH_KM),
        "stk": np.full(n, 90.0),
        "dip": np.full(n, 90.0),
        "area": np.full(n, 1e10),
        "tinit": np.zeros(n),
        "dt": np.full(n, 0.1),
        "rake": np.zeros(n),
        "slip1": np.full(n, 100.0),
    }
    points = srf.Points(
        **{name: np.asarray(value, dtype=np.float32) for name, value in values.items()}
    )
    plane = srf.Plane(
        elon=float(lat_lon[:, 1].mean()),
        elat=float(lat_lon[:, 0].mean()),
        nstk=n,
        ndip=1,
        len=1.0,
        wid=1.0,
        stk=90.0,
        dip=90.0,
        dtop=FAULT_DEPTH_KM,
        shyp=0.0,
        dhyp=0.0,
    )
    srf_ffp = tmp_path / "realisation.srf"
    srf.write(
        srf_ffp,
        srf.Srf(
            planes=[plane],
            points=points,
            slip_rate=srf.SlipRate.from_pulses([[0.0, 1.0, 0.0]] * n),
        ),
    )

    velocity_model = tmp_path / "Velocity_Model"
    velocity_model.mkdir()
    size = (
        4
        * domain_parameters.nx(RESOLUTION_KM)
        * domain_parameters.ny(RESOLUTION_KM)
        * domain_parameters.nz(RESOLUTION_KM)
    )
    for component in ["rho3dfile.d", "vp3dfile.p", "vs3dfile.s", "in_basin_mask.b"]:
        with open(velocity_model / component, "wb") as handle:
            handle.truncate(size)
    return realisation_ffp, srf_ffp, velocity_model


def test_fault_well_inside_domain_passes(tmp_path: Path, domain: BoundingBox) -> None:
    """A fault far from every edge of the domain passes the check."""
    # The domain polygon is (easting, northing) in the domain's CRS.
    min_e, min_n, max_e, max_n = domain.polygon.bounds
    centre_n = (min_n + max_n) / 2
    trace = np.array([[min_e + 30_000, centre_n], [max_e - 30_000, centre_n]])
    check_domain.check_domain(*_write_inputs(tmp_path, domain, trace))


def test_fault_close_to_domain_edge_fails(tmp_path: Path, domain: BoundingBox) -> None:
    """A fault inside the domain but within 1 km of its edge fails the check."""
    # The domain polygon is (easting, northing) in the domain's CRS.
    min_e, _min_n, max_e, max_n = domain.polygon.bounds
    edge_n = max_n - 500.0
    trace = np.array([[min_e + 20_000, edge_n], [max_e - 20_000, edge_n]])
    with pytest.raises(typer.Exit):
        check_domain.check_domain(*_write_inputs(tmp_path, domain, trace))
