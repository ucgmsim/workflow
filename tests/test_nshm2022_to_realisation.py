"""Tests for the nshm2022-to-realisation script."""

from pathlib import Path

import numpy as np
import pytest

from qcore import coordinates
from source_modelling.sources import Fault, Plane
from workflow import defaults
from workflow.realisations import RealisationMetadata
from workflow.scripts import nshm2022_to_realisation


def test_nztm_planes_from_nshmdb_are_read_in_easting_northing() -> None:
    """A fault nshmdb 2026.10.2 builds in NZTM (northing, easting) comes back as
    the same fault in EPSG:2193 (easting, northing)."""
    plane = Plane.from_centroid_strike_dip(
        np.array([-43.5, 172.0]), 45.0, 20.0, 10.0, dtop=0.0, strike=30.0, dip_dir=120.0
    )
    fault = Fault([plane, Plane(plane.bounds + (plane.bounds[1] - plane.bounds[0]))])
    # How nshmdb 2026.10.2 builds a plane from its corners.
    from_nshmdb = Fault(
        [Plane(coordinates.wgs_depth_to_nztm(each.corners)) for each in fault.planes]
    )

    rebuilt = nshm2022_to_realisation.from_nztm_planes(from_nshmdb)

    np.testing.assert_allclose(rebuilt.corners, fault.corners, atol=1e-9)
    assert rebuilt.dip_dir == pytest.approx(fault.dip_dir)


class _DatabaseReachedError(Exception):
    """Raised by the mocked database to stop generation once it is reached."""


def test_creates_missing_realisation_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The realisation's parent directory is created before the first write."""

    def stop(*_args: object, **_kwargs: object) -> None:
        raise _DatabaseReachedError

    monkeypatch.setattr(nshm2022_to_realisation.nshmdb, "NSHMDB", stop)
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
