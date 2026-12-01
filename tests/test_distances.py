"""Tests for workflow.distances."""

import numpy as np
import pytest
import xarray as xr

from qcore import coordinates
from source_modelling import sources
from workflow import distances, realisations
from workflow.scripts import im_calc


def test_calculate_distances_reports_rx_ry_ry0_in_km() -> None:
    # A vertical, north-striking 20 km plane centred on the origin (NZTM),
    # with one station 10 km east of the centroid and one 30 km north.
    centroid_nztm = np.array([5_180_000.0, 1_570_000.0, 5_000.0])
    plane = sources.Plane.from_centroid_strike_dip(
        coordinates.nztm_to_wgs_depth(centroid_nztm),
        dip=90.0,
        length=20.0,
        width=10.0,
        strike_nztm=0.0,
    )
    stations_nztm = centroid_nztm[:2] + np.array([[0.0, 10_000.0], [30_000.0, 0.0]])
    stations = coordinates.nztm_to_wgs_depth(stations_nztm)
    broadband = xr.Dataset(
        coords={
            "station": ["EAST", "NRTH"],
            "latitude": ("station", stations[:, 0]),
            "longitude": ("station", stations[:, 1]),
        }
    )

    result = distances.calculate_distances(
        realisations.SourceConfig(source_geometries={"plane": plane}),
        np.array([*coordinates.nztm_to_wgs_depth(centroid_nztm[:2]), 5.0]),
        broadband,
    )

    assert result.rx is not None and result.ry0 is not None
    assert abs(result.rx.sel(station="EAST").item()) == pytest.approx(10.0, abs=0.1)
    assert result.ry0.sel(station="EAST").item() == pytest.approx(0.0, abs=0.1)
    assert result.ry0.sel(station="NRTH").item() == pytest.approx(20.0, abs=0.1)
    assert set(result.as_dict()) <= set(im_calc.COORDINATE_METADATA)
