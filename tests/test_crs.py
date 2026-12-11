"""Tests for `workflow.crs`, a realisation's projected CRS."""

import numpy as np
import pyproj
import pytest

from rupture_generator.geometry import crs as rupture_crs
from source_modelling import sources
from workflow import crs

CHRISTCHURCH = np.array([[-43.53, 172.63]])
SANTIAGO = np.array([[-33.45, -70.67]])
LOS_ANGELES = np.array([[34.05, -118.24]])


@pytest.mark.parametrize("value", ["EPSG:2193", 2193, pyproj.CRS.from_epsg(2193)])
def test_parse_crs_reads_nztm(value: str | int | pyproj.CRS) -> None:
    assert crs.parse_crs(value) == crs.DEFAULT_CRS


@pytest.mark.parametrize(
    "value",
    [
        "EPSG:2193",
        "EPSG:32719",
        # A transverse Mercator centred on an event, with no authority code.
        (
            "+proj=tmerc +lat_0=-33 +lon_0=-70.5 +k=1 +x_0=0 +y_0=0 +ellps=WGS84"
            " +units=m +no_defs +type=crs"
        ),
    ],
)
def test_crs_round_trips_through_its_string(value: str) -> None:
    """A realisation stores its CRS as a string and reads back an equal one."""
    original = crs.parse_crs(value)
    stored = crs.crs_to_string(original)
    assert crs.parse_crs(stored) == original


def test_crs_to_string_prefers_the_authority_code() -> None:
    assert crs.crs_to_string(pyproj.CRS.from_epsg(2193)) == "EPSG:2193"
    custom = pyproj.CRS("+proj=tmerc +lon_0=-70.5 +ellps=WGS84 +units=m")
    assert crs.crs_to_string(custom).startswith("PROJCRS[")


@pytest.mark.parametrize("value", ["EPSG:4326", "not a crs", "EPSG:2272"])
def test_parse_crs_refuses_what_is_not_projected_in_metres(value: str) -> None:
    """Geographic CRSs, nonsense and US-foot state planes are refused."""
    with pytest.raises(ValueError):
        crs.parse_crs(value)


@pytest.mark.parametrize(
    ("lat_lon", "epsg"),
    [
        (SANTIAGO, 32719),
        (LOS_ANGELES, 32611),
        (CHRISTCHURCH, 32759),
        # Across the antimeridian the zone is the one at 180, not at 0.
        (np.array([[-17.0, 179.0], [-17.0, -179.5]]), 32760),
        (np.array([[-17.0, 179.5], [-17.0, -178.0]]), 32701),
    ],
)
def test_utm_crs(lat_lon: np.ndarray, epsg: int) -> None:
    assert crs.utm_crs(lat_lon) == pyproj.CRS.from_epsg(epsg)


def test_nztm_covers_new_zealand() -> None:
    """NZ, including the offshore Puysegur trench, passes in EPSG:2193."""
    crs.check_coverage(
        crs.DEFAULT_CRS,
        np.array([[-43.53, 172.63], [-36.85, 174.76], [-49.5, 163.8]]),
        "the sources",
    )


@pytest.mark.parametrize(
    ("lat_lon", "utm"), [(SANTIAGO, "EPSG:32719"), (LOS_ANGELES, "EPSG:32611")]
)
def test_nztm_refuses_chile_and_california(lat_lon: np.ndarray, utm: str) -> None:
    """Outside New Zealand, NZTM fails with an error naming the right UTM zone,
    and that UTM zone passes."""
    with pytest.raises(ValueError, match=rf"the sources lie outside it.*{utm}"):
        crs.check_coverage(crs.DEFAULT_CRS, lat_lon, "the sources")
    crs.check_coverage(crs.parse_crs(utm), lat_lon, "the sources")


def test_coverage_refuses_a_stretching_crs_without_an_area_of_use() -> None:
    """A custom CRS has no area of use, so the scale error decides."""
    custom = crs.parse_crs("+proj=tmerc +lon_0=173 +ellps=GRS80 +units=m")
    crs.check_coverage(custom, CHRISTCHURCH, "the domain")
    with pytest.raises(ValueError, match="stretches lengths by up to"):
        crs.check_coverage(custom, SANTIAGO, "the domain")


def test_coverage_of_nothing_passes() -> None:
    crs.check_coverage(crs.DEFAULT_CRS, np.empty((0, 2)), "nothing")


def test_coverage_tolerances_are_the_rupture_generators() -> None:
    """A realisation that passes here passes the rupture generator's own check."""
    assert crs.AREA_MARGIN_DEG == rupture_crs.AREA_MARGIN_DEG
    assert crs.MAXIMUM_SCALE_ERROR == rupture_crs.MAXIMUM_SCALE_ERROR


def test_check_sources_reads_every_corner() -> None:
    utm = pyproj.CRS.from_epsg(32719)
    point = sources.Point.from_lat_lon_depth(
        np.array([-33.45, -70.67, 10_000.0]),
        length_m=1000.0,
        width_m=1000.0,
        strike=0.0,
        dip=45.0,
        dip_dir=90.0,
        crs=utm,
    )
    plane = sources.Plane.from_centroid_strike_dip(
        np.array([-33.0, -71.0, 20_000.0]), 30.0, 50.0, 20.0, strike=10.0, crs=utm
    )
    crs.check_sources(utm, [point, plane, sources.Fault([plane])])
    np.testing.assert_allclose(
        crs.source_points([point, plane])[0], [-33.45, -70.67], atol=1e-9
    )
    assert crs.source_points([point, plane]).shape == (5, 2)


def test_check_sources_refuses_a_source_in_another_crs() -> None:
    plane = sources.Plane.from_centroid_strike_dip(
        np.array([-43.5, 172.6, 10_000.0]), 60.0, 20.0, 10.0, strike=45.0
    )
    with pytest.raises(ValueError, match="A source is in EPSG:2193"):
        crs.check_sources(pyproj.CRS.from_epsg(32759), [plane])
