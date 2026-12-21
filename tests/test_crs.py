"""Tests for `workflow.crs`, a realisation's projected CRS."""

import numpy as np
import pyproj
import pytest

from rupture_generator.geometry import crs as rupture_crs
from source_modelling import crs as source_crs
from source_modelling import sources
from workflow import crs

CHRISTCHURCH = np.array([[-43.53, 172.63]])
SANTIAGO = np.array([[-33.45, -70.67]])
LOS_ANGELES = np.array([[34.05, -118.24]])

# `workflow.crs` duplicates part of `source_modelling.crs` on purpose. These
# tests hold each copy equal to its counterpart on random points, so the two
# cannot drift apart silently.

DRIFT_CASES = [
    (pyproj.CRS.from_epsg(2193), (-41.0, 173.0)),
    (pyproj.CRS.from_epsg(32719), (-33.0, -70.5)),
    # A transverse Mercator centred on an event, with no authority code.
    (
        pyproj.CRS(
            "+proj=tmerc +lat_0=-33 +lon_0=-70.5 +k=1 +x_0=0 +y_0=0 +ellps=WGS84"
            " +units=m +no_defs +type=crs"
        ),
        (-33.0, -70.5),
    ),
]
"""CRSs to compare the copies in, each with the centre of the points."""


def random_lat_lon_depth(
    centre: tuple[float, float], shape: tuple[int, ...], seed: int
) -> np.ndarray:
    """Random (lat, lon, depth) within 4 degrees of a centre."""
    rng = np.random.default_rng(seed)
    points = np.empty((*shape, 3))
    points[..., 0] = centre[0] + rng.uniform(-4.0, 4.0, shape)
    points[..., 1] = centre[1] + rng.uniform(-4.0, 4.0, shape)
    points[..., 2] = rng.uniform(0.0, 40_000.0, shape)
    return points


def test_default_crs_is_source_modellings() -> None:
    assert crs.DEFAULT_CRS == source_crs.DEFAULT_CRS
    assert crs.DEFAULT_CRS.srs == source_crs.DEFAULT_CRS.srs


@pytest.mark.parametrize(("projected_crs", "centre"), DRIFT_CASES)
@pytest.mark.parametrize("shape", [(), (1,), (500,)])
@pytest.mark.parametrize("columns", [2, 3])
def test_conversions_match_source_modelling(
    projected_crs: pyproj.CRS,
    centre: tuple[float, float],
    shape: tuple[int, ...],
    columns: int,
) -> None:
    """Both directions are bit-identical to `source_modelling.crs`."""
    lat_lon = random_lat_lon_depth(centre, shape, seed=len(shape) + columns)[
        ..., :columns
    ]
    projected = crs.wgs_depth_to_projected(lat_lon, projected_crs)
    np.testing.assert_array_equal(
        projected, source_crs.wgs_depth_to_projected(lat_lon, projected_crs)
    )
    np.testing.assert_array_equal(
        crs.projected_to_wgs_depth(projected, projected_crs),
        source_crs.projected_to_wgs_depth(projected, projected_crs),
    )


@pytest.mark.parametrize(("projected_crs", "centre"), DRIFT_CASES)
def test_transformers_match_source_modelling(
    projected_crs: pyproj.CRS, centre: tuple[float, float]
) -> None:
    lat, lon = random_lat_lon_depth(centre, (200,), seed=1)[:, :2].T
    ours, theirs = (
        crs.transformers(projected_crs),
        source_crs.transformers(projected_crs),
    )
    easting, northing = ours[0].transform(lon, lat)
    np.testing.assert_array_equal((easting, northing), theirs[0].transform(lon, lat))
    np.testing.assert_array_equal(
        ours[1].transform(easting, northing), theirs[1].transform(easting, northing)
    )
    # Cached per CRS, like source_modelling's.
    assert crs.transformers(projected_crs) is ours


def test_conversion_defaults_to_nztm() -> None:
    lat_lon = random_lat_lon_depth((-41.0, 173.0), (50,), seed=2)
    np.testing.assert_array_equal(
        crs.wgs_depth_to_projected(lat_lon),
        source_crs.wgs_depth_to_projected(lat_lon),
    )
    projected = crs.wgs_depth_to_projected(lat_lon)
    np.testing.assert_array_equal(
        crs.projected_to_wgs_depth(projected),
        source_crs.projected_to_wgs_depth(projected),
    )


def test_conversions_refuse_swapped_axes_like_source_modelling() -> None:
    """Both copies refuse (lon, lat) given as (lat, lon), and the reverse."""
    lon_lat = np.array([172.6, -43.5])
    for convert in (crs.wgs_depth_to_projected, source_crs.wgs_depth_to_projected):
        with pytest.raises(ValueError, match="lon, lat instead of lat, lon"):
            convert(lon_lat)
    northing_easting = np.array([1e30, 1e30])
    for convert in (crs.projected_to_wgs_depth, source_crs.projected_to_wgs_depth):
        with pytest.raises(ValueError, match="northing, easting"):
            convert(northing_easting)


@pytest.mark.parametrize(
    "value",
    [
        "EPSG:2193",
        2193,
        "EPSG:32719",
        pyproj.CRS.from_epsg(2193),
        *(case[0] for case in DRIFT_CASES),
    ],
)
def test_validate_crs_matches_source_modelling(
    value: str | int | pyproj.CRS,
) -> None:
    assert crs.validate_crs(value) == source_crs.validate_crs(value)


@pytest.mark.parametrize("value", ["EPSG:4326", 4326])
def test_validate_crs_refuses_a_geographic_crs_like_source_modelling(
    value: str | int,
) -> None:
    for validate in (crs.validate_crs, source_crs.validate_crs):
        with pytest.raises(ValueError, match="must be a projected CRS"):
            validate(value)


def test_distance_m_measures_in_the_crs() -> None:
    a = random_lat_lon_depth((-41.0, 173.0), (100,), seed=3)
    b = random_lat_lon_depth((-41.0, 173.0), (100,), seed=4)
    expected = np.linalg.norm(
        source_crs.wgs_depth_to_projected(a, crs.DEFAULT_CRS)
        - source_crs.wgs_depth_to_projected(b, crs.DEFAULT_CRS),
        axis=-1,
    )
    np.testing.assert_array_equal(crs.distance_m(a, b, crs.DEFAULT_CRS), expected)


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


@pytest.mark.parametrize(("projected_crs", "centre"), DRIFT_CASES)
def test_bearings_match_source_modelling(
    projected_crs: pyproj.CRS, centre: tuple[float, float]
) -> None:
    """Convergence and grid-to-true bearing are bit-identical to source_modelling."""
    rng = np.random.default_rng(5)
    points = random_lat_lon_depth(centre, (100,), seed=5)
    for lat_lon, grid_bearing in zip(
        points, rng.uniform(0.0, 360.0, len(points)).tolist()
    ):
        assert crs.grid_convergence(lat_lon, projected_crs) == (
            source_crs.grid_convergence(lat_lon, projected_crs)
        )
        assert crs.grid_to_true_bearing(lat_lon, grid_bearing, projected_crs) == (
            source_crs.grid_to_true_bearing(lat_lon, grid_bearing, projected_crs)
        )


def test_bearings_default_to_nztm() -> None:
    lat_lon = np.array([-41.0, 175.0])
    assert crs.grid_to_true_bearing(lat_lon, 30.0) == (
        source_crs.grid_to_true_bearing(lat_lon, 30.0)
    )


def test_grid_convergence_refuses_a_point_outside_the_crs() -> None:
    """Both copies refuse a point where the CRS has no convergence."""
    utm_19s = pyproj.CRS.from_epsg(32719)
    for convergence in (crs.grid_convergence, source_crs.grid_convergence):
        with pytest.raises(ValueError, match="has no grid convergence"):
            convergence(np.array([0.0, 21.0]), utm_19s)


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


def test_check_same_names_the_sections_that_differ() -> None:
    utm = crs.parse_crs("EPSG:32759")
    assert crs.check_same(sources=crs.DEFAULT_CRS, domain=crs.DEFAULT_CRS) == (
        crs.DEFAULT_CRS
    )
    with pytest.raises(ValueError, match=r"sources section is in EPSG:2193.*domain"):
        crs.check_same(sources=crs.DEFAULT_CRS, domain=utm)
