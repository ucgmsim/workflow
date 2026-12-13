"""Tests for the vendored `workflow.bounding_box` module."""

import numpy as np
import pyproj
import pytest
import shapely
from hypothesis import given
from hypothesis import strategies as st

from workflow import bounding_box
from workflow.bounding_box import BoundingBox

CENTROIDS = st.tuples(
    st.floats(min_value=-46.0, max_value=-35.0),
    st.floats(min_value=167.0, max_value=178.0),
)
BEARINGS = st.floats(min_value=0.0, max_value=360.0, exclude_max=True)
EXTENTS = st.floats(min_value=1.0, max_value=500.0)

UPSTREAM_ATOL_M = 1e-6
"""How far, in metres, a corner may be from upstream's. Upstream's bounds are
(northing, easting) and ours (easting, northing), so the same rotation is
computed in another order and agrees only to rounding (about 1e-9 m)."""

UPSTREAM_ATOL_DEG = 1e-9
"""How far, in degrees, a corner or bearing may be from upstream's."""


def _upstream_bounds(theirs) -> np.ndarray:  # noqa: ANN001
    """Upstream's (northing, easting) bounds in our (easting, northing) order."""
    return theirs.bounds[:, ::-1]


@given(centroid=CENTROIDS, bearing=BEARINGS, extent_x=EXTENTS, extent_y=EXTENTS)
def test_matches_velocity_modelling(
    centroid: tuple[float, float], bearing: float, extent_x: float, extent_y: float
) -> None:
    """The vendored class should agree with the upstream one (NZTM), up to the
    axis order of its bounds and rounding."""
    upstream = pytest.importorskip("velocity_modelling.bounding_box")
    ours = BoundingBox.from_centroid_bearing_extents(
        centroid, bearing, extent_x, extent_y
    )
    theirs = upstream.BoundingBox.from_centroid_bearing_extents(
        centroid, bearing, extent_x, extent_y
    )
    np.testing.assert_allclose(
        ours.bounds, _upstream_bounds(theirs), rtol=0, atol=UPSTREAM_ATOL_M
    )
    np.testing.assert_allclose(
        ours.corners, theirs.corners, rtol=0, atol=UPSTREAM_ATOL_DEG
    )
    np.testing.assert_allclose(
        ours.origin, theirs.origin, rtol=0, atol=UPSTREAM_ATOL_DEG
    )
    for attribute in ["extent_x", "extent_y"]:
        assert getattr(ours, attribute) == pytest.approx(
            getattr(theirs, attribute), rel=0, abs=1e-9
        )
    for attribute in ["bearing", "great_circle_bearing"]:
        assert getattr(ours, attribute) == pytest.approx(
            getattr(theirs, attribute), rel=0, abs=UPSTREAM_ATOL_DEG
        )
    assert ours.area == pytest.approx(theirs.area, rel=1e-12)
    assert ours.polygon.equals_exact(
        shapely.transform(theirs.polygon, lambda c: c[:, ::-1]),
        tolerance=UPSTREAM_ATOL_M,
    )
    np.testing.assert_allclose(
        ours.pad((1, 2), (3, 4)).bounds,
        _upstream_bounds(theirs.pad((1, 2), (3, 4))),
        rtol=0,
        atol=UPSTREAM_ATOL_M,
    )
    np.testing.assert_allclose(
        BoundingBox.from_wgs84_coordinates(ours.corners).bounds,
        _upstream_bounds(upstream.BoundingBox.from_wgs84_coordinates(theirs.corners)),
        rtol=0,
        atol=UPSTREAM_ATOL_M,
    )


def test_from_wgs84_coordinates_round_trip() -> None:
    """Corners written to a realisation should read back to the same box."""
    box = BoundingBox.from_centroid_bearing_extents([-43.5, 172.6], 30.0, 100.0, 80.0)
    round_trip = BoundingBox.from_wgs84_coordinates(box.corners.tolist())
    np.testing.assert_allclose(round_trip.bounds, box.bounds, atol=1e-6)
    assert round_trip.extent_x == pytest.approx(100.0)
    assert round_trip.extent_y == pytest.approx(80.0)
    assert round_trip.area == pytest.approx(8000.0)
    assert round_trip.great_circle_bearing == pytest.approx(30.0, abs=1.0)
    assert "BoundingBox(" in repr(round_trip)


def test_bounding_box_for_geometry() -> None:
    """Oriented and axis-aligned boxes enclose the geometry."""
    geometry = shapely.Polygon([(0, 0), (1000, 1000), (0, 2000), (-1000, 1000)])
    oriented = BoundingBox.bounding_box_for_geometry(geometry)
    assert oriented.area == pytest.approx(2.0)
    axis_aligned = BoundingBox.bounding_box_for_geometry(geometry, axis_aligned=True)
    assert axis_aligned.area == pytest.approx(4.0)
    with pytest.raises(ValueError, match="Ill-defined geometry"):
        BoundingBox.bounding_box_for_geometry(shapely.Point(0, 0))


def test_minimum_area_bounding_box_for_polygons_masked() -> None:
    """The box covers the required polygon and the masked part of the optional one."""
    must_include = shapely.box(0, 0, 1000, 1000)
    may_include = shapely.box(0, 0, 3000, 1000)
    mask = shapely.box(-10000, -10000, 2000, 10000)
    box = bounding_box.minimum_area_bounding_box_for_polygons_masked(
        [must_include], [may_include], mask
    )
    assert isinstance(box, BoundingBox)
    assert box.area == pytest.approx(2.0)


REFERENCE_CENTROID = (-43.5, 172.6)


def _map_view_signed_area(bounds: np.ndarray) -> float:
    """Shoelace area of (easting, northing) bounds.

    Positive means the corners run counter-clockwise on a map.
    """
    east, north = bounds[:, 0], bounds[:, 1]
    return 0.5 * float(np.sum(east * np.roll(north, -1) - np.roll(east, -1) * north))


@given(centroid=CENTROIDS, bearing=BEARINGS, extent_x=EXTENTS, extent_y=EXTENTS)
def test_from_centroid_bearing_extents_invariants(
    centroid: tuple[float, float], bearing: float, extent_x: float, extent_y: float
) -> None:
    """Whatever the bearing, the box is centred on the centroid, has the
    requested side lengths, and lists its corners counter-clockwise starting
    from a bottom-left corner."""
    box = BoundingBox.from_centroid_bearing_extents(
        centroid, bearing, extent_x, extent_y
    )
    np.testing.assert_allclose(box.origin, centroid, atol=1e-8)
    assert sorted([box.extent_x, box.extent_y]) == pytest.approx(
        sorted([extent_x, extent_y])
    )
    assert box.area == pytest.approx(extent_x * extent_y)
    assert _map_view_signed_area(box.bounds) == pytest.approx(extent_x * extent_y * 1e6)
    centred_sums = (box.bounds - box.bounds.mean(axis=0)).sum(axis=1)
    assert centred_sums[0] <= centred_sums.min() + 1e-6


@pytest.mark.parametrize(
    ("bearing", "extent_x", "extent_y", "expected"),
    [
        (30.0, 100.0, 50.0, (30.0, 100.0, 50.0)),
        (90.0, 100.0, 50.0, (0.0, 50.0, 100.0)),
        (180.0, 100.0, 50.0, (0.0, 100.0, 50.0)),
        (210.0, 100.0, 50.0, (30.0, 100.0, 50.0)),
        (300.0, 100.0, 50.0, (30.0, 50.0, 100.0)),
        (120.0, 100.0, 50.0, (30.0, 50.0, 100.0)),
        (60.0, 100.0, 50.0, (330.0, 50.0, 100.0)),
    ],
)
def test_from_centroid_bearing_extents_canonical_form(
    bearing: float,
    extent_x: float,
    extent_y: float,
    expected: tuple[float, float, float],
) -> None:
    """Corners are stored counter-clockwise from the bottom-left corner.

    Equal rectangles therefore get one canonical (bearing, extent_x, extent_y).
    """
    box = BoundingBox.from_centroid_bearing_extents(
        REFERENCE_CENTROID, bearing, extent_x, extent_y
    )
    assert (box.bearing, box.extent_x, box.extent_y) == pytest.approx(
        expected, abs=1e-6
    )
    np.testing.assert_allclose(box.origin, REFERENCE_CENTROID, atol=1e-9)
    assert box.area == pytest.approx(extent_x * extent_y)
    assert _map_view_signed_area(box.bounds) > 0
    centred = box.bounds - box.bounds.mean(axis=0)
    assert int(centred.sum(axis=1).argmin()) == 0


def test_constructor_reorders_corners() -> None:
    """Corners given in any order are stored counter-clockwise from bottom-left."""
    # (easting, northing): 2 km east, 1 km north.
    expected = np.array([[0.0, 0.0], [2000.0, 0.0], [2000.0, 1000.0], [0.0, 1000.0]])
    for permutation in [[0, 1, 2, 3], [2, 0, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]]:
        box = BoundingBox(expected[permutation])
        np.testing.assert_array_equal(box.bounds, expected)
        assert box.extent_x == pytest.approx(2.0)
        assert box.extent_y == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("geometry", "axis_aligned"),
    [
        (shapely.Point(0, 0), False),
        (shapely.Point(0, 0), True),
        (shapely.LineString([(0, 0), (1000, 1000)]), False),
        (shapely.MultiPoint([(0, 0), (500, 500), (1000, 1000)]), False),
        (shapely.LineString([(0, 0), (1000, 0)]), True),
        # GEOS gives these a zero-area envelope with four corners (#259).
        (shapely.LineString([(0, 0), (0, 1000)]), True),
        (shapely.MultiPoint([(5, 5), (5, 7)]), True),
    ],
)
def test_bounding_box_for_degenerate_geometry_raises(
    geometry: shapely.Geometry, axis_aligned: bool
) -> None:
    """Points and lines have no well-defined enclosing rectangle.

    A diagonal line has a proper axis-aligned envelope, so only lines along an
    axis are degenerate in that mode.
    """
    with pytest.raises(ValueError, match=r"^Ill-defined geometry for bounding box\.$"):
        BoundingBox.bounding_box_for_geometry(geometry, axis_aligned=axis_aligned)


@pytest.mark.parametrize("bearing", [45.0, 135.0, 225.0, 315.0])
@pytest.mark.parametrize(
    ("extent_x", "extent_y"), [(10.0, 10.0), (100.0, 100.0), (100.0, 50.0)]
)
def test_diagonal_boxes_match_velocity_modelling(
    bearing: float, extent_x: float, extent_y: float
) -> None:
    """Boxes with a side along a diagonal have two corners tied for bottom-left.

    Random bearings almost never land on these ties, so check them directly:
    the vendored code must break the tie exactly as upstream does, or the
    same realisation would describe a different (rotated by 90°) domain.
    """
    upstream = pytest.importorskip("velocity_modelling.bounding_box")
    ours = BoundingBox.from_centroid_bearing_extents(
        REFERENCE_CENTROID, bearing, extent_x, extent_y
    )
    theirs = upstream.BoundingBox.from_centroid_bearing_extents(
        REFERENCE_CENTROID, bearing, extent_x, extent_y
    )
    np.testing.assert_allclose(
        ours.bounds, _upstream_bounds(theirs), rtol=0, atol=UPSTREAM_ATOL_M
    )
    assert ours.bearing == pytest.approx(theirs.bearing, rel=0, abs=UPSTREAM_ATOL_DEG)
    assert (ours.extent_x, ours.extent_y) == pytest.approx(
        (theirs.extent_x, theirs.extent_y), rel=0, abs=1e-9
    )


def test_square_at_45_degrees_keeps_requested_bearing() -> None:
    """A square at 45° has two equally bottom-left corners; the first one wins,
    so the box keeps the bearing it was created with."""
    box = BoundingBox.from_centroid_bearing_extents(
        REFERENCE_CENTROID, 45.0, 10.0, 10.0
    )
    assert box.bearing == pytest.approx(45.0)
    assert box.extent_x == pytest.approx(10.0)
    assert box.extent_y == pytest.approx(10.0)
    np.testing.assert_allclose(box.origin, REFERENCE_CENTROID, atol=1e-9)


@pytest.mark.parametrize("axis_aligned", [False, True])
def test_bounding_box_for_sub_square_metre_geometry(axis_aligned: bool) -> None:
    """Any positive area is well-defined, even a box under one square metre."""
    geometry = shapely.box(0.0, 0.0, 0.5, 0.5)
    box = BoundingBox.bounding_box_for_geometry(geometry, axis_aligned=axis_aligned)
    np.testing.assert_allclose(
        box.bounds, [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]], atol=1e-12
    )
    assert box.area == pytest.approx(0.25e-6)


UTM_19S = pyproj.CRS.from_epsg(32719)
"""UTM zone 19S, for a domain at Santiago, Chile."""


@pytest.mark.parametrize("bearing", [0.0, 30.0, 75.0])
def test_utm_box_against_the_ellipsoid(bearing: float) -> None:
    """A box in UTM has the requested shape on the ellipsoid, not only on the map.

    Side lengths are checked against `pyproj.Geod` geodesics (which differ from
    grid lengths by UTM's scale factor, within 0.1% here), and the box's
    true bearing against the geodesic azimuth from its centre to the middle of
    its top side.
    """
    centroid = (-33.45, -70.67)
    box = BoundingBox.from_centroid_bearing_extents(
        centroid, bearing, 100.0, 60.0, crs=UTM_19S
    )
    assert box.crs == UTM_19S
    np.testing.assert_allclose(box.origin, centroid, atol=1e-9)

    geod = pyproj.Geod(ellps="WGS84")
    lat, lon = box.corners.T
    _, _, sides = geod.inv(lon, lat, np.roll(lon, -1), np.roll(lat, -1))
    assert sorted(sides / 1000.0) == pytest.approx(
        sorted([box.extent_x, box.extent_y] * 2), rel=1e-3
    )

    top_middle = box.bounds[2:].mean(axis=0)
    top_lon, top_lat = pyproj.Transformer.from_crs(
        UTM_19S, 4326, always_xy=True
    ).transform(*top_middle)
    azimuth, _, _ = geod.inv(centroid[1], centroid[0], top_lon, top_lat)
    assert (box.true_bearing - azimuth + 180.0) % 360.0 - 180.0 == pytest.approx(
        0.0, abs=0.01
    )
    # 1.67 degrees west of the zone's meridian at 33.45 S, grid and true north
    # are about 1.67 sin(33.45) = 0.92 degrees apart.
    convergence = (box.true_bearing - box.bearing + 180.0) % 360.0 - 180.0
    assert abs(convergence) == pytest.approx(1.67 * np.sin(np.radians(33.45)), abs=0.01)


def test_utm_box_round_trips_its_corners() -> None:
    box = BoundingBox.from_centroid_bearing_extents(
        (34.05, -118.24), 20.0, 80.0, 50.0, crs=pyproj.CRS.from_epsg(32611)
    )
    again = BoundingBox.from_wgs84_coordinates(box.corners, crs=box.crs)
    np.testing.assert_allclose(again.bounds, box.bounds, atol=1e-6)
    assert again.crs == box.crs
    assert "EPSG:32611" in repr(again) or "32611" in repr(again)
    padded = box.pad((1, 1), (2, 2))
    assert padded.crs == box.crs
    assert (padded.extent_x, padded.extent_y) == pytest.approx((82.0, 54.0))
