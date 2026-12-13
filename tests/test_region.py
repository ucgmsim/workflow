"""Tests for workflow.region: the land mask and the region in the metadata."""

from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pyproj
import pytest
import schema
import shapely

from workflow import crs as realisation_crs
from workflow import region
from workflow.crs import DEFAULT_CRS
from workflow.defaults import DefaultsVersion
from workflow.realisations import RealisationMetadata

UTM_19S = pyproj.CRS.from_epsg(32719)
UTM_60S = pyproj.CRS.from_epsg(32760)


def projected_point(lat: float, lon: float, crs: pyproj.CRS) -> shapely.Point:
    return shapely.Point(
        realisation_crs.wgs_depth_to_projected(np.array([lat, lon]), crs)
    )


def around(lat: float, lon: float, crs: pyproj.CRS, radius_m: float) -> shapely.Polygon:
    return shapely.buffer(projected_point(lat, lon, crs), radius_m)


@pytest.mark.parametrize(
    ("lat", "lon", "on_land"),
    [
        (-43.53, 172.63, True),  # Christchurch
        (-41.29, 174.78, True),  # Wellington
        (-46.90, 168.13, True),  # Oban, Stewart Island
        (-42.00, 168.00, False),  # Tasman Sea
        (-48.02, 166.60, False),  # The Snares (subantarctic, clipped out)
        (-50.70, 166.10, False),  # Auckland Islands (subantarctic, clipped out)
    ],
)
def test_nz_land_mask_real_coastline(lat: float, lon: float, on_land: bool) -> None:
    """The NZ mask is EPSG:2193 (easting, northing), without the subantarctic islands."""
    mask = region.land_mask("nz", DEFAULT_CRS)
    assert shapely.contains(mask, projected_point(lat, lon, DEFAULT_CRS)) == on_land


def make_square(x: float, y: float, size: float) -> shapely.Polygon:
    """Helper to create a square polygon with bottom-left corner at (x,y)."""
    return shapely.Polygon(
        [(x, y), (x + size, y), (x + size, y + size), (x, y + size), (x, y)]
    )


def test_nz_land_mask_asks_region_geo_for_the_mainland() -> None:
    """The nz mask is clipped to its box, and kept in (easting, northing)."""
    easting, northing = 1567688, 5180826
    island = make_square(easting, northing, 1000)
    other = make_square(easting + 5000, northing, 2000)
    coast = gpd.GeoDataFrame(geometry=[island, other], crs="EPSG:2193")
    with patch("region_geo.get_coastline", return_value=coast) as get_coastline:
        result = region.land_mask("nz", DEFAULT_CRS, near=shapely.Point(0, 0))
    # `near` does not change the nz mask: it has a box of its own.
    get_coastline.assert_called_once_with(
        region="nz", bbox=region.LAND_MASK_BBOXES["nz"], crs="EPSG:2193"
    )
    expected = shapely.union(island, other)
    assert shapely.area(shapely.symmetric_difference(result, expected)) < 1e-6


def _bumped_rectangle(
    x: float, y: float, width: float, height: float, bump: float
) -> shapely.LinearRing:
    """A rectangle whose top edge has a vertex pushed out by ``bump`` metres."""
    return shapely.LinearRing(
        [
            (x, y),
            (x + width, y),
            (x + width, y + height),
            (x + width / 2, y + height + bump),
            (x, y + height),
        ]
    )


@pytest.mark.parametrize("bumped_island", ["south", "north"])
def test_land_mask_simplify_tolerance_is_100m(bumped_island: str) -> None:
    """Each island is simplified with a 100 m tolerance: a 100.5 m feature survives.

    A tolerance of even 101 m would remove the bump and shrink the outline by
    at least half a square kilometre.
    """
    x = 1567688
    y = 5180826
    south = _bumped_rectangle(
        x, y, 20000, 10000, 100.5 if bumped_island == "south" else 0
    )
    north = _bumped_rectangle(
        x + 50000, y, 10000, 10000, 100.5 if bumped_island == "north" else 0
    )
    coast = gpd.GeoDataFrame(
        geometry=[shapely.Polygon(south), shapely.Polygon(north)], crs="EPSG:2193"
    )
    with patch("region_geo.get_coastline", return_value=coast):
        result = region.land_mask("nz", DEFAULT_CRS)

    expected = shapely.union(
        shapely.Polygon(south.coords).simplify(100),
        shapely.Polygon(north.coords).simplify(100),
    )
    # The bump alone covers 0.5 * width * 100.5 m^2 (>= 500,000 m^2).
    assert shapely.area(shapely.symmetric_difference(result, expected)) < 10
    assert shapely.area(result) == pytest.approx(shapely.area(expected), abs=10)


def test_global_land_mask_in_utm() -> None:
    """region_geo's world coastline, projected into UTM 19S around Santiago."""
    near = around(-33.2, -70.4, UTM_19S, 150_000.0)
    mask = region.land_mask("global", UTM_19S, near=near)

    assert shapely.contains(mask, projected_point(-33.45, -70.67, UTM_19S))  # Santiago
    assert shapely.contains(mask, projected_point(-32.89, -68.85, UTM_19S))  # Mendoza
    assert not shapely.contains(mask, projected_point(-33.5, -72.5, UTM_19S))  # Pacific
    # Clipped to the area around `near`, not the world projected into UTM.
    assert shapely.envelope(near).buffer(100_000.0).contains(mask)


def test_global_land_mask_across_the_antimeridian() -> None:
    """Around Fiji, the clip box splits at 180 degrees and keeps both sides."""
    near = around(-16.6, 179.9, UTM_60S, 100_000.0)
    west, east = region._lon_lat_boxes(near, UTM_60S)
    assert west[2] == 180.0
    assert east[0] == -180.0

    mask = region.land_mask("global", UTM_60S, near=near)
    assert shapely.contains(mask, projected_point(-16.55, 179.0, UTM_60S))  # Vanua Levu
    assert shapely.contains(mask, projected_point(-16.83, -179.97, UTM_60S))  # Taveuni
    assert not shapely.contains(
        mask, projected_point(-17.5, 179.5, UTM_60S)
    )  # Koro Sea


def test_a_region_without_a_box_needs_near() -> None:
    with pytest.raises(ValueError, match="no land mask box"):
        region.land_mask("global", UTM_19S)


def test_land_mask_of_a_registered_region(
    register_region: Callable[[str, shapely.Geometry], str],
) -> None:
    """A region registered at run time is masked by its own coastline."""
    key = register_region("andes", shapely.box(-71.0, -34.0, -70.0, -33.0))
    mask = region.land_mask(key, UTM_19S, near=around(-33.5, -70.5, UTM_19S, 2e5))
    assert shapely.contains(mask, projected_point(-33.5, -70.5, UTM_19S))
    assert not shapely.contains(mask, projected_point(-33.5, -71.5, UTM_19S))


def test_check_region(register_region: Callable[[str, shapely.Geometry], str]) -> None:
    assert region.check_region("nz") == "nz"
    assert region.check_region("global") == "global"
    with pytest.raises(ValueError, match="Unknown region 'andes'"):
        region.check_region("andes")
    register_region("andes", shapely.box(-71.0, -34.0, -70.0, -33.0))
    assert region.check_region("andes") == "andes"


def test_metadata_region_defaults_to_nz_and_round_trips(tmp_path: Path) -> None:
    metadata = RealisationMetadata(
        name="event", version="1", defaults_version=DefaultsVersion.v26_7_1Hz
    )
    assert metadata.region == region.DEFAULT_REGION == "nz"

    realisation = tmp_path / "realisation.json"
    chile = RealisationMetadata(
        name="event",
        version="1",
        defaults_version=DefaultsVersion.v26_7_1Hz,
        region="global",
    )
    chile.write_to_realisation(realisation)
    assert RealisationMetadata.read_from_realisation(realisation) == chile


@pytest.mark.parametrize("key", ["NZ", "", 3])
def test_metadata_region_must_be_a_lowercase_key(key: object) -> None:
    with pytest.raises(schema.SchemaError):
        RealisationMetadata.from_dict(
            {
                "name": "event",
                "version": "1",
                "defaults_version": "26.7.1Hz",
                "region": key,
            }
        )
