"""The region of a realisation.

Every realisation names a region (`RealisationMetadata.region`), a key of
`region_geo` such as ``nz`` (New Zealand, the default) or ``global`` (a coarse
coastline for anywhere without a region of its own). The region supplies the
land mask the domain is fitted to and the back-arc polygon the broadband and
intensity measure stages test stations against.

`region_geo` knows its built-in regions and any registered in the process
with `region_geo.register_region`. Pass the realisation's region to every
`region_geo` call: without one, `region_geo` uses the ``REGION_GEO_REGION``
environment variable. A region with no back-arc polygon has no station in the
back-arc (`region_geo.in_backarc` is all False).

Projected coordinates are (easting, northing) in a projected CRS, as in
`workflow.crs`; `region_geo` itself works in longitude and latitude.
"""

from collections.abc import Iterable

import numpy as np
import pyproj
import shapely
from shapely import Geometry

import region_geo
from workflow import crs as realisation_crs

DEFAULT_REGION = "nz"
"""The region of a realisation that does not choose one: New Zealand."""

LAND_MASK_BBOXES: dict[str, tuple[float, float, float, float]] = {
    # The North, South and Stewart Islands and their nearshore islands.
    # Excludes the subantarctic islands (Snares, Auckland, Campbell,
    # Antipodes, Bounty), which region_geo does not treat as outlying.
    "nz": (166.0, -47.5, 179.0, -34.0),
}
"""The (min lon, min lat, max lon, max lat) each region's land mask is clipped
to, where the region's coastline holds land a domain should not reach for.

A region without a box is clipped to the area the domain may reach (see
`land_mask`)."""

LAND_MASK_SIMPLIFY_M = 100.0
"""The tolerance, in metres, each island of the land mask is simplified with."""

_NEAR_MARGIN_DEG = 0.5
"""How far, in degrees, the clip box of `land_mask` reaches past `near`."""


def check_region(region: str) -> str:
    """Check that `region_geo` knows a region.

    Parameters
    ----------
    region : str
        The region key, such as ``nz``.

    Returns
    -------
    str
        The key.

    Raises
    ------
    ValueError
        If `region_geo` has no region with this key, built in or registered.
    """
    if region not in region_geo.list_regions():
        raise ValueError(
            f"Unknown region {region!r}. The known regions are"
            f" {', '.join(region_geo.list_regions())}; register another with"
            " region_geo.register_region."
        )
    return region


def _lon_lat_boxes(
    geometry: Geometry, crs: pyproj.CRS
) -> list[tuple[float, float, float, float]]:
    """The (min lon, min lat, max lon, max lat) boxes around a projected geometry.

    Two boxes, one each side of the antimeridian, when the geometry crosses it.
    """
    # Densify the envelope so its edges, curved in longitude and latitude, are
    # inside the box.
    envelope = shapely.segmentize(shapely.envelope(geometry), 1000.0)
    x, y = shapely.get_coordinates(envelope).T
    transformer = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(x, y)
    lon, lat = np.asarray(lon), np.asarray(lat)
    south = max(float(lat.min()) - _NEAR_MARGIN_DEG, -90.0)
    north = min(float(lat.max()) + _NEAR_MARGIN_DEG, 90.0)
    if lon.max() - lon.min() <= 180.0:
        return [
            (
                max(float(lon.min()) - _NEAR_MARGIN_DEG, -180.0),
                south,
                min(float(lon.max()) + _NEAR_MARGIN_DEG, 180.0),
                north,
            )
        ]
    east_of_antimeridian = lon[lon < 0.0]
    west_of_antimeridian = lon[lon >= 0.0]
    return [
        (
            float(west_of_antimeridian.min()) - _NEAR_MARGIN_DEG,
            south,
            180.0,
            north,
        ),
        (
            -180.0,
            south,
            float(east_of_antimeridian.max()) + _NEAR_MARGIN_DEG,
            north,
        ),
    ]


def land_mask(region: str, crs: pyproj.CRS, near: Geometry | None = None) -> Geometry:
    """The land of a region, projected into a CRS.

    The land comes from the region's coastline in `region_geo`, without its
    outlying islands, clipped to the region's box in `LAND_MASK_BBOXES` or,
    for a region without one, to the longitude and latitude around `near`.
    Each island is simplified with a `LAND_MASK_SIMPLIFY_M` tolerance.

    Parameters
    ----------
    region : str
        The region key, such as ``nz``.
    crs : pyproj.CRS
        The projected CRS.
    near : Geometry, optional
        Where the mask is needed, (easting, northing) in `crs`. A region
        without a box in `LAND_MASK_BBOXES` needs it, because its coastline
        may cover land the CRS cannot project, such as the whole world for
        ``global``.

    Returns
    -------
    Geometry
        The land, (easting, northing) in `crs`. It is empty where the region
        has no land.

    Raises
    ------
    ValueError
        If the region has no box and `near` is not given.
    KeyError
        If `region_geo` does not know the region.
    """
    if region in LAND_MASK_BBOXES:
        boxes: Iterable[tuple[float, float, float, float]] = [LAND_MASK_BBOXES[region]]
    elif near is not None:
        boxes = _lon_lat_boxes(near, crs)
    else:
        raise ValueError(
            f"The region {region!r} has no land mask box; give the area the mask"
            " is needed in."
        )
    islands = np.concatenate(
        [
            region_geo.get_coastline(
                region=region,
                bbox=box,
                crs=realisation_crs.crs_to_string(crs),
            ).geometry.to_numpy()
            for box in boxes
        ]
    )
    # Simplifying before the union is several times faster than after it.
    return shapely.union_all(shapely.simplify(islands, LAND_MASK_SIMPLIFY_M))
