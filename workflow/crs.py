"""The projected CRS of a realisation.

Every realisation holds one projected CRS (`RealisationMetadata.crs`). Its
sources and its domain are projected into it, every stage that measures or
grids in metres does so in it, and it is handed to the rupture generator,
NZCVM and SW4. New Zealand realisations use EPSG:2193 (NZTM2000).

This module reads and writes that CRS, and checks that it suits the place it
is used. The coordinate conventions are those of `source_modelling.crs`:
projected coordinates are (easting, northing[, depth]) and WGS84 coordinates
are (lat, lon[, depth]). Every transformer is made with ``always_xy=True``.

A projected CRS gives wrong lengths far from the region it was made for, and
no error: NZTM stretches a length by about 50 % at Los Angeles or Santiago.
`check_coverage` refuses such a CRS where a realisation's CRS is chosen.
"""

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt
import pyproj

from source_modelling import crs as source_crs
from source_modelling import sources
from source_modelling.sources import IsSource

DEFAULT_CRS = source_crs.DEFAULT_CRS
"""pyproj.CRS: The CRS of New Zealand realisations, EPSG:2193 (NZTM2000)."""

# `check_coverage` and its tolerances repeat `rupture_generator.geometry.crs`
# rather than import it. Every stage imports this module through
# `workflow.realisations`, and importing `rupture_generator` (its sampling
# kernels) takes `import workflow.realisations` from 1.1 s to 1.5 s.
# `tests/test_crs.py` holds the two tolerances equal.
AREA_MARGIN_DEG = 3.0
"""How far past its area of use, in degrees, a CRS may still place a point.

The same margin as `rupture_generator.geometry.crs.AREA_MARGIN_DEG`, so a
realisation that passes here also passes the rupture generator's own check.
Offshore faults lie past the land a CRS's area of use follows: the NZ
Community Fault Model's Puysegur subduction interface reaches 2.8 degrees west
and 2.4 degrees south of NZTM's area of use."""

MAXIMUM_SCALE_ERROR = 0.01
"""How far the CRS may stretch a length at any point, as a fraction.

The same tolerance as `rupture_generator.geometry.crs.MAXIMUM_SCALE_ERROR`."""


def parse_crs(crs: pyproj.CRS | str | int) -> pyproj.CRS:
    """Read a realisation CRS, refusing one that is not projected in metres.

    Parameters
    ----------
    crs : pyproj.CRS | str | int
        Anything `pyproj.CRS.from_user_input` reads, such as ``"EPSG:2193"``,
        ``2193``, a WKT string or a PROJ string.

    Returns
    -------
    pyproj.CRS
        The CRS.

    Raises
    ------
    ValueError
        If `crs` is not a CRS, is not projected, or measures its axes in
        anything but metres.
    """
    try:
        parsed = source_crs.validate_crs(crs)
    except pyproj.exceptions.CRSError as error:
        raise ValueError(f"{crs!r} is not a CRS: {error}") from error
    units = sorted({axis.unit_name for axis in parsed.axis_info})
    if units != ["metre"]:
        raise ValueError(
            f"{describe(parsed)} measures its axes in {', '.join(units)}; a"
            " realisation's CRS must be in metres."
        )
    return parsed


def crs_to_string(crs: pyproj.CRS) -> str:
    """Write a CRS as a realisation stores it.

    An authority code (such as ``EPSG:2193``) when the CRS is exactly one,
    and WKT otherwise (for example a transverse Mercator centred on an
    event). `parse_crs` reads both back to an equal CRS.

    Parameters
    ----------
    crs : pyproj.CRS
        The CRS.

    Returns
    -------
    str
        The authority code, or the WKT.
    """
    authority = crs.to_authority(min_confidence=100)
    if authority is not None:
        return ":".join(authority)
    return crs.to_wkt()


def describe(crs: pyproj.CRS) -> str:
    """Name a CRS for an error message.

    Parameters
    ----------
    crs : pyproj.CRS
        The CRS.

    Returns
    -------
    str
        Its authority code (or PROJ string) and its name.
    """
    authority = crs.to_authority()
    code = ":".join(authority) if authority else crs.to_string()
    return f"{code} ({crs.name})"


def utm_crs(lat_lon: npt.ArrayLike) -> pyproj.CRS:
    """The WGS84 UTM zone of the centre of some points.

    Parameters
    ----------
    lat_lon : npt.ArrayLike
        Points, shape (n, 2) or (n, 3), in (lat, lon[, depth]) order.

    Returns
    -------
    pyproj.CRS
        The UTM CRS (EPSG:326xx north of the equator, EPSG:327xx south of it).
    """
    points = np.atleast_2d(np.asarray(lat_lon, dtype=np.float64))
    # The circular mean, so points across the antimeridian centre near 180, not 0.
    lon_radians = np.radians(points[:, 1])
    lon = float(
        np.degrees(np.arctan2(np.sin(lon_radians).mean(), np.cos(lon_radians).mean()))
    )
    lat = float(points[:, 0].mean())
    zone = int((lon + 180.0) // 6.0) % 60 + 1
    return pyproj.CRS.from_epsg((32600 if lat >= 0.0 else 32700) + zone)


def _within_area(
    lat_lon: np.ndarray, bounds: tuple[float, float, float, float]
) -> np.ndarray:
    """Whether each point lies within an area of use, widened by the margin."""
    west, south, east, north = bounds
    lat, lon = lat_lon[:, 0], lat_lon[:, 1]
    inside_lat = (lat >= south - AREA_MARGIN_DEG) & (lat <= north + AREA_MARGIN_DEG)
    # An area that crosses the antimeridian has its west edge east of its east edge.
    from_west = (lon - (west - AREA_MARGIN_DEG)) % 360.0
    width = (east - west) % 360.0 or 360.0
    return inside_lat & (from_west <= width + 2.0 * AREA_MARGIN_DEG)


def check_coverage(crs: pyproj.CRS, lat_lon: npt.ArrayLike, what: str) -> None:
    """Refuse a CRS made for somewhere other than some points.

    The points must lie within `AREA_MARGIN_DEG` of the CRS's area of use,
    where the CRS states one, and the CRS must stretch no length at a point
    by more than `MAXIMUM_SCALE_ERROR`. The second catches a CRS with no area
    of use (such as a custom transverse Mercator), and one that covers the
    world at a latitude it distorts.

    Parameters
    ----------
    crs : pyproj.CRS
        The projected CRS.
    lat_lon : npt.ArrayLike
        The points, shape (n, 2) or (n, 3), in (lat, lon[, depth]) order.
    what : str
        What the points are, for the error message (for example "the
        sources").

    Raises
    ------
    ValueError
        If a point lies outside the CRS's area of use, or the CRS stretches
        lengths at a point by more than the tolerance. The message names a
        UTM zone that suits the points.
    """
    points = np.atleast_2d(np.asarray(lat_lon, dtype=np.float64))
    if points.size == 0:
        return

    def refusal(problem: str) -> ValueError:
        # Built only on failure: the advice projects the points into a UTM zone.
        return ValueError(
            f"{problem}; choose a CRS made for their region, such as"
            f" {describe(utm_crs(points))}."
        )

    def span() -> str:
        return (
            f"latitude {points[:, 0].min():g} to {points[:, 0].max():g} and"
            f" longitude {points[:, 1].min():g} to {points[:, 1].max():g}"
        )

    area = crs.area_of_use
    if area is not None and not np.all(_within_area(points, area.bounds)):
        raise refusal(
            f"{describe(crs)} is made for longitude {area.west:g} to {area.east:g}"
            f" and latitude {area.south:g} to {area.north:g}, and {what} lie"
            f" outside it, at {span()}"
        )

    factors = pyproj.Proj(crs).get_factors(points[:, 1], points[:, 0])
    stretch = np.maximum(
        np.abs(np.asarray(factors.meridional_scale) - 1.0),
        np.abs(np.asarray(factors.parallel_scale) - 1.0),
    )
    # A point the CRS cannot project at all has non-finite factors.
    if not np.all(stretch <= MAXIMUM_SCALE_ERROR):
        worst = float(np.nanmax(np.where(np.isfinite(stretch), stretch, np.inf)))
        raise refusal(
            f"{describe(crs)} stretches lengths by up to {worst:.1%} at {what}"
            f" ({span()}), past the {MAXIMUM_SCALE_ERROR:.0%} tolerance"
        )


def source_points(source_geometries: Iterable[IsSource]) -> np.ndarray:
    """The (lat, lon) of every corner of some sources.

    Parameters
    ----------
    source_geometries : Iterable[IsSource]
        The sources.

    Returns
    -------
    np.ndarray
        The corners (the coordinates of a point source), shape (n, 2).
    """
    return np.concatenate(
        [
            np.atleast_2d(
                source.coordinates
                if isinstance(source, sources.Point)
                else source.corners.reshape(-1, 3)
            )[:, :2]
            for source in source_geometries
        ]
    )


def check_sources(crs: pyproj.CRS, source_geometries: Iterable[IsSource]) -> None:
    """Check that a realisation's sources are in, and suit, its CRS.

    Parameters
    ----------
    crs : pyproj.CRS
        The realisation's CRS.
    source_geometries : Iterable[IsSource]
        The realisation's sources.

    Raises
    ------
    ValueError
        If a source is in another CRS, or the CRS does not suit the sources
        (see `check_coverage`).
    """
    source_geometries = list(source_geometries)
    for source in source_geometries:
        if source.crs != crs:
            raise ValueError(
                f"A source is in {describe(source.crs)}, but the realisation's CRS"
                f" is {describe(crs)}."
            )
    check_coverage(crs, source_points(source_geometries), "the sources")


def distance_m(
    wgs_depth_a: npt.ArrayLike, wgs_depth_b: npt.ArrayLike, crs: pyproj.CRS
) -> np.ndarray:
    """The straight-line distance between points, measured in a CRS.

    Parameters
    ----------
    wgs_depth_a, wgs_depth_b : npt.ArrayLike
        The points, (lat, lon[, depth]) with depth in metres, broadcast
        against each other along their leading axes.
    crs : pyproj.CRS
        The projected CRS to measure in.

    Returns
    -------
    np.ndarray
        The distances, in metres.
    """
    return np.linalg.norm(
        source_crs.wgs_depth_to_projected(wgs_depth_a, crs)
        - source_crs.wgs_depth_to_projected(wgs_depth_b, crs),
        axis=-1,
    )
