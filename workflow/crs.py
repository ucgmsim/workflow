"""The projected CRS of a realisation.

The realisation sections with projected geometry, the sources and the
domain, each store the projected CRS they are projected into (`SourceConfig.crs`,
`DomainParameters.crs`), EPSG:2193 (NZTM2000) by default. Every stage that
measures or grids in metres does so in that CRS, and the stages that combine
the sources and the domain check that they agree (`check_same`).

This module reads and writes a CRS, converts coordinates into and out of it,
and checks that it suits the place it is used.

Conventions: projected coordinates are (easting, northing[, depth]) and WGS84
coordinates are (lat, lon[, depth]). Depth is in metres and passes through
every conversion unchanged. Every transformer is made with ``always_xy=True``.
A grid bearing is measured clockwise from grid north (the northing axis), a
true bearing clockwise from true north. The grid convergence at a point is the
true bearing of grid north there, so true bearing = grid bearing +
convergence.

A projected CRS gives wrong lengths far from the region it was made for, and
no error: NZTM stretches a length by about 50 % at Los Angeles or Santiago.
`check_coverage` refuses such a CRS where a realisation's CRS is chosen.

This is the one CRS module the workflow uses. It duplicates part of
`source_modelling.crs` (`DEFAULT_CRS`, `transformers`, `validate_crs`, the
conversions between latitude and longitude and the grid, and between grid and
true bearings) on purpose, for now, so that the workflow does not import
`source_modelling.crs` all over the place. Where these helpers should live in
future is undecided.
`tests/test_crs.py` compares each copy with its `source_modelling.crs`
counterpart, so the two cannot drift apart silently. Checks that
source_modelling defines for its own sources, such as
`source_modelling.crs.check_same_crs`, stay in source_modelling.
"""

import functools
from collections.abc import Iterable

import numpy as np
import numpy.typing as npt
import pyproj

from source_modelling import sources
from source_modelling.sources import IsSource

DEFAULT_CRS = pyproj.CRS.from_epsg(2193)
"""pyproj.CRS: The CRS of New Zealand realisations, EPSG:2193 (NZTM2000)."""

_WGS84 = pyproj.CRS.from_epsg(4326)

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


@functools.cache
def _transformers_for_srs(
    srs: str,
) -> tuple[pyproj.Transformer, pyproj.Transformer]:
    """Build the (WGS84 to CRS, CRS to WGS84) transformers for a CRS string.

    Parameters
    ----------
    srs : str
        The string form of the projected CRS (`pyproj.CRS.srs`).

    Returns
    -------
    to_projected : pyproj.Transformer
        Transformer from WGS84 (lon, lat) to the CRS (easting, northing).
    to_wgs84 : pyproj.Transformer
        Transformer from the CRS (easting, northing) to WGS84 (lon, lat).
    """
    crs = pyproj.CRS.from_user_input(srs)
    return (
        pyproj.Transformer.from_crs(_WGS84, crs, always_xy=True),
        pyproj.Transformer.from_crs(crs, _WGS84, always_xy=True),
    )


def transformers(
    crs: pyproj.CRS,
) -> tuple[pyproj.Transformer, pyproj.Transformer]:
    """Return the (WGS84 to `crs`, `crs` to WGS84) transformers for a CRS.

    The transformers are cached per CRS, because building one is far slower
    than using one. Both use ``always_xy=True``, so they take and return
    (lon, lat) and (easting, northing).

    Parameters
    ----------
    crs : pyproj.CRS
        The projected CRS.

    Returns
    -------
    to_projected : pyproj.Transformer
        Transformer from WGS84 (lon, lat) to `crs` (easting, northing).
    to_wgs84 : pyproj.Transformer
        Transformer from `crs` (easting, northing) to WGS84 (lon, lat).
    """
    # Keyed on ``crs.srs`` (about 30 ns to read), not the CRS, whose hash
    # serialises it to WKT (about 13 us). Two equal CRSs written differently
    # get separate entries.
    return _transformers_for_srs(crs.srs)


def validate_crs(crs: pyproj.CRS | str | int) -> pyproj.CRS:
    """Convert a CRS-like value to a projected `pyproj.CRS`.

    Parameters
    ----------
    crs : pyproj.CRS | str | int
        Anything `pyproj.CRS.from_user_input` accepts.

    Returns
    -------
    pyproj.CRS
        The CRS.

    Raises
    ------
    ValueError
        If the CRS is not a projected CRS.
    """
    crs = pyproj.CRS.from_user_input(crs)
    if not crs.is_projected:
        raise ValueError(f"The CRS must be a projected CRS, got {crs.name!r}.")
    return crs


def wgs_depth_to_projected(
    wgs_depth_coordinates: npt.ArrayLike, crs: pyproj.CRS = DEFAULT_CRS
) -> np.ndarray:
    """Convert (lat, lon[, depth]) coordinates to projected coordinates.

    Parameters
    ----------
    wgs_depth_coordinates : npt.ArrayLike
        WGS84 coordinates with shape (2,), (3,), (n, 2) or (n, 3), in
        (lat, lon) or (lat, lon, depth) order. Depth passes through
        unchanged.
    crs : pyproj.CRS, default EPSG:2193
        The projected CRS.

    Returns
    -------
    np.ndarray
        Coordinates in (easting, northing) or (easting, northing, depth)
        order, with the same shape as the input.

    Raises
    ------
    ValueError
        If the coordinates cannot be projected (for example lon, lat order
        was given instead of lat, lon).
    """
    wgs_depth_coordinates = np.asarray(wgs_depth_coordinates, dtype=np.float64)
    to_projected, _ = transformers(crs)
    easting, northing = to_projected.transform(
        wgs_depth_coordinates[..., 1], wgs_depth_coordinates[..., 0]
    )
    projected = wgs_depth_coordinates.copy()
    projected[..., 0] = easting
    projected[..., 1] = northing
    if not np.all(np.isfinite(projected)):
        raise ValueError(
            "Latitude and longitude coordinates given are invalid"
            " (did you input lon, lat instead of lat, lon?)"
        )
    return projected


def projected_to_wgs_depth(
    projected_coordinates: npt.ArrayLike, crs: pyproj.CRS = DEFAULT_CRS
) -> np.ndarray:
    """Convert projected (easting, northing[, depth]) coordinates to WGS84.

    Parameters
    ----------
    projected_coordinates : npt.ArrayLike
        Projected coordinates with shape (2,), (3,), (n, 2) or (n, 3), in
        (easting, northing) or (easting, northing, depth) order. Depth
        passes through unchanged.
    crs : pyproj.CRS, default EPSG:2193
        The projected CRS.

    Returns
    -------
    np.ndarray
        Coordinates in (lat, lon) or (lat, lon, depth) order, with the same
        shape as the input.

    Raises
    ------
    ValueError
        If the coordinates cannot be converted.
    """
    projected_coordinates = np.asarray(projected_coordinates, dtype=np.float64)
    _, to_wgs84 = transformers(crs)
    lon, lat = to_wgs84.transform(
        projected_coordinates[..., 0], projected_coordinates[..., 1]
    )
    wgs = projected_coordinates.copy()
    wgs[..., 0] = lat
    wgs[..., 1] = lon
    if not np.all(np.isfinite(wgs)):
        raise ValueError(
            "Projected coordinates given are invalid"
            " (did you input northing, easting instead of easting, northing?)"
        )
    return wgs


@functools.cache
def _proj_for_srs(srs: str) -> pyproj.Proj:
    """Build the `pyproj.Proj` for a CRS string.

    Parameters
    ----------
    srs : str
        The string form of the projected CRS (`pyproj.CRS.srs`).

    Returns
    -------
    pyproj.Proj
        The projection for the CRS.
    """
    return pyproj.Proj(pyproj.CRS.from_user_input(srs))


def grid_convergence(lat_lon: npt.ArrayLike, crs: pyproj.CRS = DEFAULT_CRS) -> float:
    """Return the grid (meridian) convergence of a CRS at a point.

    Parameters
    ----------
    lat_lon : npt.ArrayLike
        The point, in (lat, lon[, depth]) order.
    crs : pyproj.CRS, default EPSG:2193
        The projected CRS.

    Returns
    -------
    float
        The true bearing of grid north at `lat_lon` (degrees): the angle to
        add to a grid bearing to obtain the true bearing.

    Raises
    ------
    ValueError
        If the CRS has no convergence at the point, because the point is
        outside the area the CRS can project.
    """
    lat_lon = np.asarray(lat_lon, dtype=np.float64)
    # Cached on ``crs.srs`` for the same reason as `transformers`.
    factors = _proj_for_srs(crs.srs).get_factors(float(lat_lon[1]), float(lat_lon[0]))
    convergence = float(factors.meridian_convergence)
    if not np.isfinite(convergence):
        raise ValueError(
            f"{crs.name!r} has no grid convergence at latitude {lat_lon[0]},"
            f" longitude {lat_lon[1]}: the point is outside the area the CRS"
            " can project. Use a CRS that covers the point."
        )
    return convergence


def grid_to_true_bearing(
    lat_lon: npt.ArrayLike, grid_bearing: float, crs: pyproj.CRS = DEFAULT_CRS
) -> float:
    """Convert a grid bearing at a point to a true (geodetic) bearing.

    Parameters
    ----------
    lat_lon : npt.ArrayLike
        The point, in (lat, lon[, depth]) order.
    grid_bearing : float
        Bearing clockwise from grid north (degrees).
    crs : pyproj.CRS, default EPSG:2193
        The projected CRS.

    Returns
    -------
    float
        Bearing clockwise from true north (degrees), in [0, 360).

    Raises
    ------
    ValueError
        If the CRS has no convergence at the point (see `grid_convergence`).
    """
    return float((grid_bearing + grid_convergence(lat_lon, crs)) % 360)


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
        parsed = validate_crs(crs)
    except pyproj.exceptions.CRSError as error:
        raise ValueError(f"{crs!r} is not a CRS: {error}") from error
    units = sorted({axis.unit_name for axis in parsed.axis_info})
    if units != ["metre"]:
        raise ValueError(
            f"{describe(parsed)} measures its axes in {', '.join(units)}; a"
            " realisation CRS must be in metres."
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


def check_same(**crss: pyproj.CRS) -> pyproj.CRS:
    """Check that the realisation sections a stage combines are in one CRS.

    Parameters
    ----------
    **crss : pyproj.CRS
        Each section's CRS, by section name (``sources=``, ``domain=``).

    Returns
    -------
    pyproj.CRS
        The CRS they share.

    Raises
    ------
    ValueError
        If two of them differ.
    """
    (first_name, first), *rest = crss.items()
    for name, other in rest:
        if other != first:
            raise ValueError(
                f"The {first_name} section is in {describe(first)}, but the {name}"
                f" section is in {describe(other)}. They must be in one CRS."
            )
    return first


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
    """Check that a realisation's sources are in, and suit, a CRS.

    Parameters
    ----------
    crs : pyproj.CRS
        The CRS the sources must be in.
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
                f"A source is in {describe(source.crs)}, but the chosen CRS is"
                f" {describe(crs)}."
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
        wgs_depth_to_projected(wgs_depth_a, crs)
        - wgs_depth_to_projected(wgs_depth_b, crs),
        axis=-1,
    )
