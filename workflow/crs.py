"""The projected CRS of a realisation.

The realisation sections with projected geometry, the sources and the
domain, each store the projected CRS they are projected into (`SourceConfig.crs`,
`DomainParameters.crs`), EPSG:2193 (NZTM2000) by default. Every stage that
measures or grids in metres does so in that CRS, and the stages that combine
the sources and the domain check that they agree (`check_same`).

This module reads and writes a CRS, and converts coordinates into and out of
it.

Conventions: projected coordinates are (easting, northing[, depth]) and WGS84
coordinates are (lat, lon[, depth]). Depth is in metres and passes through
every conversion unchanged. Every transformer is made with ``always_xy=True``.

This is the one CRS module the workflow uses. It duplicates part of
`source_modelling.crs` (`DEFAULT_CRS`, `transformers`, `validate_crs`, and the
conversions between latitude and longitude and the grid) on purpose, for now,
so that the workflow does not import `source_modelling.crs` all over the
place. Where these helpers should live in future is undecided.
`tests/test_crs.py` compares each copy with its `source_modelling.crs`
counterpart, so the two cannot drift apart silently. Checks that
source_modelling defines for its own sources, such as
`source_modelling.crs.check_same_crs`, stay in source_modelling.
"""

import functools

import numpy as np
import numpy.typing as npt
import pyproj

DEFAULT_CRS = pyproj.CRS.from_epsg(2193)
"""pyproj.CRS: The CRS of New Zealand realisations, EPSG:2193 (NZTM2000)."""

_WGS84 = pyproj.CRS.from_epsg(4326)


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
