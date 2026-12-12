"""The projected CRS of a realisation.

Every realisation is in one projected CRS, EPSG:2193 (NZTM2000) for New
Zealand. Its sources and its domain are projected into it, and every stage
that measures or grids in metres does so in it. The coordinate conventions are
those of `source_modelling.crs`: projected coordinates are (easting,
northing[, depth]) and WGS84 coordinates are (lat, lon[, depth]).
"""

import numpy as np
import numpy.typing as npt
import pyproj

from source_modelling import crs as source_crs

DEFAULT_CRS = source_crs.DEFAULT_CRS
"""pyproj.CRS: The CRS of New Zealand realisations, EPSG:2193 (NZTM2000)."""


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
