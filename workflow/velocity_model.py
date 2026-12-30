"""The realisation's NZCVM velocity model, as layers and as a point query.

`create-nzvm-input` hands the realisation's layers to `nzcvm generate`, which samples
them onto a simulator's grid. Other steps need the same model somewhere else, such as
on a fault, and :func:`point_query` builds the same layer pipeline and reads it at any
set of points instead.
"""

from collections.abc import Callable

import numpy as np
import pyproj
from nzcvm.config.grids.model import Projection
from nzcvm.config.layers import LayerConfig
from nzcvm.coordinates import Coordinate
from nzcvm.grids.points import points_at_depth, points_grid
from nzcvm.layers.core import Layer
from nzcvm.layers.pipeline import build_pipeline
from nzcvm.models.surface import Surface
from shapely.geometry.base import BaseGeometry

from workflow.realisations import NZCVMSettings

type PointQuery = Callable[[np.ndarray, np.ndarray, np.ndarray], dict[str, np.ndarray]]
"""Given x (easting) and y (northing) in the realisation's CRS and elevation z, all in
metres with z positive down, each component (`vs`, `rho`, ...) in NZCVM's units, shaped
like x."""

type ColumnQuery = Callable[[np.ndarray, np.ndarray, np.ndarray], dict[str, np.ndarray]]
"""Given the x (easting) and y (northing) of columns in the realisation's CRS, and the
depths below the topography to read in all of them, from the top down, all in metres,
each component in NZCVM's units, shaped (column, depth)."""


def layers(
    settings: NZCVMSettings, exclude: tuple[type[LayerConfig], ...] = ()
) -> list[LayerConfig]:
    """The realisation's layers, less any of the excluded types.

    Parameters
    ----------
    settings : NZCVMSettings
        The realisation's NZCVM settings.
    exclude : tuple of type
        Layer config types to leave out.

    Returns
    -------
    list of LayerConfig
        The layers, top of the pipeline first.

    Raises
    ------
    ValueError
        If no layers are left.
    """
    kept = [layer for layer in settings.layers if not isinstance(layer, exclude)]
    if not kept:
        raise ValueError("NZCVM requires at least one defined layer.")
    return kept


def _open(
    settings: NZCVMSettings,
    crs: pyproj.CRS,
    geometry: BaseGeometry,
    exclude: tuple[type[LayerConfig], ...],
) -> tuple[Layer, Surface, Projection]:
    """Load the pipeline over some ground, with the ground's surface and its CRS."""
    pipeline = build_pipeline(geometry, layers(settings, exclude))
    # In memory, or every query would read the DEM's tiles from disk again.
    surface = Surface.load(settings.surface).hold(geometry.bounds)
    return pipeline, surface, Projection(crs=crs)


def point_query(
    settings: NZCVMSettings,
    crs: pyproj.CRS,
    geometry: BaseGeometry,
    exclude: tuple[type[LayerConfig], ...] = (),
    below_ground: bool = False,
) -> PointQuery:
    """Build the realisation's layer pipeline once, to read at arbitrary points.

    Each point is a column of one sample (`nzcvm.grids.points.points_grid`), so a
    layer that reads a node's vertical neighbours (Backus averaging) sees none:
    exclude it. A point above the ground reads the ground beneath it.

    Parameters
    ----------
    settings : NZCVMSettings
        The realisation's NZCVM settings.
    crs : pyproj.CRS
        The realisation's CRS, which the query's x and y and `geometry` are in.
        NZCVM reads its surface in the same CRS.
    geometry : BaseGeometry
        Outline every queried point lies in, (easting, northing) in `crs`, which
        picks the models to load.
    exclude : tuple of type
        Layer config types to leave out of the pipeline.
    below_ground : bool
        Read the query's z as depth below the topography rather than as elevation.
        SW4 places a rupture's points by their depth below the topography, so a
        rupture's rock is read this way.

    Returns
    -------
    PointQuery
        The query.
    """
    pipeline, surface, projection = _open(settings, crs, geometry, exclude)

    def query(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict[str, np.ndarray]:
        shape = np.broadcast_shapes(np.shape(x), np.shape(y), np.shape(z))
        if below_ground:
            # Elevations are positive down, so the ground's elevation plus a depth
            # below it is the point's elevation.
            x, y = np.broadcast_to(x, shape), np.broadcast_to(y, shape)
            ground = surface.transform(
                x.ravel().astype(np.float64),
                y.ravel().astype(np.float64),
                extrapolate=True,
            )
            z = np.asarray(z) + ground.reshape(shape)
        qualities = pipeline(points_grid(x, y, z, surface, projection))
        return {
            str(name): qualities[name].values.reshape(shape)
            for name in qualities.data_vars
        }

    return query


def column_query(
    settings: NZCVMSettings,
    crs: pyproj.CRS,
    geometry: BaseGeometry,
    exclude: tuple[type[LayerConfig], ...] = (),
) -> ColumnQuery:
    """Build the realisation's layer pipeline once, to read down columns.

    It gives what :func:`point_query` gives with `below_ground`, for a seventh of the CPU
    time with 155 depths in each column: NZCVM finds the ground and the distance to the
    coast once for a column, and not again for each of its points. Where NZCVM steps at one
    of the depths, the two can round to different sides of the step.

    Parameters
    ----------
    settings : NZCVMSettings
        The realisation's NZCVM settings.
    crs : pyproj.CRS
        The realisation's CRS, which the query's x and y and `geometry` are in.
    geometry : BaseGeometry
        Outline every queried column lies in, (easting, northing) in `crs`, which
        picks the models to load.
    exclude : tuple of type
        Layer config types to leave out of the pipeline.

    Returns
    -------
    ColumnQuery
        The query. Threads can call it at the same time.
    """
    pipeline, surface, projection = _open(settings, crs, geometry, exclude)

    def query(x: np.ndarray, y: np.ndarray, depth: np.ndarray) -> dict[str, np.ndarray]:
        top = points_at_depth(x, y, 0.0, surface, projection)
        levels = np.arange(len(depth))
        grid = top.isel({Coordinate.K: np.zeros_like(levels)})
        grid = grid.assign_coords({Coordinate.K: levels})
        below = grid["depth"] + depth.astype(np.float32)  # The top is at depth zero.
        qualities = pipeline(grid.assign(depth=below, z=grid["z"] + below))
        return {
            str(name): qualities[name].squeeze(Coordinate.J).values
            for name in qualities.data_vars
        }

    return query
