"""Bounding boxes for simulation domains.

A bounding box is a rotated rectangle in a projected CRS, the CRS of the
realisation (EPSG:2193, NZTM2000, for New Zealand). `BoundingBox` is the type
of `DomainParameters.domain` in realisations. Its `bounds` are
(easting, northing) in its `crs`, the order of `source_modelling.crs`.

This module is vendored from `velocity_modelling.bounding_box` in
velocity-modelling 2026.8.1 (https://github.com/ucgmsim/velocity_modelling,
MIT licence). Only the parts workflow uses are kept, so that loading a
realisation doesn't import velocity-modelling and its dependency tree. It has
since gained a CRS: the upstream class is NZTM only, with bounds in
(northing, easting) order. For an EPSG:2193 box the corners, extents and
bearings are the same as upstream's, and `bounds` is upstream's with the two
columns exchanged. The bounding box dimensions are in metres except where
otherwise mentioned.

Classes
-------
- BoundingBox: Represents a 2D bounding box with properties and methods for calculations.

Functions
---------
- minimum_area_bounding_box_for_polygons_masked: Returns a bounding box around masked polygons.

References
----------
- BoundingBox wiki page: https://github.com/ucgmsim/qcore/wiki/BoundingBox
"""

from typing import Self

import numpy as np
import numpy.typing as npt
import pyproj
import shapely
from shapely import Polygon

from qcore import geo
from source_modelling import crs as source_crs
from source_modelling.crs import DEFAULT_CRS


class BoundingBox:
    """Represents a 2D bounding box with properties and methods for calculations.

    Parameters
    ----------
    bounds : npt.NDArray[np.float64]
        The corners of the box, shape (4, 2), (easting, northing) in `crs`.
    crs : pyproj.CRS, default EPSG:2193
        The projected CRS of `bounds`.

    Attributes
    ----------
    bounds : np.ndarray
       The corners of the bounding box, (easting, northing) in `crs`. The
       order of the corners is counter clock-wise from the bottom-left point
       (minimum x, minimum y).
    crs : pyproj.CRS
        The projected CRS of `bounds`.
    """

    bounds: npt.NDArray[np.float64]
    crs: pyproj.CRS

    def __init__(
        self, bounds: npt.NDArray[np.float64], crs: pyproj.CRS = DEFAULT_CRS
    ) -> None:
        """Create a bounding box from its corners in a projected CRS.

        Parameters
        ----------
        bounds : npt.NDArray[np.float64]
            The corners of the box, (easting, northing) in `crs`.
        crs : pyproj.CRS, default EPSG:2193
            The projected CRS of `bounds`.
        """
        self.crs = source_crs.validate_crs(crs)
        bounds = np.asarray(bounds, dtype=np.float64)
        bottom_left_index = int((bounds - np.mean(bounds, axis=0)).sum(axis=1).argmin())
        bounds = np.copy(bounds)
        bounds[[0, bottom_left_index]] = bounds[[bottom_left_index, 0]]
        offsets = bounds[1:] - bounds[0]
        # The angle of each corner from the bottom-left one, counter-clockwise
        # from east. Sorting by it orders the corners counter-clockwise.
        angles = np.arctan2(offsets[:, 1], offsets[:, 0])

        indices = np.argsort(angles, kind="stable") + 1
        self.bounds = np.vstack([bounds[0], bounds[indices]])

    @property
    def corners(self) -> np.ndarray:
        """np.ndarray: the corners of the bounding box in (lat, lon) format."""
        return source_crs.projected_to_wgs_depth(self.bounds, self.crs)

    def pad(
        self,
        pad_x: tuple[float, float] = (0.0, 0.0),
        pad_y: tuple[float, float] = (0.0, 0.0),
    ) -> Self:
        """Pad the bounding box by extending it in the x and y directions.

        Parameters
        ----------
        pad_x : tuple[float, float], default (0, 0)
            Padding distances in kilometers for x direction (left, right).
        pad_y : tuple[float, float], default (0, 0)
            Padding distances in kilometers for y direction (bottom, top).

        Returns
        -------
        Self
            A new instance of the bounding box with applied padding
        """
        bounds = self.bounds
        x_direction = bounds[1] - bounds[0]
        x_direction /= np.linalg.norm(x_direction)
        y_direction = bounds[-1] - bounds[0]
        y_direction /= np.linalg.norm(y_direction)
        delta = 1000 * np.array(
            [
                -pad_x[0] * x_direction - pad_y[0] * y_direction,
                pad_x[1] * x_direction - pad_y[0] * y_direction,
                pad_x[1] * x_direction + pad_y[1] * y_direction,
                -pad_x[0] * x_direction + pad_y[1] * y_direction,
            ]
        )

        return self.__class__(bounds + delta, crs=self.crs)

    @classmethod
    def from_centroid_bearing_extents(
        cls,
        centroid: npt.ArrayLike,
        bearing: float,
        extent_x: float,
        extent_y: float,
        crs: pyproj.CRS = DEFAULT_CRS,
    ) -> Self:
        """Create a bounding box from a centroid, bearing, and size.

        The x and y-directions are determined relative to the bearing, a grid
        bearing in `crs`,

                 N      y-direction = bearing
                 │    /
                 │   /
                 │  /
                 │ /
                 │/
                 ■
                  ╲
                   ╲
                    ╲
                     ╲ x-direction = bearing + 90

        Parameters
        ----------
        centroid : np.ndarray
            The centre of the bounding box (lat, lon).
        bearing : float
            A bearing from grid north in `crs` for the bounding box, in
            degrees.
        extent_x : float
            The length along the x-direction of the bounding box, in
            kilometres.
        extent_y : float
            The length along the y-direction of the bounding box, in
            kilometres.
        crs : pyproj.CRS, default EPSG:2193
            The projected CRS to build the box in.

        Returns
        -------
        Self
            The bounding box with the given centre, bearing, and
            length along the x and y-directions.
        """
        centroid = np.asarray(centroid)
        # Each corner's offset (x, y) from the centre along the box's own axes,
        # in velocity_modelling's order, so a corner tied for bottom-left (a side
        # along a diagonal) is chosen as it chooses it.
        local_offset = (
            np.array(
                [[-1 / 2, -1 / 2], [-1 / 2, 1 / 2], [1 / 2, 1 / 2], [1 / 2, -1 / 2]]
            )
            * np.array([extent_x, extent_y])
            * 1000
        )
        # The x-direction is (cos, -sin) and the y-direction (sin, cos) of the
        # bearing, in (easting, northing).
        bearing_radians = np.radians(bearing)
        cos_bearing, sin_bearing = np.cos(bearing_radians), np.sin(bearing_radians)
        corner_offset = local_offset @ np.array(
            [[cos_bearing, -sin_bearing], [sin_bearing, cos_bearing]]
        )
        return cls(
            source_crs.wgs_depth_to_projected(centroid, crs) + corner_offset, crs=crs
        )

    @classmethod
    def bounding_box_for_geometry(
        cls,
        geometry: shapely.Geometry,
        axis_aligned: bool = False,
        crs: pyproj.CRS = DEFAULT_CRS,
    ) -> Self:
        """Return a bounding box that minimally encloses a geometry.

        Parameters
        ----------
        geometry : shapely.Geometry
            The geometry to enclose, (easting, northing) in `crs`.
        axis_aligned : bool
            If True, ensure that the bounding box is axis-aligned.
        crs : pyproj.CRS, default EPSG:2193
            The projected CRS of `geometry`.

        Returns
        -------
        Self
            The bounding box for this geometry.

        Raises
        ------
        ValueError
            If the geometry does not have a well-defined bounding box.
            This occurs if the geometry is degenerate (either a line
            or a point).
        """
        if axis_aligned:
            bounding_box_polygon = shapely.envelope(geometry).normalize()
        else:
            bounding_box_polygon = shapely.oriented_envelope(geometry).normalize()
        if not (
            isinstance(bounding_box_polygon, shapely.Polygon)
            and len(bounding_box_polygon.exterior.coords) - 1 == 4
            and bounding_box_polygon.area > 0
        ):
            raise ValueError("Ill-defined geometry for bounding box.")
        return cls(np.array(bounding_box_polygon.exterior.coords)[:-1], crs=crs)

    @classmethod
    def from_wgs84_coordinates(
        cls, corner_coordinates: npt.ArrayLike, crs: pyproj.CRS = DEFAULT_CRS
    ) -> Self:
        """Construct a bounding box from a list of corners.

        Parameters
        ----------
        corner_coordinates : np.ndarray
            The corners in (lat, lon) format.
        crs : pyproj.CRS, default EPSG:2193
            The projected CRS to hold the box in.

        Returns
        -------
        Self
            The bounding box represented by these corners.
        """
        return cls(
            source_crs.wgs_depth_to_projected(np.asarray(corner_coordinates), crs),
            crs=crs,
        )

    @property
    def origin(self) -> npt.NDArray[np.float64]:
        """np.ndarray: The origin (centre) of the bounding box, (lat, lon)."""
        return source_crs.projected_to_wgs_depth(np.mean(self.bounds, axis=0), self.crs)

    @property
    def extent_x(self) -> np.float64:
        """float: The extent along the x-axis of the bounding box (in km)."""
        return np.linalg.norm(self.bounds[1] - self.bounds[0]) / 1000

    @property
    def extent_y(self) -> np.float64:
        """float: The extent along the y-axis of the bounding box (in km)."""
        return np.linalg.norm(self.bounds[2] - self.bounds[1]) / 1000

    @property
    def bearing(self) -> np.float64:
        """float: The bearing of the box's y-direction from grid north in `crs`."""
        north_direction = np.array([0, 1, 0])
        # Clockwise seen from above: (easting, northing, up) is right-handed,
        # so the right-hand rule turns clockwise about down.
        down_direction = np.array([0, 0, -1])
        vertical_direction = np.append(self.bounds[-1] - self.bounds[0], 0)
        return geo.oriented_bearing_wrt_normal(
            north_direction, vertical_direction, down_direction
        )

    @property
    def great_circle_bearing(self) -> float:
        """float: The spherical great-circle bearing of the bounding box.

        The initial great-circle bearing (on a sphere, `qcore.geo.ll_bearing`)
        from the origin to the point half the y-extent away along `bearing`.
        This is the rotation EMOD3D's spherical projection
        (`qcore.coordinates.SphericalProjection`) takes, so EMOD3D's grid
        agrees with the box. A projected grid (SW4, NZCVM) takes
        `true_bearing` instead.
        """
        origin_projected = np.mean(self.bounds, axis=0)
        bearing = np.radians(self.bearing)
        heading = source_crs.projected_to_wgs_depth(
            origin_projected
            + self.extent_y / 2 * 1000 * np.array([np.sin(bearing), np.cos(bearing)]),
            self.crs,
        )
        origin = self.origin
        return geo.ll_bearing(origin[1], origin[0], heading[1], heading[0])

    @property
    def true_bearing(self) -> float:
        """float: The WGS84 azimuth of the box's y-direction at its origin.

        `bearing` plus the grid convergence of `crs` at the origin
        (`source_modelling.crs.grid_to_true_bearing`). NZCVM turns an azimuth
        back into a grid bearing with the same convergence, so a grid placed
        at `origin` with this azimuth has exactly the box's orientation in
        `crs`.
        """
        return source_crs.grid_to_true_bearing(
            self.origin, float(self.bearing), self.crs
        )

    @property
    def area(self) -> np.float64:
        """float: The area of the bounding box."""
        return self.extent_x * self.extent_y

    @property
    def polygon(self) -> Polygon:
        """Polygon: The shapely geometry for the bounding box, (easting, northing) in `crs`."""
        return Polygon(np.append(self.bounds, np.atleast_2d(self.bounds[0]), axis=0))

    def __repr__(self) -> str:
        """A representation of the bounding box."""
        cls = self.__class__.__name__
        return f"{cls}(centre={self.origin}, bearing={self.bearing}, extent_x={self.extent_x}, extent_y={self.extent_y}, corners={self.corners}, crs={self.crs.to_string()})"


def minimum_area_bounding_box_for_polygons_masked(
    must_include: list[Polygon],
    may_include: list[Polygon],
    mask: Polygon,
    crs: pyproj.CRS = DEFAULT_CRS,
) -> BoundingBox:
    """Find a minimum area bounding box for the points must_include ∪ (may_include ∩ mask).

    Parameters
    ----------
    must_include : list[Polygon]
        List of polygons the bounding box must include.
    may_include : list[Polygon]
        List of polygons the bounding box will include portions of, when inside of mask.
    mask : Polygon
        The masking polygon.
    crs : pyproj.CRS, default EPSG:2193
        The projected CRS of the polygons and the mask, (easting, northing).

    Returns
    -------
    BoundingBox
        The smallest box containing all the points of `must_include`, and all the
        points of `may_include` that lie within the bounds of `mask`.

    """
    may_include_polygon = shapely.normalize(shapely.union_all(may_include))
    must_include_polygon = shapely.normalize(shapely.union_all(must_include))
    bounding_polygon = shapely.normalize(
        shapely.union(
            must_include_polygon, shapely.intersection(may_include_polygon, mask)
        )
    )
    return BoundingBox.bounding_box_for_geometry(bounding_polygon, crs=crs)
