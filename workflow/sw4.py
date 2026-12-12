"""SW4 grid geometry and checks.

Covers the refined grid, the supergrid (absorbing sponge) and the map
projection of the grid. Inside the sponge SW4 solves a damped equation, so
sources and receivers there do not produce valid ground motion.

The projection of SW4's `grid` command comes from the realisation's CRS
(`grid_projection`), so SW4 places its grid in the same CRS as the domain and
the NZCVM velocity model.
"""

import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pyproj

from source_modelling import crs as source_crs
from workflow import crs as realisation_crs
from workflow.realisations import (
    DomainParameters,
    Refinements,
    SW4Parameters,
    find_command,
)

SW4_DEFAULT_SUPERGRID_GRIDPOINTS = 30
"""SW4's default supergrid thickness, in grid points (`sw4/src/EW.C`)."""

STENCIL_MARGIN_GRIDPOINTS = 5
"""Grid points of clearance required between a source and the sponge.

`src_reach(3) + sgd_reach(2)` at 4th order. Must match `margin_pts` in SW4's
source check.
"""

ADIABATIC_COEFFICIENT = (2772.0 / 1024.0) / (2.0 * math.pi)
"""`max|Psi0'| / (2 pi)` for SW4's supergrid stretching function."""

SUPERGRID_WIDTH_ATTRIBUTES = {
    "SGWIDTH": "supergrid_width",
    "SGWIDTHGP": "supergrid_width_gp",
}
"""Map from SW4's supergrid-width datasets to the attribute names `lf-to-xarray`
writes and `im-calc` copies to the IM root attrs."""

SUPERGRID_DEPTH_COORDINATES = {
    "SGDEPTH": "supergrid_depth",
    "SGDEPTHGP": "supergrid_depth_gp",
}
"""Map from SW4's per-station supergrid-depth datasets (metres and grid points)
to the station coordinates `lf-to-xarray` writes and `im-calc` reads."""


GRID_PROJECTION_KEYS = frozenset(
    {"proj", "zone", "ellps", "datum", "lon_p", "lat_p", "scale", "mlat", "mlon"}
)
"""The parameters of SW4's `grid` command that set its map projection.

`grid_projection` derives them from the realisation's CRS, so a realisation's
`grid` command must not set them (`sw4/src/parseInputFile.C`, `processGrid`)."""

GRID_PROJECTION_TOLERANCE_M = 0.01
"""How far, in metres, SW4's projection may place a domain corner from where
the realisation's CRS places it, relative to the grid origin."""

SW4_GEOGRAPHIC_CRS = "+proj=latlong +datum=NAD83"
"""The geographic CRS SW4 projects latitude and longitude from
(`sw4/src/GeographicProjection.C`)."""

_TRANSVERSE_MERCATOR = "Transverse Mercator"

_PREFERRED_ELLIPSOIDS = ("GRS80", "WGS84")
"""PROJ ellipsoid names to prefer when several have the same shape."""


def _proj_ellipsoid(crs: pyproj.CRS) -> str:
    """The PROJ name (`+ellps`) of a CRS's ellipsoid.

    Parameters
    ----------
    crs : pyproj.CRS
        The CRS.

    Returns
    -------
    str
        The PROJ ellipsoid name, such as ``GRS80``.

    Raises
    ------
    ValueError
        If PROJ has no named ellipsoid of that shape, which SW4's `ellps`
        option needs.
    """
    ellipsoid = crs.ellipsoid
    if ellipsoid is None:
        raise ValueError(f"{realisation_crs.describe(crs)} has no ellipsoid.")
    matches = [
        name
        for name, shape in pyproj.get_ellps_map().items()
        if math.isclose(shape["a"], ellipsoid.semi_major_metre, abs_tol=1e-6)
        and "rf" in shape
        and math.isclose(shape["rf"], ellipsoid.inverse_flattening, rel_tol=1e-12)
    ]
    if not matches:
        raise ValueError(
            f"SW4 cannot use {realisation_crs.describe(crs)}: PROJ has no named"
            f" ellipsoid like its {ellipsoid.name!r}, and SW4's grid command takes"
            " the ellipsoid only by name (ellps=)."
        )
    preferred = [name for name in _PREFERRED_ELLIPSOIDS if name in matches]
    return (preferred or sorted(matches))[0]


def grid_projection(crs: pyproj.CRS) -> dict[str, Any]:
    """Derive the projection parameters of SW4's `grid` command from a CRS.

    SW4 builds a PROJ definition from its `grid` command's `proj`, `ellps`,
    `lon_p` (`+lon_0`), `lat_p` (`+lat_0`) and `scale` (`+k_0`), and places
    the grid by projecting its origin and adding the grid offsets rotated by
    `az`. Only differences from the origin are used, so a false easting and
    northing (which SW4 cannot take) do not move the grid, and are left out.
    For EPSG:2193 this gives ``proj=tmerc ellps=GRS80 lon_p=173 lat_p=0
    scale=0.9996``, the parameters the defaults held before the CRS was
    stored.

    Parameters
    ----------
    crs : pyproj.CRS
        The realisation's projected CRS.

    Returns
    -------
    dict[str, Any]
        The `grid` command parameters, `proj` first (PROJ needs `+proj`
        before the others).

    Raises
    ------
    ValueError
        If SW4 cannot express the CRS: a projection other than transverse
        Mercator (which includes UTM), a prime meridian other than
        Greenwich, or an ellipsoid PROJ has no name for.
    """
    operation = crs.coordinate_operation
    method = operation.method_name if operation is not None else None
    if operation is None or method != _TRANSVERSE_MERCATOR:
        raise ValueError(
            f"SW4 cannot use {realisation_crs.describe(crs)}: its projection is"
            f" {method!r}, and the workflow can give SW4's grid command only a"
            f" {_TRANSVERSE_MERCATOR} (proj=tmerc) projection, such as NZTM or"
            " a UTM zone."
        )
    if crs.prime_meridian is None or crs.prime_meridian.longitude != 0.0:
        raise ValueError(
            f"SW4 cannot use {realisation_crs.describe(crs)}: its prime meridian"
            " is not Greenwich."
        )
    parameters = {parameter.name: parameter for parameter in operation.params}

    def degrees(name: str) -> float:
        parameter = parameters[name]
        if parameter.unit_name != "degree":
            raise ValueError(
                f"SW4 cannot use {realisation_crs.describe(crs)}: its {name} is in"
                f" {parameter.unit_name}, not degrees."
            )
        return float(parameter.value)

    return {
        "proj": "tmerc",
        "ellps": _proj_ellipsoid(crs),
        "lon_p": degrees("Longitude of natural origin"),
        "lat_p": degrees("Latitude of natural origin"),
        "scale": float(parameters["Scale factor at natural origin"].value),
    }


def grid_axes(azimuth: float) -> np.ndarray:
    """The axes of an SW4 grid (or sfile), in (easting, northing).

    SW4's azimuth is the clockwise angle from grid north to the grid's x
    (first) axis.

    Parameters
    ----------
    azimuth : float
        The grid's azimuth, in degrees.

    Returns
    -------
    np.ndarray
        The unit x and y axes, as rows: shape (2, 2).
    """
    radians = np.radians(azimuth)
    return np.array(
        [[np.sin(radians), np.cos(radians)], [np.cos(radians), -np.sin(radians)]]
    )


def check_grid_projection(
    crs: pyproj.CRS, projection: dict[str, Any], lat_lon: npt.ArrayLike
) -> None:
    """Check that SW4's projection places some points where a CRS does.

    SW4 projects from `SW4_GEOGRAPHIC_CRS` to the PROJ definition its `grid`
    command builds, and measures from the grid origin. Each point, relative
    to the first, must be within `GRID_PROJECTION_TOLERANCE_M` of where the
    CRS (from WGS84) places it. This catches an ellipsoid or datum SW4 does
    not apply, as well as a wrong derivation.

    Parameters
    ----------
    crs : pyproj.CRS
        The realisation's projected CRS.
    projection : dict[str, Any]
        The `grid` command's projection parameters, from `grid_projection`.
    lat_lon : npt.ArrayLike
        The points, shape (n, 2), in (lat, lon) order. The first is the grid
        origin.

    Raises
    ------
    ValueError
        If SW4 would place a point further than the tolerance from where the
        CRS places it.
    """
    points = np.atleast_2d(np.asarray(lat_lon, dtype=np.float64))
    sw4_definition = (
        f"+proj={projection['proj']} +ellps={projection['ellps']}"
        f" +lon_0={projection['lon_p']} +lat_0={projection['lat_p']}"
        f" +k_0={projection['scale']!r} +units=m"
    )
    sw4_transformer = pyproj.Transformer.from_crs(
        SW4_GEOGRAPHIC_CRS, sw4_definition, always_xy=True
    )
    sw4_xy = np.column_stack(sw4_transformer.transform(points[:, 1], points[:, 0]))
    crs_xy = source_crs.wgs_depth_to_projected(points, crs)
    error = np.linalg.norm((sw4_xy - sw4_xy[0]) - (crs_xy - crs_xy[0]), axis=1).max()
    if not error <= GRID_PROJECTION_TOLERANCE_M:
        raise ValueError(
            f"SW4's projection ({sw4_definition}) places the domain up to"
            f" {error:.3f} m from where {realisation_crs.describe(crs)} places it,"
            f" past the {GRID_PROJECTION_TOLERANCE_M} m tolerance."
        )


def supergrid_width(sw4_params: SW4Parameters, coarsest_resolution: float) -> float:
    """Compute the supergrid sponge width SW4 will use, in metres.

    `width=` takes precedence over `gp=`, as in SW4. `gp=` is measured on the
    coarsest grid.

    Parameters
    ----------
    sw4_params : SW4Parameters
        The SW4 parameters.
    coarsest_resolution : float
        The coarsest grid spacing in the run, in metres.

    Returns
    -------
    float
        The sponge width, in metres.
    """
    command = find_command(sw4_params.commands, "supergrid")
    parameters = command.parameters if command is not None else {}

    width = parameters.get("width")
    if width is not None:
        return float(width)

    gridpoints = parameters.get("gp")
    if gridpoints is None:
        gridpoints = SW4_DEFAULT_SUPERGRID_GRIDPOINTS

    return float(gridpoints) * coarsest_resolution


def coarsest_resolution(refinements: Refinements, depth_km: float) -> float:
    """Find the coarsest grid spacing SW4 will use for a domain, in metres.

    Parameters
    ----------
    refinements : Refinements
        The mesh refinements.
    depth_km : float
        The domain depth, in kilometres.

    Returns
    -------
    float
        The coarsest grid spacing, in metres.
    """
    return max(
        refinement.resolution
        for refinement in refinements.refinements_for_depth(depth_km)
    )


def gridpoints_from_domain(
    domain_parameters: DomainParameters, refinements: Refinements
) -> int:
    """Estimate the number of grid points in a refined domain.

    Parameters
    ----------
    domain_parameters : DomainParameters
        The domain to estimate for.
    refinements : Refinements
        The mesh refinements.

    Returns
    -------
    int
        The approximate number of grid points.
    """
    depth = domain_parameters.depth
    area = domain_parameters.domain.area * (1000**2)
    domain_refinements = refinements.refinements_for_depth(depth)
    top = 0.0
    gridpoints = 0
    for refinement in domain_refinements:
        volume = (refinement.bottom - top) * area
        gridpoints += int(volume // (refinement.resolution) ** 3)
        top = refinement.bottom
    return gridpoints


def minimum_fault_buffer_m(
    sw4_params: SW4Parameters, coarsest_resolution: float
) -> float:
    """Compute the smallest fault buffer that clears the supergrid sponge.

    This is the sponge width plus `STENCIL_MARGIN_GRIDPOINTS` grid points.

    Parameters
    ----------
    sw4_params : SW4Parameters
        The SW4 parameters.
    coarsest_resolution : float
        The coarsest grid spacing in the run, in metres.

    Returns
    -------
    float
        The minimum fault buffer, in metres.
    """
    return (
        supergrid_width(sw4_params, coarsest_resolution)
        + STENCIL_MARGIN_GRIDPOINTS * coarsest_resolution
    )


def check_fault_buffer(
    fault_buffer_km: float, sw4_params: SW4Parameters, coarsest_resolution: float
) -> None:
    """Check that a fault buffer keeps every source clear of the supergrid sponge.

    Parameters
    ----------
    fault_buffer_km : float
        The `velocity_model.fault_buffer` value, in kilometres.
    sw4_params : SW4Parameters
        The SW4 parameters.
    coarsest_resolution : float
        The coarsest grid spacing in the run, in metres.

    Raises
    ------
    ValueError
        If the buffer is smaller than `minimum_fault_buffer_m`.
    """
    minimum = minimum_fault_buffer_m(sw4_params, coarsest_resolution)
    if fault_buffer_km * 1000.0 < minimum:
        sponge = supergrid_width(sw4_params, coarsest_resolution)
        raise ValueError(
            f"The fault buffer of {fault_buffer_km:.3f} km is smaller than the "
            f"{minimum / 1000.0:.3f} km needed to keep sources out of the SW4 "
            f"supergrid absorbing layer. On a {coarsest_resolution:.0f} m "
            f"coarsest grid the sponge is {sponge / 1000.0:.3f} km wide, and a "
            f"source needs a further {STENCIL_MARGIN_GRIDPOINTS} grid points "
            f"({STENCIL_MARGIN_GRIDPOINTS * coarsest_resolution / 1000.0:.3f} km) "
            "of clearance for its own stencil and the dissipation operator. "
            "Inside the layer SW4 solves a damped, coordinate-stretched "
            "equation, so the result is not a ground motion. Raise "
            f"velocity_model.fault_buffer to at least {minimum / 1000.0:.3f} km, "
            "or narrow the supergrid."
        )


def check_lateral_gridpoints(
    x_m: float, y_m: float, sw4_params: SW4Parameters, coarsest_resolution: float
) -> None:
    """Check that a SW4 grid has a usable interior between its lateral sponges.

    Parameters
    ----------
    x_m, y_m : float
        The lateral extents of the SW4 grid, in metres, in SW4's own axis
        convention (`x` is north).
    sw4_params : SW4Parameters
        The SW4 parameters.
    coarsest_resolution : float
        The coarsest grid spacing in the run, in metres.

    Raises
    ------
    ValueError
        If either axis's interior is narrower than twice the stencil margin.
    """
    sponge = supergrid_width(sw4_params, coarsest_resolution)
    minimum_interior = 2 * STENCIL_MARGIN_GRIDPOINTS * coarsest_resolution

    for axis, extent in (("x", x_m), ("y", y_m)):
        interior = extent - 2 * sponge
        if interior < minimum_interior:
            raise ValueError(
                f"The SW4 grid's {axis} extent of {extent / 1000.0:.3f} km leaves "
                f"only {interior / 1000.0:.3f} km between its two "
                f"{sponge / 1000.0:.3f} km supergrid sponges, but at least "
                f"{minimum_interior / 1000.0:.3f} km "
                f"({2 * STENCIL_MARGIN_GRIDPOINTS} grid points on a "
                f"{coarsest_resolution:.0f} m grid) is needed for a usable "
                "interior. Widen the domain or narrow the supergrid."
            )


def absorbed_period(
    sw4_params: SW4Parameters,
    coarsest_resolution: float,
    vs_km_s: float,
    incidence_degrees: float = 0.0,
) -> float:
    """Compute the longest period the supergrid sponge can absorb, in seconds.

    This is `W cos(theta) / (ADIABATIC_COEFFICIENT * c)`.

    Parameters
    ----------
    sw4_params : SW4Parameters
        The SW4 parameters.
    coarsest_resolution : float
        The coarsest grid spacing in the run, in metres.
    vs_km_s : float
        The shear wave speed at the layer, in km/s.
    incidence_degrees : float, default 0.0
        The angle between the ray and the layer normal, in degrees.

    Returns
    -------
    float
        The longest absorbable period, in seconds.
    """
    width = supergrid_width(sw4_params, coarsest_resolution)
    speed = vs_km_s * 1000.0
    return (
        width
        * math.cos(math.radians(incidence_degrees))
        / (ADIABATIC_COEFFICIENT * speed)
    )
