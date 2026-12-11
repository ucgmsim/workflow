"""SW4 Input Generation.

Description
-----------
Render the SW4 input file for a realisation: the grid, the refinement stack,
the source, the stations, and the commands in the realisation's `sw4` section.
The requested domain becomes the grid's interior, padded laterally by one
supergrid width on each side.

The grid's map projection comes from the realisation's CRS
(`workflow.sw4.grid_projection`), the CRS the domain and the NZCVM velocity
model are in. The sfile does not record its CRS, so its grid is checked
against the domain in the realisation's CRS: its azimuth must be the domain's
grid bearing, and its footprint must hold the SW4 grid.

Inputs
------
1. A realisation file containing domain parameters,
2. A station file,
3. An SRF file,
4. An SW4 sfile velocity model.

Outputs
-------
An SW4 input file.
"""

import copy
import itertools
import string
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import typer
from nzcvm.formats import sfile

from qcore import cli
from source_modelling import crs as source_crs
from workflow import log_utils, sw4
from workflow.bounding_box import BoundingBox
from workflow.realisations import (
    DomainParameters,
    NZCVMSettings,
    RealisationMetadata,
    Refinement,
    Refinements,
    SW4Command,
    SW4Parameters,
    VelocityModelParameters,
    find_command,
)

app = typer.Typer()

IMAGE_TIME_KEYS = frozenset({"time", "timeInterval", "cycle", "cycleInterval"})
"""Parameter keys that determine when an `imagehdf5` command fires. If none of
these are set, SW4 never emits the image, so we default to the simulation end time."""

SW4_TEMPLATE = string.Template("""
${fileio}

${grid}

${time}

${rupturehdf5}
${refinements}

${other_commands}

${sfile}
${rechdf5}
""")


SFILE_AZIMUTH_TOLERANCE_DEG = 1e-4
"""How far, in degrees, the sfile's grid azimuth may be from the domain's grid
bearing. A grid made in another CRS is rotated by the difference of the two
CRSs' grid convergences, degrees apart for two transverse Mercator zones."""

SFILE_FOOTPRINT_TOLERANCE_M = 1.0
"""How far, in metres, the SW4 grid may reach past the sfile's footprint."""


def _azimuth_from_velocity_model(velocity_model: h5py.File) -> float:
    """Extract the azimuth value from a velocity model HDF5 file."""
    _, _, azimuth = velocity_model.attrs[sfile.ORIGIN_AZIM_ATTR]
    return float(azimuth)


def _origin_from_velocity_model(velocity_model: h5py.File) -> tuple[float, float]:
    """Extract the (lat, lon) of the grid origin from a velocity model HDF5 file."""
    lon, lat, _ = velocity_model.attrs[sfile.ORIGIN_AZIM_ATTR]
    return float(lat), float(lon)


def _check_velocity_model_frame(
    domain: BoundingBox,
    sfile_origin: tuple[float, float],
    sfile_azimuth: float,
    sfile_footprint: tuple[float, float],
) -> None:
    """Check that the sfile's grid holds the SW4 grid, in the domain's CRS.

    `create-nzvm-input` grids the velocity model in the realisation's CRS, at
    the domain's grid bearing, around the padded domain. An sfile made in
    another CRS, or for another domain, fails here rather than being read
    rotated or shifted by SW4.

    Parameters
    ----------
    domain : BoundingBox
        The SW4 grid's footprint: the domain padded by the supergrid.
    sfile_origin : tuple[float, float]
        The (lat, lon) of the sfile grid's origin (its bottom-left corner).
    sfile_azimuth : float
        The sfile grid's azimuth: the grid bearing, in the CRS it was made
        in, of its first (north) axis.
    sfile_footprint : tuple[float, float]
        The sfile grid's extent along its first (north) and second (east)
        axes, in metres.

    Raises
    ------
    ValueError
        If the sfile's azimuth is not the domain's grid bearing, or the SW4
        grid reaches outside the sfile.
    """
    bearing = float(domain.bearing)
    difference = (sfile_azimuth - bearing + 180.0) % 360.0 - 180.0
    if abs(difference) > SFILE_AZIMUTH_TOLERANCE_DEG:
        raise ValueError(
            f"The velocity model's grid azimuth ({sfile_azimuth:.6f} degrees) is"
            f" not the domain's grid bearing ({bearing:.6f} degrees) in the"
            f" realisation's CRS ({domain.crs.name}), so it was made in another CRS"
            " or for another domain. Regenerate it with `create-nzvm-input` from"
            " this realisation."
        )
    origin = source_crs.wgs_depth_to_projected(np.array(sfile_origin), domain.crs)
    radians = np.radians(sfile_azimuth)
    # The sfile's (north, east) axes, in (easting, northing).
    axes = np.array(
        [[np.sin(radians), np.cos(radians)], [np.cos(radians), -np.sin(radians)]]
    )
    along = (domain.bounds - origin) @ axes.T
    extent = np.array(sfile_footprint)
    tolerance = SFILE_FOOTPRINT_TOLERANCE_M
    if not np.all((along >= -tolerance) & (along <= extent + tolerance)):
        overreach = float(np.max(np.maximum(-along, along - extent)))
        raise ValueError(
            "The SW4 grid (including its supergrid padding) reaches"
            f" {overreach:.1f} m outside the velocity model, placed in the"
            f" realisation's CRS ({domain.crs.name}). Regenerate the velocity model"
            " with `create-nzvm-input` from this realisation."
        )


def _grid_projection(sw4_params: SW4Parameters, domain: BoundingBox) -> dict[str, Any]:
    """The SW4 grid projection of the domain's CRS, checked against the domain.

    Parameters
    ----------
    sw4_params : SW4Parameters
        The realisation's SW4 parameters, whose `grid` command must not set a
        projection of its own.
    domain : BoundingBox
        The SW4 grid's footprint, in the realisation's CRS. Its first corner
        is the grid origin.

    Returns
    -------
    dict[str, Any]
        The `grid` command's projection parameters.

    Raises
    ------
    ValueError
        If the realisation's `grid` command sets projection parameters, or
        SW4 cannot use the CRS (see `workflow.sw4.grid_projection` and
        `workflow.sw4.check_grid_projection`).
    """
    grid = find_command(sw4_params.commands, "grid")
    if grid is not None and (
        fixed := sorted(sw4.GRID_PROJECTION_KEYS & grid.parameters.keys())
    ):
        raise ValueError(
            f"The SW4 grid command sets {fixed}, but the grid's projection comes"
            " from the realisation's CRS (metadata.crs). Remove them (`migrate`"
            " does this for realisations made before the CRS was stored)."
        )
    projection = sw4.grid_projection(domain.crs)
    sw4.check_grid_projection(domain.crs, projection, domain.corners)
    return projection


def _topography_height_from_velocity_model(
    velocity_model: h5py.File,
) -> tuple[float, float]:
    """Extract the minimum topography height from a velocity model HDF5 file."""
    global_min, zmax = velocity_model.attrs[sfile.MIN_MAX_DEPTH_ATTR]
    return -float(global_min), float(zmax)


def _lateral_footprint_from_velocity_model(
    velocity_model: h5py.File,
) -> tuple[float, float]:
    """Measure the lateral footprint of a velocity model sfile, in metres."""
    material = velocity_model[sfile.MATERIAL_GROUP]
    grid_name = max(
        material, key=lambda name: material[name].attrs[sfile.HORIZONTAL_ATTR]
    )
    grid = material[grid_name]
    resolution = float(grid.attrs[sfile.HORIZONTAL_ATTR])
    # Every material component of a grid has the same shape, so the first one is
    # representative.
    nx, ny = next(iter(grid.values())).shape[:2]
    return (nx - 1) * resolution, (ny - 1) * resolution


# NOTE: despite being private, this function has a complete numpy docstring to help explain the outputs.
def _build_sw4_commands(
    sw4_params: SW4Parameters,
    projection: dict[str, Any],
    x: float,
    y: float,
    z: float,
    dx: float,
    azimuth: float,
    lon: float,
    lat: float,
    velocity_model_name: str,
    velocity_model_directory: Path,
    topography_zmax: float | None,
    simulation_time: float,
) -> tuple[SW4Command, list[SW4Command]]:
    """Resolve SW4Parameters.commands, layering in runtime-computed values.

    Parameters
    ----------
    sw4_params : SW4Parameters
        The SW4 parameters read from the realisation (or defaults).
    projection : dict[str, Any]
        The grid's map projection parameters, from the realisation's CRS
        (`workflow.sw4.grid_projection`).
    x, y, z : float
        Simulation domain extents (metres).
    dx : float
        Grid spacing of the bottom refinement layer (metres).
    azimuth : float
        Grid azimuth, taken from the velocity model.
    lon, lat : float
        Grid origin coordinates.
    velocity_model_name : str
        Filename of the velocity model sfile.
    velocity_model_directory : Path
        Directory containing the velocity model sfile.
    topography_zmax : float | None
        Computed maximum topography depth, or None when SW4 runs without
        topography.
    simulation_time : float
        Simulation duration (seconds), used as the default image output time.

    Returns
    -------
    tuple[SW4Command, list[SW4Command]]
        The resolved `grid` command, and every other resolved command.

    Raises
    ------
    ValueError
        If `sw4_params.commands` has no `grid` command.
    """
    commands = sw4_params.commands
    grid = find_command(commands, "grid")
    if grid is None:
        raise ValueError("SW4 configuration is missing a required 'grid' command")
    topography = find_command(commands, "topography")

    grid_command = grid.merged(
        **projection, x=x, y=y, z=z, h=dx, az=azimuth, lon=lon, lat=lat
    )
    other_commands = []
    for command in commands:
        if command is grid:
            continue
        if topography is not None and command is topography:
            other_commands.append(
                command.merged(
                    input="sfile",
                    zmax=topography_zmax,
                    file=f"{velocity_model_directory}/{velocity_model_name}",
                )
            )
        elif command.name == "imagehdf5" and not (
            IMAGE_TIME_KEYS & command.parameters.keys()
        ):
            other_commands.append(command.merged(time=simulation_time))
        else:
            other_commands.append(command)

    return grid_command, other_commands


def _check_topography_mode(
    decay_set: bool, topography: SW4Command | None, topography_height: float
) -> None:
    """Check the realisation and the sfile agree on whether SW4 has topography.

    Raises
    ------
    ValueError
        If the SW4 `topography` command and the NZCVM decay disagree, or the
        sfile has topography where none was asked for.
    """
    if topography is not None and decay_set:
        raise ValueError(
            "The SW4 commands include `topography`, but the velocity model has a"
            " terrain decay, which flattens it into a nominal model for SW4"
            " without topography. Remove the decay (`nzcvm.decay: null`) to run"
            " with topography, or the `topography` command to run without."
        )
    if topography is None and not decay_set:
        raise ValueError(
            "The SW4 commands have no `topography` command, but the velocity"
            " model has no terrain decay, so it keeps its topography. Add a"
            " decay (`nzcvm.decay`) to run SW4 without topography, or the"
            " `topography` command to run with it."
        )
    # A nominal sfile puts its free surface at z = 0 everywhere.
    if decay_set and topography_height != 0.0:
        raise ValueError(
            "The realisation runs SW4 without topography, but the sfile reaches"
            f" {topography_height:.1f} m above sea level. Regenerate it with"
            " `create-nzvm-input` from this realisation."
        )


def _adjust_for_topography(
    refinements: list[Refinement], topography_zmax: float, nzmin: int = 12
) -> tuple[list[Refinement], float]:
    """Deepen refinement layers so each holds at least `nzmin` cells."""

    # GOAL: We want to ensure every refinement has at least `nzmin` layers. We
    # do this because SW4 requires a minimum number of gridpoints in each
    # refinement. On a free surface this is achieved simply by ensuring each
    # input refinement is at least `nzmin` gridpoints from the one above it.
    # Topography complicates the picture. SW4 requires that the topography is
    # backed by curvilinear layers down to a certain depth (see the HACK below).
    # These layers we will call topographic layers. Usually these layers subsume
    # the refinements listed in the realisation, so that the bookkeeping is
    # roughly the same. The last topographic layer can cut between input
    # refinements to introduce an additional *implicit* curvilinear layer. So
    # even if each refinement is well separated, the implicit layer might be
    # too thin. We illustrate all of this diagrammatically here.
    #
    # Example: refinements of 100 m down to 5000 m and 200 m down to 25000 m,
    # with topography_zmax = 5400 m and nzmin = 12 (depths not to scale).
    #
    #         BEFORE                                 AFTER
    #
    #   ~~~~~~~~~~~~~~~~~~~ topography        ~~~~~~~~~~~~~~~~~~~ topography
    #   | curvilinear     |                   | curvilinear     |
    #   | h = 100 m       |                   | h = 100 m       |
    #   +-----------------+ z = 5000          +-----------------+ z = 5000
    #   | implicit, 200 m | 2 cells (< 12)    | implicit        |
    #   +=================+ z = 5400          | curvilinear     |
    #   | cartesian       |   topo zmax       | h = 200 m       | 12 cells
    #   | h = 200 m       |                   |                 |
    #   |                 |                   +=================+ z = 7400
    #   |                 |                   | cartesian       |   topo zmax
    #   |                 |                   | h = 200 m       |
    #   +-----------------+ z = 25000         +-----------------+ z = 25000
    #
    #   ---  input refinement boundary      ===  topographic boundary (zmax)
    #
    # The input refinements are untouched here; only topography_zmax moves. Had
    # topography_zmax instead landed just *above* an input boundary (e.g.
    # 4800 m), the thin layer would be the one below it, and it is the input
    # refinement (5000 m -> 6000 m) that gets pushed down instead.

    # The solution is to ensure that the input refinement intersecting the
    # topographic boundary is wide enough so that above and below the
    # topographic boundary we still have `nzmin` points. This seems challenging,
    # but the algorithm actually ends up being simple:
    #
    # 1. Introduce the topography bottom as an additional refinement with the
    # same resolution as the bottom of the topography; this accounts for the
    # implicit layer that SW4 inserts in its models.
    # 2. Walk over each refinement and ensure that each refinement is separated
    # by `nzmin` cells from the one above.
    # 3. Delete the implicit layer but record its bottom.

    # This bottom is where we should tell SW4 to terminate the topographic
    # layers. That closes the loop and ensures the model we build here matches
    # what SW4 constructs in its code.

    # Ensure no side effects
    refinements = copy.deepcopy(refinements)
    # By shallow copying the refinements again, we can record all the
    # refinements the user specified, but their depths will be automatically
    # updated by the loop below, which mutates the refinements they share. It
    # also means that the topography layer (which is added to the `refinements`
    # list but not `real_refinements`) is not returned at the end.
    real_refinements = refinements.copy()
    try:
        topography_resolution = min(
            (
                refinement
                for refinement in refinements
                if refinement.bottom > topography_zmax
            ),
            key=lambda r: r.bottom,
        ).resolution
    except ValueError as e:
        e.add_note(
            "This can happen if the simulation domain is too shallow for topography,"
            " or the refinements are not deep enough to capture the topographic"
            " extent. Raise the simulation depth, or increase the depth of the"
            " refinements."
        )
        raise
    topography = Refinement(bottom=topography_zmax, resolution=topography_resolution)
    refinements.append(topography)
    refinements.sort(key=lambda r: r.bottom)

    for above, below in itertools.pairwise(refinements):
        thickness = below.bottom - above.bottom
        nz = thickness // below.resolution
        cells_needed = nzmin - nz
        if cells_needed > 0:
            below.bottom += cells_needed * below.resolution

    topography_zmax = topography.bottom

    return real_refinements, topography_zmax


@cli.from_docstring(app)
def generate_sw4_input(
    realisation_ffp: Path,
    station_path: Path,
    srf_path: Path,
    velocity_model: Path,
    work_directory: Path,
    output_path: Path,
) -> None:
    """Generate an SW4 input file for a realisation.

    Parameters
    ----------
    realisation_ffp : Path
        Path to the realisation file.
    station_path : Path
        Path to the station file.
    srf_path : Path
        Path to the SRF file.
    velocity_model : Path
        Path to the velocity model file.
    work_directory : Path
        Path to the work directory.
    output_path : Path
        Path to the output SW4 file.
    """
    metadata = RealisationMetadata.read_from_realisation(realisation_ffp)
    domain_parameters = DomainParameters.read_from_realisation(realisation_ffp)
    theoretical_refinements = Refinements.read_from_realisation_or_defaults(
        realisation_ffp, metadata.defaults_version
    )
    sw4_params = SW4Parameters.read_from_realisation_or_defaults(
        realisation_ffp, metadata.defaults_version
    )
    velocity_model_parameters = (
        VelocityModelParameters.read_from_realisation_or_defaults(
            realisation_ffp, metadata.defaults_version
        )
    )
    nzcvm_settings = NZCVMSettings.read_from_realisation_or_defaults(
        realisation_ffp, metadata.defaults_version
    )
    logger = log_utils.get_logger(__name__)

    with h5py.File(velocity_model, "r") as f:
        # The grid azimuth must match the velocity model's azimuth inside SW4.
        azimuth = _azimuth_from_velocity_model(f)
        sfile_origin = _origin_from_velocity_model(f)
        topography_height, sfile_zmax = _topography_height_from_velocity_model(f)
        sfile_x, sfile_y = _lateral_footprint_from_velocity_model(f)

    _check_topography_mode(
        nzcvm_settings.decay is not None,
        find_command(sw4_params.commands, "topography"),
        topography_height,
    )

    depth = domain_parameters.depth
    time = domain_parameters.duration
    refinements = theoretical_refinements.refinements_for_depth(depth)

    topography_zmax = None
    if nzcvm_settings.decay is None:
        # HACK: The SW4 User Guide (Chapter 5) suggests
        # z_max >= -e_min + 3 (e_max - e_min), where e_min and e_max are the
        # minimum and maximum topography levels of the velocity model. We assume
        # that the minimum elevation is zero (i.e. every simulation contains
        # ocean, and there is no ocean bathymetry).
        refinements, topography_zmax = _adjust_for_topography(
            refinements, 3 * topography_height, nzmin=sw4_params.nz_min
        )
    # Without topography, SW4's grids are all Cartesian below a flat free
    # surface at z = 0 (`EW::cleanUpRefinementLevels`), so the refinements stand
    # as given.
    refinements = sorted(refinements, key=lambda r: r.bottom)
    coarsest_resolution = refinements[-1].resolution
    supergrid_width = sw4.supergrid_width(sw4_params, coarsest_resolution)

    sw4.check_fault_buffer(
        velocity_model_parameters.fault_buffer, sw4_params, coarsest_resolution
    )

    # Per the SW4 User Guide, the supergrid sponge (30 gridpoints by default) at
    # the bottom of the domain must be contained in the bottom refinement.
    refinements[-1].bottom += supergrid_width
    depth += supergrid_width / 1000.0

    # Pad the sw4 domain so that the supergrid is accounted for.
    supergrid_width_km = supergrid_width / 1000.0
    padded_domain = domain_parameters.domain.pad(
        pad_x=(supergrid_width_km, supergrid_width_km),
        pad_y=(supergrid_width_km, supergrid_width_km),
    )
    x = padded_domain.extent_x * 1000.0
    y = padded_domain.extent_y * 1000.0

    # In SW4, the domain always begins at the bottom-left corner (which is
    # corners[0] by construction).
    lat, lon = padded_domain.corners[0]

    # NOTE: In SW4 x = north, but in the workflow y = north.
    sw4.check_lateral_gridpoints(y, x, sw4_params, coarsest_resolution)

    if refinements[-1].bottom > sfile_zmax:
        raise ValueError("Bottom of domain exceeds velocity model bounds")

    # Double-check that the sfile domain is large enough for the domain we are simulating.
    if y > sfile_x or x > sfile_y:
        raise ValueError(
            f"The SW4 grid ({y / 1000.0:.3f} x {x / 1000.0:.3f} km, "
            "north x east, including its supergrid padding) is not contained in "
            f"the velocity model ({sfile_x / 1000.0:.3f} x "
            f"{sfile_y / 1000.0:.3f} km). Regenerate the velocity model with "
            "`create-nzvm-input`, which pads the model to cover the padded SW4 "
            "grid."
        )
    # A CRS SW4 cannot grid in is reported as that, before the sfile's frame in
    # that CRS is judged.
    projection = _grid_projection(sw4_params, padded_domain)
    _check_velocity_model_frame(
        padded_domain, sfile_origin, azimuth, (sfile_x, sfile_y)
    )

    logger.info(
        "SW4 supergrid geometry",
        supergrid_width_m=supergrid_width,
        absorbed_period_normal_incidence_s=sw4.absorbed_period(
            sw4_params,
            coarsest_resolution,
            # NOTE: `s_wave_velocity` is in m/s, `absorbed_period` wants km/s.
            velocity_model_parameters.s_wave_velocity / 1000.0,
        ),
        absorbed_period_60_degrees_s=sw4.absorbed_period(
            sw4_params,
            coarsest_resolution,
            velocity_model_parameters.s_wave_velocity / 1000.0,
            incidence_degrees=60.0,
        ),
        fault_buffer_km=velocity_model_parameters.fault_buffer,
    )

    refinements_str = "\n".join(
        SW4Command("refinement", {"zmax": f"{refinement.bottom:.1f}"}).render()
        for refinement in refinements[
            :-1
        ]  # The last refinement layer is implicitly the bottom of the domain.
    )
    dx = refinements[-1].resolution

    velocity_model_directory = velocity_model.parent
    velocity_model_name = velocity_model.name
    # Either the minimum-gridpoint adjustment in `refinements_for_depth` or the
    # topography-following adjustment in `_adjust_for_topography` can push the
    # bottom refinement deeper, increasing the total depth of the model. Here we
    # account for that by updating `depth` to reflect this change.
    depth = max(depth, refinements[-1].bottom / 1000.0)
    grid_command, other_commands = _build_sw4_commands(
        sw4_params,
        projection,
        # NOTE: In SW4 x = north, but in the workflow y = north.
        x=y,
        y=x,
        z=depth * 1000.0,
        dx=dx,
        azimuth=azimuth,
        lon=lon,
        lat=lat,
        velocity_model_name=velocity_model_name,
        velocity_model_directory=velocity_model_directory,
        topography_zmax=topography_zmax,
        simulation_time=time,
    )

    low_frequency_output = work_directory / "out.h5"
    output_path.write_text(
        SW4_TEMPLATE.substitute(
            fileio=SW4Command(
                "fileio",
                {
                    "path": str(work_directory),
                    "verbose": sw4_params.verbose,
                    "printcycle": sw4_params.printcycle,
                },
            ).render(),
            grid=grid_command.render(),
            time=SW4Command("time", {"t": time}).render(),
            rupturehdf5=SW4Command("rupturehdf5", {"file": str(srf_path)}).render(),
            refinements=refinements_str,
            other_commands="\n".join(command.render() for command in other_commands),
            sfile=SW4Command(
                "sfile",
                {
                    "filename": velocity_model_name,
                    "directory": str(velocity_model_directory),
                },
            ).render(),
            rechdf5=SW4Command(
                "rechdf5",
                {
                    "infile": str(station_path),
                    "outfile": str(low_frequency_output.relative_to(work_directory)),
                },
            ).render(),
        )
    )
