"""SRF Generation.

Description
-----------
Produce an SRF from a realisation.

Inputs
------
A realisation file containing:
1. A source configuration,
2. A rupture propagation configuration,
3. A metadata configuration.

Typically, this information comes from a stage like [NSHM To Realisation](#nshm-to-realisation).

Outputs
-------
1. An [SRF](https://wiki.canterbury.ac.nz/display/QuakeCore/File+Formats+Used+In+Ground+Motion+Simulation#FileFormatsUsedInGroundMotionSimulation-SRFFormat) file containing the source slip definition for the realisation,
2. An updated realisation file containing the parameters used for SRF generation copied from the scientific defaults.

Environment
-----------
Can be run in the cybershake container. Can also be run from your own computer using the `realisation-to-srf` command which is installed after running `pip install ucgmsim-workflow@git+https://github.com/ucgmsim/workflow`. If you are executing on your own computer you also need to specify the work directory (with the `--work-directory` flag), a 1D velocity model (`--velocity-model-ffp`), and the path to a genslip binary (`--genslip-path`).

Usage
-----
`realisation-to-srf [OPTIONS] REALISATION_FFP OUTPUT_SRF_FILEPATH`

For More Help
-------------
See the output of `realisation-to-srf --help`.

Visualisation
-------------
You can visualise the output of this stage using the SRF plotting tools in the [source modelling](https://github.com/ucgmsim/visualization/blob/plots/wiki/Plotting-Tools.md) repository. Many of the tools take realisations as optional arguments to enhance the plot output.
"""

import dataclasses
import functools
import multiprocessing
import re
import shutil
import subprocess
from collections.abc import Iterable
from enum import Enum
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import scipy as sp
import typer
from scipy.sparse import csr_array

from qcore import cli
from source_modelling import crs as source_crs
from source_modelling import gsf, moment, rupture_propagation, srf
from source_modelling.sources import Fault, IsSource, Point
from workflow import log_utils, realisations, utils
from workflow.log_utils import log_call
from workflow.realisations import (
    Magnitudes,
    Rakes,
    RealisationMetadata,
    RupturePropagationConfig,
    RuptureVelocity,
    Seeds,
    SourceConfig,
    SRFConfig,
    VelocityModel1D,
)

app = typer.Typer()


def normalise_name(name: str) -> str:
    """
    Normalise a name (fault name, realisation name) as a filename.

    Parameters
    ----------
    name : str
        The name to normalise.

    Returns
    -------
    str
        The normalised equivalent of this name. Normalised names are entirely
        lower case, and all non-alphanumeric characters are replaced with "_".
    """

    return re.sub(r"\W", "_", name.lower())


def generate_fault_gsf(
    name: str,
    geometry: IsSource,
    rake: float,
    gsf_output_directory: Path,
    subdivision_resolution: float,
    slip: float | None = None,
    init_time: float | None = None,
) -> Path:
    """Write the fault geometry of a fault to a GSF file.

    Parameters
    ----------
    name : str
        The name of the fault.
    geometry : IsSource
        The geometry of the fault.
    rake : float
        The rake of the fault.
    gsf_output_directory : Path
        The directory to output the GSF file to.
    subdivision_resolution : float
        The geometry resolution.
    slip : float, optional
        The slip value to write to the GSF file. If None, the slip will not be written.
    init_time : float, optional
        The initial time (INIT_TIME) to write to the GSF file.
        If None, a default value of -1 will be set by `gsf.write_gsf()`.

    Returns
    -------
    Path
        The path to the generated GSF file.
    """
    gsf_output_filepath = gsf_output_directory / f"{normalise_name(name)}.gsf"
    gsf_df = gsf.source_to_gsf_dataframe(geometry, subdivision_resolution)
    gsf_df["loc_rake"] = rake
    if slip is not None:
        gsf_df["slip"] = slip
    if init_time is not None:
        gsf_df["init_time"] = init_time
    gsf.write_gsf(gsf_df, gsf_output_filepath)
    return gsf_output_filepath


def concatenate_csr_arrays(csr_arrays: list[csr_array]) -> csr_array:
    """Concatenate a list of sparse arrays.

    Concatenates a list of sparse arrays with varying column
    widths. It will do this by padding the arrays and assuming that
    all returned arrays should be left-aligned.

    Parameters
    ----------
    csr_arrays : list[csr_array]
        The sparse arrays to concatenate.

    Returns
    -------
    csr_array
        The left-aligned and concatenated sparse array. If the arrays have
        dimensions (r_i, c_i), then the output array will have dimensions
        (∑ r_i, max {c_i}).
    """
    max_columns = max(arr.shape[1] for arr in csr_arrays)
    padded_arrays = [
        (
            sp.sparse.hstack(
                [
                    arr,
                    sp.sparse.csr_array(
                        (arr.shape[0], max_columns - arr.shape[1]), dtype=np.float32
                    ),
                ]
            )
            if arr.shape[1] < max_columns
            else arr
        )
        for arr in csr_arrays
    ]
    return sp.sparse.vstack(padded_arrays)


def concatenate_slip_values(
    slip_values: Iterable[csr_array],
) -> csr_array | None:
    """Concatenate a list of slip arrays.

    Parameters
    ----------
    slip_values : Iterable[csr_array]
        The slip arrays to concatenate.

    Returns
    -------
    csr_array or None
        The concatenated slip array, or None if the slip array
        contains no non-zero values.
    """
    slip_values = list(slip_values)
    if sum(slip.count_nonzero() for slip in slip_values) == 0:
        return None
    concatenated_slip = concatenate_csr_arrays(slip_values)
    return concatenated_slip


def stitch_srf_files(
    faults: dict[str, IsSource],
    rupture_propagation_config: RupturePropagationConfig,
    output_directory: Path,
    output_name: str,
) -> Path:
    """Stitch SRF files together in the order of rupture propagation.

    Parameters
    ----------
    faults : dict[str, IsSource]
        The faults and their geometries.
    rupture_propagation_config : RupturePropagationConfig
        The rupture propagation configuration.
    output_directory : Path
        The output directory containing fault SRF files.
    output_name : str
        The name of the output SRF file.

    Returns
    -------
    Path
        The path to the stitched together SRF file.
    """
    output_srf_path = output_directory / f"{output_name}.srf"

    # Determine the order of faults from the rupture causality tree
    srf_stitching_order = rupture_propagation.tree_nodes_in_order(
        rupture_propagation_config.rupture_causality_tree
    )

    srf_file_map: dict[str, srf.SrfFile] = {}
    # Jump distances are straight lines in the faults' CRS, the realisation's.
    crs = source_crs.check_same_crs(*faults.values())

    def compute_rupture_delay(
        tinit: float, parent_coordinates: np.ndarray, child_coordinates: np.ndarray
    ) -> float:
        """Compute the rupture jump delay between the parent SRF and child SRF.

        delay = T_p + d / s
        where T_p is the initial rupture time of the closest point on
        the parent SRF, d is the jumping distance, and s is the average
        rupture speed between the two jump points.

        Parameters
        ----------
        tinit : float
            The initiation time for the jumping point on the parent SRF.
        parent_coordinates : np.ndarray
            The coordinates of the parent jumping location, WGS84+depth (jumping from here).
        child_coordinates : np.ndarray
            The coordinates of the child jumping location, WGS84+depth (jumping to here).

        Returns
        -------
        float
            The delay for the child SRF.
        """
        jump_distance_km = (
            np.linalg.norm(
                source_crs.wgs_depth_to_projected(child_coordinates, crs)
                - source_crs.wgs_depth_to_projected(parent_coordinates, crs)
            )
            / 1000
        )
        # TODO: Add exponential random variable here to perturb the jump delay.
        return tinit + jump_distance_km / 3.5

    def process_fault(fault_name: str) -> None:
        """Delay fault SRF according to rupture delay from parents + propagation speed across the gap between faults.

        Parameters
        ----------
        fault_name : str
            The fault to process.
        """
        fault = faults[fault_name]
        parent_fault_name = rupture_propagation_config.rupture_causality_tree.get(
            fault_name
        )
        fault_srf_path = output_directory / "srf" / f"{normalise_name(fault_name)}.srf"
        fault_srf = srf.read_srf(fault_srf_path, crs=crs)

        if parent_fault_name:
            jump_point = rupture_propagation_config.jump_points[fault_name]
            # For all SRFs except the initial SRF, there is no hypocentre,
            # so we set shyp, dhyp to -999. This means "no hypocentre in
            # this segment".
            fault_srf.header["shyp"] = -999
            fault_srf.header["dhyp"] = -999

            parent_srf = srf_file_map[parent_fault_name]
            parent_fault = faults[parent_fault_name]

            parent_coordinates = (
                parent_fault.fault_coordinates_to_wgs_depth_coordinates(
                    jump_point.from_point
                )
            )
            child_coordinates = fault.fault_coordinates_to_wgs_depth_coordinates(
                jump_point.to_point
            )

            jump_index = int(
                np.argmin(
                    np.linalg.norm(
                        source_crs.wgs_depth_to_projected(
                            parent_srf.points[["lat", "lon", "dep"]].to_numpy()
                            * np.array([1, 1, 1000]),
                            crs,
                        )
                        - source_crs.wgs_depth_to_projected(parent_coordinates, crs),
                        axis=1,
                    )
                )
            )
            tinit = parent_srf.points["tinit"].iloc[jump_index]
            time_delay = compute_rupture_delay(
                tinit, parent_coordinates, child_coordinates
            )

            logger = log_utils.get_logger(__name__)
            fault_srf.points["tinit"] += time_delay
            logger.info(
                "computed delay",
                fault_name=fault_name,
                delay=time_delay,
                srf_min=fault_srf.points["tinit"].min(),
            )

        srf_file_map[fault_name] = fault_srf

    # Process each fault in the determined order
    for fault_name in srf_stitching_order:
        process_fault(fault_name)

    # Combine SRF file components
    combined_slipt_array = concatenate_slip_values(
        (
            fault_srf.slipt1_array
            if fault_srf.slipt1_array is not None
            else csr_array((len(fault_srf.points), 1))
        )
        for fault_srf in srf_file_map.values()
    )
    assert combined_slipt_array is not None

    versions = {srf_file.version for srf_file in srf_file_map.values()}
    if len(versions) != 1:
        raise ValueError(
            f"SRF versions must all be the same: found versions {','.join(map(str, versions))}"
        )

    version = next(iter(versions))

    combined_srf = srf.SrfFile(
        version=version,
        header=pd.concat([fault_srf.header for fault_srf in srf_file_map.values()]),
        points=pd.concat([fault_srf.points for fault_srf in srf_file_map.values()]),
        slipt1_array=combined_slipt_array,
        crs=crs,
    )

    # Write the combined SRF file
    srf.write_srf(output_srf_path, combined_srf)

    return output_srf_path


@dataclasses.dataclass
class SRFRealisationContext:
    """Realisation configuration for the entire SRF generation process."""

    source_config: SourceConfig
    """The sources to generate"""
    rupture_propagation_config: RupturePropagationConfig
    """The rupture propagation for the SRF to follow"""
    magnitudes: Magnitudes
    """The magnitudes of the component faults for individual SRF generation"""
    rakes: Rakes
    """The rakes of the component faults for individual SRF generation"""
    velocity_model_1d: VelocityModel1D
    """The 1D velocity model to use for SRF generation"""
    srf_config: SRFConfig
    """SRF configuration options to apply"""
    rupture_velocity: RuptureVelocity
    """Rupture velocity configuration"""


@dataclasses.dataclass
class SRFEnvironmentContext:
    """Environment context for working directory, output files, and binary paths."""

    genslip_path: Path
    """Path to genslip binary"""
    generic_slip2srf_path: Path
    """Path to generic_slip2srf binary"""
    work_directory: Path
    """Directory to output component SRF files, geometry files"""
    seeds: Seeds
    """Random seeds to apply for reproducibility"""

    @property
    def srf_directory(self) -> Path:
        """Path: the directory to write component SRF files."""
        return self.work_directory / "srf"

    @property
    def gsf_directory(self) -> Path:
        """Path: the directory to write geometry definition files."""
        return self.work_directory / "gsf"

    @property
    def velocity_model_path(self) -> Path:
        """Path: the directory to write the 1D velocity model to."""
        return self.work_directory / "velocity_model"


def _build_genslip_command(
    genslip_path: Path,
    gsf_file_path: Path,
    nx: int,
    ny: int,
    seed: int,
    velocity_model_path: Path,
    shypo: float,
    dhypo: float,
    magnitude: float,
    dt: float,
    srf_config: SRFConfig,
    rupture_velocity: RuptureVelocity,
) -> list[str]:
    """Build a genslip command to run.

    Parameters
    ----------
    genslip_path : Path
        Path to genslip executable.
    gsf_file_path : Path
        GSF file to read.
    nx : int
        Number of points along-strike.
    ny : int
        Number of points down-dip
    seed : int
        Genslip seed.
    velocity_model_path : Path
        Path to 1D velocity model.
    shypo : float
        Along-strike hypocentre.
    dhypo : float
        Down-dip hypocentre.
    magnitude : float
        SRF magnitude.
    dt : float
        Time resolution for SVFs.
    srf_config : SRFConfig
        Parameters for SRF generation.
    rupture_velocity : RuptureVelocity
        Parameters for rupture velocity config.

    Returns
    -------
    list[str]
        An argument list suitable to execute genslip with
        `subprocess.run`. First element is the genslip path,
        subsequent arguments are key=value pairs.
    """
    cmd = [
        str(genslip_path),
        f"infile={gsf_file_path}",
        "nh=1",
        "ns=1",
        f"nstk={nx}",
        f"ndip={ny}",
        f"seed={seed}",
        f"velfile={velocity_model_path}",
        f"shypo={shypo}",
        f"dhypo={dhypo}",
        f"mag={magnitude}",
        f"dt={dt}",
        f"rvfrac={rupture_velocity.rvfrac}",
        f"shal_vrup={rupture_velocity.rvfrac_shal}",
        f"shal_vrup_dep={rupture_velocity.shallow_depth}",
        f"shal_vrup_deprange={rupture_velocity.shallow_transition_range}",
        f"deep_vrup={rupture_velocity.rvfrac_deep}",
        f"deep_vrup_dep={rupture_velocity.deep_depth}",
        f"deep_vrup_deprange={rupture_velocity.deep_transition_range}",
    ]

    if rupture_velocity.rvfrac_slip_sig is not None:
        cmd.append(f"rvfrac_slip_sig={rupture_velocity.rvfrac_slip_sig}")

    skipped_fields = {"point_source_params", "dt"}
    for field in dataclasses.fields(srf_config):
        key = field.name
        value = getattr(srf_config, key)

        if value is None or value == [] or key in skipped_fields:
            continue
        if isinstance(value, list):
            serialised_value = ",".join([str(v) for v in value])
        elif isinstance(value, bool):
            serialised_value = "1" if value else "0"
        elif isinstance(value, Enum):
            serialised_value = str(value.value)
        elif dataclasses.is_dataclass(value):
            continue
        else:
            serialised_value = str(value)

        cmd.append(f"{key}={serialised_value}")

    return cmd


def generate_fault_srf(
    name: str, params: SRFRealisationContext, environment: SRFEnvironmentContext
) -> None:
    """Generate an SRF file for a given fault.

    Parameters
    ----------
    name : str
        The name of the fault.
    params : SRFRealisationContext
        The SRF realisation context to use.
    environment : SRFEnvironmentContext
        The SRF environment context to use.
    """
    fault = params.source_config.source_geometries[name]

    if isinstance(fault, Point):
        generate_point_source_srf(name, params, environment)
        # Return None here as no other code in this function should be run if generating a point source SRF.
        return

    resolution = params.srf_config.resolution

    if isinstance(fault, Fault):
        nx = sum(round(plane.length / resolution) for plane in fault.planes)
    else:
        nx = round(fault.length / resolution)
    ny = round(fault.width / resolution)

    gsf_file_path = generate_fault_gsf(
        name,
        fault,
        params.rakes.rakes[name],
        environment.gsf_directory,
        resolution,
    )

    genslip_hypocentre_coords = np.array([fault.length, fault.width]) * (
        params.rupture_propagation_config.hypocentres[name] - np.array([1 / 2, 0])
    )

    genslip_cmd = _build_genslip_command(
        genslip_path=environment.genslip_path,
        gsf_file_path=gsf_file_path,
        nx=nx,
        ny=ny,
        # NOTE: This stable hash trick is also used in hf-sim, and is
        # designed to give order invariant stable hashes for segments
        # based on their names.
        seed=environment.seeds.genslip_seed ^ utils.stable_hash(name),
        velocity_model_path=environment.velocity_model_path,
        shypo=genslip_hypocentre_coords[0],
        dhypo=genslip_hypocentre_coords[1],
        magnitude=params.magnitudes.magnitudes[name],
        dt=params.srf_config.dt,
        srf_config=params.srf_config,
        rupture_velocity=params.rupture_velocity,
    )

    srf_file_path = environment.srf_directory / (normalise_name(name) + ".srf")
    with open(srf_file_path, "w", encoding="utf-8") as srf_file_handle:
        logger = log_utils.get_logger(__name__)
        logger.info("executing command", cmd=" ".join(genslip_cmd))
        try:
            proc = subprocess.run(
                genslip_cmd, stdout=srf_file_handle, stderr=subprocess.PIPE, check=True
            )
        except subprocess.CalledProcessError as e:
            logger.error(
                "failed",
                exception=e.output.decode("utf-8") if e.output else None,
                code=e.returncode,
                stderr=e.stderr.decode("utf-8"),
            )
            raise
        logger.info("command completed", stderr=proc.stderr.decode("utf-8"))


def generate_fault_srfs_multi(
    faults: dict[str, IsSource],
    params: SRFRealisationContext,
    environment: SRFEnvironmentContext,
    single_threaded: bool = False,
) -> None:
    """Generate fault SRF files in parallel.

    Parameters
    ----------
    faults : dict[str, IsSource]
        The faults and their geometries.
    params : SRFRealisationContext
        The SRF realisation context to use.
    environment : SRFEnvironmentContext
        The SRF environment context to use.
    single_threaded : bool, optional
        If True, generate each segment SRF on a single thread.
        Defaults to False, which uses multiprocessing to generate SRFs in parallel.
    """
    # need to do this before multiprocessing because of race conditions
    environment.srf_directory.mkdir(exist_ok=True)
    environment.gsf_directory.mkdir(exist_ok=True)
    params.velocity_model_1d.write_velocity_model(environment.velocity_model_path)

    single_threaded = single_threaded or len(faults) == 1
    if single_threaded:
        for name in faults:
            generate_fault_srf(name, params, environment)
    else:
        with multiprocessing.Pool(utils.get_available_cores()) as worker_pool:
            worker_pool.map(
                functools.partial(
                    generate_fault_srf, params=params, environment=environment
                ),
                list(faults),
            )


def rewrite_point_source_srf_as_v2(
    srf_ffp: Path, velocity_model_df: pd.DataFrame
) -> None:
    """Rewrite a version 1.0 SRF in place as version 2.0 with per-point vs and den.

    Parameters
    ----------
    srf_ffp : Path
        Path to the version 1.0 SRF written by ``generic_slip2srf``; overwritten as v2.0.
    velocity_model_df : pd.DataFrame
        The 1D velocity model containing columns:
            ``depth_km``: layer top depths (km)
            ``Vs``: layer shear-wave velocity (km/s)
            ``rho``: layer density (g/cm^3)

    Raises
    ------
    ValueError
        If the SRF at ``srf_ffp`` is not version 1.0.
    """
    srf_file = srf.read_srf(srf_ffp)
    if srf_file.version != "1.0":
        raise ValueError(
            f"Expected a version 1.0 SRF to rewrite as 2.0, but {srf_ffp} is version "
            f"{srf_file.version}."
        )
    layer_idx = moment.velocity_model_layer_index(
        velocity_model_df, srf_file.points["dep"].to_numpy()
    )

    dt_loc = srf_file.points.columns.get_loc("dt")
    # A type guard for ty: get_loc is typed int | slice | ndarray, but a
    # unique column like "dt" always resolves to a single int position.
    assert isinstance(dt_loc, int)
    srf_file.points.insert(
        dt_loc + 1,
        "vs",
        velocity_model_df["Vs"].to_numpy()[layer_idx] * 1e5,
    )  # *1e5 to convert km/s to cm/s
    srf_file.points.insert(
        dt_loc + 2,
        "den",
        velocity_model_df["rho"].to_numpy()[layer_idx],
    )
    srf_file.version = "2.0"
    srf.write_srf(srf_ffp, srf_file)


def generate_point_source_srf(
    name: str,
    params: SRFRealisationContext,
    environment: SRFEnvironmentContext,
) -> None:
    """Generate an SRF file for a given fault.

    Parameters
    ----------
    name : str
        The name of the fault.
    params : SRFRealisationContext
        The SRF realisation context to use.
    environment : SRFEnvironmentContext
        The SRF environment context to use.

    Returns
    -------
    None
        This function does not return a value; it writes the SRF file to disk.

    Raises
    ------
    ValueError
        If the realisation provides no point-source parameters
        (``srf_config.point_source_params`` is ``None``).
    subprocess.CalledProcessError
        If the ``generic_slip2srf`` command exits with a non-zero status.
    NotImplementedError
        If ``srf_config.srf_version`` is neither ``"1.0"`` nor ``"2.0"``.
    """

    if params.srf_config.point_source_params is None:
        raise ValueError(
            f"Point source parameters are required for generating SRF for fault '{name}'"
        )

    fault = params.source_config.source_geometries[name]

    resolution = params.srf_config.resolution

    # Get magnitude and convert to seismic moment
    magnitude = params.magnitudes.magnitudes[name]
    moment_newton_metre = moment.magnitude_to_moment(magnitude, bold_m=True)

    velocity_model_df = params.velocity_model_1d.model.copy()
    velocity_model_df["depth_km"] = (
        velocity_model_df["thickness"].cumsum() - velocity_model_df["thickness"]
    )

    # Get the source depth
    # divide by 1000 to convert depth from meters to kilometers
    source_depth_km = params.source_config.source_geometries[name].centroid[2] / 1000

    fault_area_km2 = (
        params.source_config.source_geometries[name].length
        * params.source_config.source_geometries[name].width
    )

    slip = moment.point_source_slip(
        moment_newton_metre, fault_area_km2, velocity_model_df, source_depth_km
    )

    gsf_file_path = generate_fault_gsf(
        name,
        fault,
        params.rakes.rakes[name],
        environment.gsf_directory,
        resolution,
        slip,
        init_time=params.srf_config.point_source_params.inittime,
    )

    generic_slip2srf_cmd = [
        str(environment.generic_slip2srf_path),
        f"infile={gsf_file_path}",
        f"outfile={environment.srf_directory / (normalise_name(name) + '.srf')}",
        "outbin=0",
        f"stype={params.srf_config.point_source_params.stype}",
        f"dt={params.srf_config.dt}",
        "plane_header=1",
        f"risetime={params.srf_config.point_source_params.risetime}",
        f"risetimefac={params.srf_config.point_source_params.risetimefac}",
        f"risetimedep={params.srf_config.point_source_params.risetimedep}",
    ]

    logger = log_utils.get_logger(__name__)
    logger.info("executing command", cmd=" ".join(generic_slip2srf_cmd))

    # generic_slip2srf writes the file directly so there is no need to open a file handle
    try:
        proc = subprocess.run(
            generic_slip2srf_cmd,
            stderr=subprocess.PIPE,
            check=True,
        )

    except subprocess.CalledProcessError as e:
        logger.error(
            "failed",
            exception=e.output.decode("utf-8") if e.output else None,
            code=e.returncode,
            stderr=e.stderr.decode("utf-8"),
        )
        raise
    logger.info("command completed", stderr=proc.stderr.decode("utf-8"))

    if params.srf_config.srf_version == "2.0":
        rewrite_point_source_srf_as_v2(
            environment.srf_directory / (normalise_name(name) + ".srf"),
            velocity_model_df,
        )
    elif params.srf_config.srf_version != "1.0":
        raise NotImplementedError(
            f"Point sources support SRF versions 1.0 and 2.0, not "
            f"{params.srf_config.srf_version!r}"
        )


@cli.from_docstring(app)
@log_call()
def generate_srf(
    realisation_ffp: Annotated[
        Path, typer.Argument(exists=True, readable=True, dir_okay=False)
    ],
    output_srf_filepath: Annotated[Path, typer.Argument(writable=True, dir_okay=False)],
    work_directory: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path(
        "/out"
    ),
    genslip_path: Annotated[Path, typer.Option(readable=True, dir_okay=False)] = Path(
        "/EMOD3D/tools/genslip_v5.4.2"
    ),
    generic_slip2srf_path: Annotated[
        Path, typer.Option(readable=True, dir_okay=False)
    ] = Path("/EMOD3D/tools/generic_slip2srf"),
    single_threaded: Annotated[bool, typer.Option()] = False,
) -> None:
    """Generate an SRF file from a given realisation specification.

    This function reads the realisation metadata and configurations from the
    specified JSON file. It then generates fault SRF files using the genslip
    tool and stitches these files into a final SRF file. The SRF configuration
    is updated and written back to the realisation file. Finally, the resulting
    SRF file is copied to the specified output path.

    Parameters
    ----------
    realisation_ffp : Path
        The filepath of the JSON file containing the realisation data.
    output_srf_filepath : Path
        The filepath where the final SRF file will be saved.
    work_directory : Path, optional
        Path to output intermediate geometry and SRF files.
    genslip_path : Path, optional
        Path to the genslip binary.
    generic_slip2srf_path : Path, optional
        Path to the generic_slip2srf binary.

    single_threaded : bool, optional
        If True, generate each segment SRF on a single thread.
    """
    metadata = RealisationMetadata.read_from_realisation(realisation_ffp)
    srf_config = SRFConfig.read_from_realisation_or_defaults(
        realisation_ffp, metadata.defaults_version
    )

    seeds = Seeds.read_from_realisation_or_random(realisation_ffp)
    rupture_propagation = RupturePropagationConfig.read_from_realisation(
        realisation_ffp
    )
    velocity_model_1d = VelocityModel1D.read_from_realisation_or_defaults(
        realisation_ffp, metadata.defaults_version
    )
    rakes = Rakes.read_from_realisation(realisation_ffp)
    magnitudes = Magnitudes.read_from_realisation(realisation_ffp)
    source_config = SourceConfig.read_from_realisation(realisation_ffp)
    rupture_velocity = RuptureVelocity.read_from_realisation_or_defaults(
        realisation_ffp, metadata.defaults_version
    )

    params = SRFRealisationContext(
        source_config=source_config,
        rupture_propagation_config=rupture_propagation,
        magnitudes=magnitudes,
        rakes=rakes,
        velocity_model_1d=velocity_model_1d,
        srf_config=srf_config,
        rupture_velocity=rupture_velocity,
    )

    environment = SRFEnvironmentContext(
        work_directory=work_directory,
        genslip_path=genslip_path,
        generic_slip2srf_path=generic_slip2srf_path,
        seeds=seeds,
    )

    generate_fault_srfs_multi(
        source_config.source_geometries,
        params,
        environment,
        single_threaded=single_threaded,
    )
    srf_name = normalise_name(metadata.name)
    if len(source_config.source_geometries) > 1:
        stitch_srf_files(
            source_config.source_geometries,
            rupture_propagation,
            work_directory,
            srf_name,
        )
    else:
        source_name = next(iter(source_config.source_geometries))
        input_srf_path = work_directory / "srf" / f"{normalise_name(source_name)}.srf"
        output_srf_path = work_directory / f"{srf_name}.srf"
        shutil.move(input_srf_path, output_srf_path)
    srf_config.write_to_realisation(realisation_ffp)

    shutil.copyfile(work_directory / (srf_name + ".srf"), output_srf_filepath)
    realisations.append_log_entry(realisation_ffp)
