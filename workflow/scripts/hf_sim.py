"""High Frequency Simulation.

Description
-----------
Generate stochastic high frequency ground acceleration data for a number of stations.

Inputs
------
1. A site table of the stations to simulate (`stations.parquet`, see `workflow.sites`),
2. A 1D velocity model or, with `--velocity-model nzcvm`, NZCVM's models and surfaces,
   as the realisation's `nzcvm` section names them,
3. A stoch slip model (HDF5) from `generate-stoch`,
4. A realisation with domain parameters, sources and metadata.

Outputs
-------
1. A combined HF simulation output containing ground acceleration data for each station.

Environment
-----------
Can be run in the cybershake container. Can also be run from your own computer using the
`hf-sim` command after `pip install workflow@git+https://github.com/ucgmsim/workflow`.

Usage
-----
`hf-sim [OPTIONS] REALISATION_FFP STOCH_FFP SITES_FFP OUT_FILE`

For More Help
-------------
See the output of `hf-sim --help`.
"""

import functools
import multiprocessing
import tempfile
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import dask
import dask.array as da
import numpy as np
import threadpoolctl
import typer
import xarray as xr
from tqdm.dask import TqdmCallback

import hf_simulation
from qcore import cli
from workflow import log_utils, nzcvm_medium, realisations, sites, utils
from workflow.realisations import (
    DomainParameters,
    HFConfig,
    HFVelocityModel1D,
    NZCVMSettings,
    RealisationMetadata,
    RuptureVelocity,
    Seeds,
    SourceConfig,
)
from workflow.waveforms import Component, time_axis

app = typer.Typer()

TARGET_CHUNK_BYTES = 128 * 2**20
"""Target size of a dask chunk (all components for a batch of stations)."""

PATH_DURATIONS = {
    0: hf_simulation.GRAVES_PITARKA_2010,
    11: hf_simulation.BOORE_THOMPSON_2014,
    12: hf_simulation.BOORE_THOMPSON_2015,
}
"""The path duration each `path_duration_model` names."""


class VelocityModel(StrEnum):
    """Which velocity model the rays are traced through."""

    ONE_D = "1d"
    NZCVM = "nzcvm"


def _event_config(hf_config: HFConfig, sources: Iterable[str]) -> HFConfig:
    """Find the one `hf` configuration of the event.

    The stress parameter is left out: `generate-stoch` applies each source's own.

    Raises
    ------
    ValueError
        If the sources' `hf` sections, less the stress parameter, differ.
    """
    configs = hf_config.for_sources(sources)
    for config in configs.values():
        del config.source["stress_drop_bars"]
    return realisations.agreed(configs)


def read_stoch(stoch_ffp: Path) -> tuple[float, float, list[xr.Dataset]]:
    """Read a stoch slip model written by `generate-stoch`.

    Parameters
    ----------
    stoch_ffp : Path
        Path to the slip model.

    Returns
    -------
    dx : float
        Subfault length along strike shared by every plane (km).
    dy : float
        Subfault width down dip shared by every plane (km).
    planes : list of xr.Dataset
        Each plane of the slip model, in SRF order.
    """
    # Not h5netcdf, which finds each dimension's name by searching the whole file, so its
    # time to open a stoch file is quadratic in the planes.
    with xr.open_datatree(stoch_ffp, engine="netcdf4") as tree:
        # HDF5 lists groups by name, so plane_10 would come before plane_2.
        names = sorted(tree.children, key=lambda name: int(name.removeprefix("plane_")))
        planes = [tree[name].to_dataset().load() for name in names]
        return float(tree.attrs["dx"]), float(tree.attrs["dy"]), planes


def _build_sources(
    stoch_ffp: Path,
    rupture_velocities: dict[str, RuptureVelocity],
    sigma: float,
    rng: np.random.Generator,
) -> hf_simulation.Sources:
    """Read a stoch slip model written by `generate-stoch` into point sources.

    Each plane takes the rupture velocity of its `source`. A plane without one, from an
    SRF or an older stoch file, could be any of them, so it takes the value every source
    shares.

    Parameters
    ----------
    stoch_ffp : Path
        Path to the slip model.
    rupture_velocities : dict[str, RuptureVelocity]
        Each source's rupture velocity, by name.
    sigma : float
        The scatter on the rupture velocity, from the `hf` section.
    rng : np.random.Generator
        Draws the scatter, once for the whole event.

    Returns
    -------
    hf_simulation.Sources
        One source for each subfault of every plane.

    Raises
    ------
    ValueError
        If a plane names no source and the sources' rupture velocities differ, or the
        file holds slip but no moment.
    """
    dx, dy, planes = read_stoch(stoch_ffp)
    if any("moment" not in plane for plane in planes):
        raise ValueError(
            f"{stoch_ffp} has no subfault moments, so an older generate-stoch wrote it. "
            "Regenerate it with generate-stoch."
        )
    # The deep weak zone starts below the deepest hypocentre of any plane.
    hypocentre_depth = max(
        plane.attrs["dtop"]
        + plane.attrs["dhypo"] * np.sin(np.radians(plane.attrs["dip"]))
        for plane in planes
    )

    def plane_sources(plane: xr.Dataset) -> hf_simulation.Sources:
        plane = plane.transpose("dip", "strike")
        strike, dip = plane.attrs["strike"], plane.attrs["dip"]
        centres = hf_simulation.plane_centres(
            plane.attrs["longitude"],
            plane.attrs["latitude"],
            strike_deg=strike,
            dip_deg=dip,
            top_depth_km=plane.attrs["dtop"],
            cell_length_km=dx,
            cell_width_km=dy,
            shape=(plane.sizes["dip"], plane.sizes["strike"]),
        )
        longitude, latitude, depth = (centre.ravel() for centre in centres)
        rupture_velocity = (
            rupture_velocities[plane.attrs["source"]]
            if "source" in plane.attrs
            else realisations.agreed(rupture_velocities)
        )
        return hf_simulation.Sources(
            longitude_deg=longitude,
            latitude_deg=latitude,
            depth_km=depth,
            area_km2=np.array(dx * dy),
            strike_deg=strike,
            dip_deg=dip,
            rake_deg=plane.attrs["rake"],
            moment_n_m=plane["moment"].values.ravel(),
            rupture_time_s=plane["rupture_time"].values.ravel(),
            rupture_speed_fraction=hf_simulation.scatter_rupture_speed(
                hf_simulation.rupture_speed_fraction(
                    depth,
                    hypocentre_depth,
                    fraction=rupture_velocity.rvfrac,
                    shallow=rupture_velocity.rvfrac_shal,
                    deep=rupture_velocity.rvfrac_deep,
                ),
                rng=rng,
                sigma=sigma,
            ),
            stress_drop_bars=plane["stress_drop"].values.ravel(),
        )

    return hf_simulation.concatenate([plane_sources(plane) for plane in planes])


def _build_layers(velocity_model: HFVelocityModel1D) -> hf_simulation.Layers:
    """Convert the realisation's 1D velocity model into the simulation's."""
    model = velocity_model.model
    # The half-space is the first layer at the Moho speed, or the last.
    moho = np.flatnonzero(model["Vs"] >= velocity_model.vs_moho)
    if len(moho):
        model = model.iloc[: moho[0] + 1]
    return hf_simulation.Layers(
        thickness_km=model["thickness"].to_numpy(np.float64),
        vs_km_s=model["Vs"].to_numpy(np.float64),
        density_g_cm3=model["rho"].to_numpy(np.float64),
        qs=model["Qs"].to_numpy(np.float64),
    )


_open_medium = functools.cache(nzcvm_medium.open_medium)
"""Open a medium once in each worker, and not for every chunk."""


def _simulate_chunk(
    station_chunk: xr.Dataset,
    time: np.ndarray,
    simulate: Callable[..., np.ndarray],
    medium: hf_simulation.Medium | Path,
) -> xr.DataArray:
    """Simulate one dask block's worth of stations, in a worker.

    `simulate` is `hf_simulation.simulate` less the medium and the arguments that vary by
    station. A `Path` is the directory of a medium too large to send with each chunk.
    """
    if isinstance(medium, Path):
        medium = _open_medium(medium)
    waveform = np.empty(
        (len(hf_simulation.COMPONENTS), station_chunk.sizes["station"], len(time)),
        np.float32,
    )
    # In the order `Station` takes them, then the seed.
    columns = ["longitude", "latitude", "kappa_s", "q_frequency_exponent", "seed"]
    rows = zip(*(station_chunk[name].values for name in columns), strict=True)
    # One BLAS thread, or the workers compete for the cores. Set here and not when a worker
    # starts, because the limit only reaches libraries that are already loaded.
    with threadpoolctl.threadpool_limits(limits=1, user_api="blas"):
        for i, (*site, seed) in enumerate(rows):
            waveform[:, i] = simulate(
                medium=medium,
                station=hf_simulation.Station(*site),
                rng=np.random.default_rng(seed),
            )
    # `hf_simulation` already uses the workflow's component labels, but orders them
    # 090, 000, ver; waveform files store them in `Component` order.
    return xr.DataArray(
        waveform,
        dims=["component", "station", "time"],
        coords={
            "component": list(hf_simulation.COMPONENTS),
            "station": station_chunk["station"].values,
            "time": time,
        },
    ).sel(component=list(Component))


@cli.from_docstring(app)
@log_utils.log_call()
def run_hf(
    realisation_ffp: Annotated[Path, typer.Argument()],
    stoch_ffp: Annotated[Path, typer.Argument(exists=True)],
    sites_ffp: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    out_file: Annotated[Path, typer.Argument()],
    velocity_model: Annotated[
        VelocityModel, typer.Option("--velocity-model")
    ] = VelocityModel.ONE_D,
    grid_step_km: Annotated[float, typer.Option(min=0.05)] = nzcvm_medium.STEP_KM,
) -> None:
    """Run the HF simulation and write the HF output file.

    Parameters
    ----------
    realisation_ffp : Path
        Path to the JSON file containing realisation data.
    stoch_ffp : Path
        Path to the stoch slip model written by `generate-stoch`.
    sites_ffp : Path
        Path to the site table of the stations to simulate (see `workflow.sites`).
    out_file : Path
        Filepath where the HF output will be saved.
    velocity_model : VelocityModel
        Which velocity model to trace the rays through: the realisation's 1D model (the
        default) or NZCVM. The HF constants are calibrated with the 1D model, and NZCVM
        attenuates distant stations too little with them.
    grid_step_km : float
        Distance between the columns of the grid that NZCVM is sampled onto (km). Unused
        with the 1D model. Half the distance takes four times the space.
        The grid is in a temporary directory while the simulation runs, so `$TMPDIR` needs
        room for it.
    """
    metadata = RealisationMetadata.read_from_realisation(realisation_ffp)
    seeds = Seeds.read_from_realisation_or_random(realisation_ffp)
    domain_parameters = DomainParameters.read_from_realisation(realisation_ffp)
    hf_config = HFConfig.read_from_realisation_or_defaults(
        realisation_ffp, metadata.defaults_version
    )
    rupture_velocity = RuptureVelocity.read_from_realisation_or_defaults(
        realisation_ffp, metadata.defaults_version
    )

    # Plain float64, as xarray cannot hold pandas' nullable extension dtypes.
    stations = sites.read_sites(sites_ffp)[
        ["latitude", "longitude", "kappa_s", "q_frequency_exponent"]
    ].astype(np.float64)

    num_workers = utils.get_available_cores()
    logger = log_utils.get_logger(__name__)
    stations["seed"] = hf_simulation.station_seeds(
        seeds.hf_seed, stations.index.to_list()
    )
    stations = stations.sort_values("seed")

    sources = list(
        SourceConfig.read_from_realisation(realisation_ffp).source_geometries
    )
    config = _event_config(hf_config, sources)
    dt = config.dt
    rupture = _build_sources(
        stoch_ffp,
        rupture_velocity.for_sources(sources),
        config.source["rupture_velocity"]["sigma"],
        # No station's stream: theirs come from hashes of this seed and their names.
        np.random.default_rng(seeds.hf_seed),
    )
    with tempfile.TemporaryDirectory(prefix="hf-sim-") as scratch:
        # `vref` is the Vs30 the HF waveforms are simulated at, which bb-sim amplifies from.
        medium: hf_simulation.Medium | Path
        if velocity_model is VelocityModel.NZCVM:
            medium = Path(scratch)
            grid = nzcvm_medium.sample_medium(
                medium,
                NZCVMSettings.read_from_realisation_or_defaults(
                    realisation_ffp, metadata.defaults_version
                ),
                domain_parameters.crs,
                rupture,
                stations["longitude"].to_numpy(),
                stations["latitude"].to_numpy(),
                step_km=grid_step_km,
                num_threads=num_workers,
            )
            logger.info(
                "sampled NZCVM",
                grid_shape=grid.slowness_s_km.shape,
                gigabytes=round(3 * grid.slowness_s_km.nbytes / 1e9, 2),
            )
            stations["vref"] = [
                grid.columns[place].vs30
                for place in zip(stations["longitude"], stations["latitude"])
            ]
        else:
            velocity_model_1d = HFVelocityModel1D.read_from_realisation_or_defaults(
                realisation_ffp, metadata.defaults_version
            )
            medium = _build_layers(velocity_model_1d)
            stations["vref"] = velocity_model_1d.vs30
        simulate = functools.partial(
            hf_simulation.simulate,
            sources=rupture,
            path_duration=PATH_DURATIONS[config.path["path_duration_model"]],
            duration_s=domain_parameters.duration,
            dt_s=dt,
            c0=config.source["corner_frequency_constant"],
            c_alpha=config.source["corner_frequency_alpha"],
        )
        # As `simulate` counts its samples.
        nt = round(domain_parameters.duration / dt)
        # The record starts at the origin time. This was a configurable `t_sec` that every
        # realisation set to zero.
        time = time_axis(np.arange(nt) * dt, metadata.event_time)

        memory_chunk = TARGET_CHUNK_BYTES // (
            len(Component) * nt * np.float32().itemsize
        )
        chunk_size = max(1, min(memory_chunk, -(-len(stations) // (4 * num_workers))))
        logger.info(
            "concurrency settings",
            num_workers=num_workers,
            memory_bound_stations=memory_chunk,
            chunk_size=chunk_size,
        )
        with (
            # The simulation holds the GIL much of the time, so each dask thread hands its
            # chunk to a process.
            ProcessPoolExecutor(
                num_workers,
                mp_context=multiprocessing.get_context("forkserver"),
            ) as pool,
            dask.config.set(scheduler="threads", num_workers=num_workers),
            TqdmCallback(desc="Station chunks"),
        ):
            template = xr.DataArray(
                da.empty(
                    (len(Component), len(stations), nt),
                    dtype=np.float32,
                    chunks=(len(Component), chunk_size, nt),
                ),
                dims=["component", "station", "time"],
                coords={
                    "component": list(Component),
                    "station": stations.index,
                    "time": time,
                },
            )

            station_inputs = stations.to_xarray().chunk({"station": chunk_size})
            waveform = station_inputs.map_blocks(
                lambda chunk: pool.submit(
                    _simulate_chunk, chunk, time, simulate, medium
                ).result(),
                template=template,
            ).rename("waveform")

            dataset = xr.merge(
                [
                    waveform,
                    station_inputs[
                        [
                            "latitude",
                            "longitude",
                            "seed",
                            "vref",
                            "kappa_s",
                            "q_frequency_exponent",
                        ]
                    ],
                ]
            )
            dataset.attrs = {
                "start_sec": 0.0,
                "dt": dt,
                "nt": nt,
                "units": "cm/s^2",
            }
            dataset.to_netcdf(out_file, engine="h5netcdf")
    realisations.append_log_entry(realisation_ffp)
