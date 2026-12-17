"""Site Velocity Profiles.

Description
-----------
Extract the 1D velocity profile under every station from NZCVM, with the layers (clamps
included) that the realisation's simulation velocity model is built from. NZCVM is
queried directly, not through a simulator's gridded model, so the profiles are the same
for SW4 and EMOD3D. They differ a little from what either simulator reads, which is
interpolated between grid points.

Inputs
------
1. A realisation with domain parameters and, optionally, an `nzcvm` section.
2. The site table of the stations (`stations.parquet`, see `workflow.sites`).

Outputs
-------
1. An HDF5 (xarray) file, with stations in the order of the site table:

   - `vs (station, depth)`: shear-wave velocity (m/s).
   - `rho (station, depth)`: density (kg/m^3).
   - `depth (depth)`: depth below the topography (m, positive down), from 0 in steps of
     the resolution.
   - `latitude (station)`, `longitude (station)`: the station's location.

   Each sample is the Backus average of NZCVM over the depths nearest to it, which run
   half-way to its neighbours. So the samples are the layers of a 1D model with
   interfaces at the midpoints between depths: at resolution `dz` the first layer is
   `dz / 2` thick, the rest are `dz` thick, and the last sample is the half-space.
   (Samples are point values if the realisation's `nzcvm` layers have no `backus` layer.)

Environment
-----------
Can be run in the cybershake container. Can also be run from your own computer using the
`extract-site-profiles` command after
`pip install workflow@git+https://github.com/ucgmsim/workflow`.

Usage
-----
`extract-site-profiles [OPTIONS] REALISATION_FFP SITES_FFP OUTPUT_FFP`

For More Help
-------------
See the output of `extract-site-profiles --help`.
"""

from pathlib import Path
from typing import Annotated

import dask
import typer
from nzcvm.config import VelocityModelConfig
from nzcvm.config.grids.borehole import BoreholeGridConfig
from nzcvm.config.grids.model import Projection
from nzcvm.grids.borehole import GRID_NAME, sites_from_frame
from nzcvm.layers.pipeline import build_pipeline, execute_model_pipeline
from nzcvm.velocity_model import VelocityModel

from qcore import cli
from workflow import log_utils, realisations, sites, utils, velocity_model
from workflow.realisations import DomainParameters, NZCVMSettings, RealisationMetadata

app = typer.Typer()


@cli.from_docstring(app)
@log_utils.log_call()
def extract_site_profiles(
    realisation_ffp: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    sites_ffp: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    output_ffp: Annotated[Path, typer.Argument(dir_okay=False)],
    depth: Annotated[float, typer.Option()] = 5000.0,
    resolution: Annotated[float, typer.Option()] = 100.0,
) -> None:
    """Extract the velocity profile under every station from NZCVM.

    Parameters
    ----------
    realisation_ffp : Path
        Path to the realisation.
    sites_ffp : Path
        Path to the site table of the stations (see `workflow.sites`).
    output_ffp : Path
        Path to write the profiles to (HDF5).
    depth : float
        Depth of the deepest sample (m), rounded up to a multiple of the resolution.
    resolution : float
        Spacing of the samples (m). The default is the surface grid spacing of a 1 Hz
        simulation: a finer profile resolves layers the simulation did not.
    """
    metadata = RealisationMetadata.read_from_realisation(realisation_ffp)
    domain = DomainParameters.read_from_realisation(realisation_ffp).domain
    settings = NZCVMSettings.read_from_realisation_or_defaults(
        realisation_ffp, metadata.defaults_version
    )
    stations = sites.read_sites(sites_ffp)[["latitude", "longitude"]]

    config = VelocityModelConfig(
        grid=BoreholeGridConfig(
            surface=settings.surface,
            sites=sites_from_frame(stations),
            depth=depth,
            resolution_z=resolution,
            chunks=settings.chunks,
            projection=Projection(crs=domain.crs),
        ),
        layers=velocity_model.layers(settings),
    )
    model = VelocityModel.from_config(config)
    model = execute_model_pipeline(model, build_pipeline(model.geometry, config.layers))
    qualities = model.qualities[GRID_NAME]

    profiles = (
        qualities[["vs", "rho"]]
        .squeeze("j", drop=True)
        .swap_dims(k="nominal_depth")
        .drop_vars("k")
        .rename(i="station", nominal_depth="depth")
        .assign_coords(
            station=stations.index,
            latitude=("station", stations["latitude"].to_numpy(float)),
            longitude=("station", stations["longitude"].to_numpy(float)),
        )
    )
    profiles["vs"].attrs["units"] = "m/s"
    profiles["rho"].attrs["units"] = "kg/m^3"
    profiles["depth"].attrs["units"] = "m"

    with dask.config.set(scheduler="threads", num_workers=utils.get_available_cores()):
        profiles.to_netcdf(output_ffp, engine="h5netcdf")
    realisations.append_log_entry(realisation_ffp)
