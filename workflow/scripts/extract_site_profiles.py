"""Site Velocity Profiles.

Description
-----------
Extract the 1D velocity profile under every station from NZCVM, with the layers (clamps
included) that the realisation's simulation velocity model is built from. NZCVM is
queried directly, not through a simulator's gridded model, so the profiles don't depend
on the simulator, and differ a little from what it reads off its grid.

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
   half-way to its neighbours, with the clamps applied to that average. So the samples
   are the layers of a 1D model with interfaces at the midpoints between depths: at
   resolution `dz` the first layer is `dz / 2` thick, the rest are `dz` thick, and the
   last sample is the half-space.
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

import typer
import xarray as xr
from nzcvm.config.grids.borehole import BoreholeGridConfig
from nzcvm.config.grids.model import Projection
from nzcvm.grids.borehole import GRID_NAME, sites_from_frame
from nzcvm.grids.builder import build_grids_from_config
from nzcvm.layers.pipeline import build_pipeline

from qcore import cli
from workflow import log_utils, realisations, sites, velocity_model
from workflow.realisations import DomainParameters, NZCVMSettings, RealisationMetadata

app = typer.Typer()


@cli.from_docstring(app)
@log_utils.log_call()
def extract_site_profiles(
    realisation_ffp: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    sites_ffp: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    output_ffp: Annotated[Path, typer.Argument(dir_okay=False)],
    depth: float = 5000.0,
    resolution: float = 100.0,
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
        The default is below the base of NZCVM's deepest basins.
    resolution : float
        Spacing of the samples (m). The default is the surface grid spacing of a 1 Hz
        simulation: a finer profile resolves layers the simulation did not.
    """
    metadata = RealisationMetadata.read_from_realisation(realisation_ffp)
    domain = DomainParameters.read_from_realisation(realisation_ffp).domain
    settings = NZCVMSettings.read_from_realisation_or_defaults(
        realisation_ffp, metadata.defaults_version
    )
    stations = sites.read_sites(sites_ffp)[["latitude", "longitude"]].astype(float)

    grids = build_grids_from_config(
        BoreholeGridConfig(
            surface=settings.surface,
            sites=sites_from_frame(stations),
            depth=depth,
            resolution_z=resolution,
            projection=Projection(crs=domain.crs),
        )
    )
    # The profiles are small next to the velocity models, so query them in one go.
    grid = grids[GRID_NAME].compute()
    pipeline = build_pipeline(grid.geometry, velocity_model.layers(settings))
    qualities = pipeline(grid).squeeze("j")

    dims = ("station", "depth")
    profiles = xr.Dataset(
        {
            "vs": (dims, qualities["vs"].to_numpy(), {"units": "m/s"}),
            "rho": (dims, qualities["rho"].to_numpy(), {"units": "kg/m^3"}),
        },
        coords={
            "station": stations.index,
            "depth": ("depth", grid["nominal_depth"].to_numpy(), {"units": "m"}),
            "latitude": ("station", stations["latitude"]),
            "longitude": ("station", stations["longitude"]),
        },
    )
    profiles.to_netcdf(output_ffp, engine="h5netcdf")
    realisations.append_log_entry(realisation_ffp)
