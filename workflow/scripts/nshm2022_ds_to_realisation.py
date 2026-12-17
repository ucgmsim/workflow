#!/usr/bin/env python3
"""NSHM DS To Realisation.

Description
-----------
Construct a realisation from a distributed seismicity (DS) rupture in the NSHM 2022 database.

A DS rupture is a magnitude, a nodal plane (strike, dip, rake) and a hypocentre depth at a DS source location. The script builds one finite-fault plane centred on the location and the hypocentre depth. It sizes the plane from the magnitude with the standard workflow scaling relations (Leonard 2014 for crustal, Contreras interface 2017 for hikurangi and puysegur, Contreras slab 2020 for slab). It does not use the NSHM backbone relation.

The hypocentre is at the plane centre. A plane that reaches above the surface is shifted down, so the hypocentre then moves down with the plane. If the plane bottom is below the lower seismogenic depth of the DS source, the script warns and keeps the plane.

Inputs
------
1. A copy of the [NSHM 2022 database](https://github.com/ucgmsim/NSHM2022DB/releases/tag/v2026.12.3) (`nshmdb.zip` from release v2026.12.3 or later, unzipped).
2. The `ds_rupture_id` of the DS rupture. It is `ds_source_id * 100000 + round(magnitude * 100) * 100 + plane_rank * 10 + depth_rank`. Use `NSHMDB.ds_ruptures` to find one.
3. The version of the [scientific defaults](https://github.com/ucgmsim/workflow/blob/pegasus/workflow/default_parameters/README.md#L1) to use. If you don't know what version to use, choose the latest version.

Outputs
-------
A realisation file in EPSG:2193 (NZTM2000), region `nz`, with the tag `nshm-ds`. It has the source plane, the rupture propagation plan (the hypocentre), the magnitude and the rake. The tectonic type follows the component: crustal is crustal, hikurangi and puysegur are interface, and slab is slab. A plane that reaches too far outside the area of EPSG:2193 raises an error. All DS source locations are inside the allowed area, so only a large plane far to the east can fail.

Environment
-----------
Can be run in the cybershake container. Can also be run from your own computer using the `nshm2022-ds-to-realisation` command which is installed after running `pip install ucgmsim-workflow@git+https://github.com/ucgmsim/workflow`.

Usage
-----
`nshm2022-ds-to-realisation [OPTIONS] NSHM_DB_FILE DS_RUPTURE_ID REALISATION_FFP DEFAULTS_VERSION`

For More Help
-------------
See the output of `nshm2022-ds-to-realisation --help`.
"""

import warnings
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from nshmdb.read import NSHMDB
from qcore import cli
from source_modelling import focal_mechanism
from source_modelling.community_fault_model import NodalPlane
from source_modelling.moment import BoldM
from workflow import crs as realisation_crs
from workflow import single_source
from workflow.defaults import DefaultsVersion
from workflow.log_utils import log_call

app = typer.Typer()

TECTONIC_TYPES = {
    "crustal": focal_mechanism.TectonicType.CRUSTAL,
    "hikurangi": focal_mechanism.TectonicType.INTERFACE,
    "puysegur": focal_mechanism.TectonicType.INTERFACE,
    "slab": focal_mechanism.TectonicType.SLAB,
}
"""The tectonic type of each NSHM component."""


@cli.from_docstring(app)
@log_call()
def nshm2022_ds_to_realisation(
    nshmdb_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    ds_rupture_id: Annotated[int, typer.Argument()],
    realisation_ffp: Annotated[Path, typer.Argument(writable=True, dir_okay=False)],
    defaults_version: Annotated[DefaultsVersion, typer.Argument()],
) -> None:
    """Generate a realisation from a DS rupture in the NSHM 2022 database.

    The plane is centred on the DS source location at the hypocentre depth,
    and the hypocentre is at the plane centre. A plane above the surface is
    shifted down, which moves the hypocentre. A warning reports a plane whose
    bottom is below the lower seismogenic depth.

    Parameters
    ----------
    nshmdb_path : Path
        Path to NSHMDB.
    ds_rupture_id : int
        The NSHMDB ``ds_rupture_id`` of the DS rupture.
    realisation_ffp : Path
        Location to write out the realisation.
    defaults_version : DefaultsVersion
        Scientific default parameters version to use.
    """
    with NSHMDB(nshmdb_path) as db:
        try:
            rupture = db.ds_rupture(ds_rupture_id)
        except KeyError:
            print(f"No DS rupture with ds_rupture_id {ds_rupture_id} in {nshmdb_path}.")
            raise typer.Exit(code=1) from None

    source = single_source.write_single_source_realisation(
        realisation_ffp,
        name=f"DS rupture {ds_rupture_id}",
        tag="nshm-ds",
        # The NSHM 2022 is New Zealand's, whatever the default region.
        region="nz",
        defaults_version=defaults_version,
        crs=realisation_crs.DEFAULT_CRS,
        centroid=np.array([rupture.lat, rupture.lon, rupture.hypocentre_depth]),
        magnitude=BoldM(rupture.magnitude),
        nodal_plane=NodalPlane(rupture.strike, rupture.dip, rupture.rake),
        tectonic_type=TECTONIC_TYPES[rupture.component],
    )
    bottom_km = source.bounds[:, 2].max() / 1000
    if bottom_km > rupture.lower_seismogenic_depth:
        warnings.warn(
            f"The plane bottom ({bottom_km:.2f}km) is below the lower seismogenic depth"
            f" ({rupture.lower_seismogenic_depth:.2f}km). Keeping the plane."
        )
