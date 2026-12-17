#!/usr/bin/env python3
"""Realisation Gen.

Description
-----------
Construct a realisation from an NSHM 2022 fault rupture (`nshm-rupture`), an NSHM 2022 distributed seismicity (DS) rupture (`nshm-ds`) or a centroid moment tensor (CMT) solution (`gcmt`).

`nshm-rupture` builds a realisation from a rupture in the [NSHM 2022](https://nshm.gns.cri.nz/RuptureMap). The realisation has the definition of all the faults in the rupture, a rupture propagation plan (how the rupture jumps between faults, and where), the estimated rupture magnitude and its apportionment to the involved faults, and the rakes.

`nshm-ds` builds a realisation from a DS rupture. A DS rupture is a magnitude, a nodal plane (strike, dip, rake) and a hypocentre depth at a DS source location. The command builds one finite-fault plane centred on the location and the hypocentre depth. It sizes the plane from the magnitude with the standard workflow scaling relations (Leonard 2014 for crustal, Contreras interface 2017 for hikurangi and puysegur, Contreras slab 2020 for slab). It does not use the NSHM backbone relation. The hypocentre is at the plane centre. A plane that reaches above the surface is shifted down, so the hypocentre then moves down with the plane. If the plane bottom is below the lower seismogenic depth of the DS source, the command warns and keeps the plane.

`gcmt` builds a realisation from a CMT solution. It fetches the solution from a catalogue chosen with `--catalogue`: the GeoNet CMT solutions catalogue (the default, New Zealand only, or a user-supplied CSV via `--solution-origin`) or the USGS ComCat event API (global, the event's preferred moment tensor). It then selects the most likely nodal plane, classifies the tectonic type for the empirical ground motion models, and generates a rupture geometry using the magnitude scaling relations in `source_modelling.magnitude_scaling`. The nodal plane and the tectonic type come from the `source_modelling.focal_mechanism` classifier of the realisation's region, or of the `global` region (the GEM Global Active Faults Database) where source_modelling has no data for the region.

Inputs
------
`nshm-rupture`:

1. A copy of the [NSHM 2022 database](https://github.com/ucgmsim/NSHM2022DB/releases/tag/v2026.12.3) (`nshmdb.zip` from release v2026.12.3 or later, unzipped). The database must have the schema version that the installed `nshmdb` reads. A database from an earlier release does not load.
2. The `fault_rupture_id` of the rupture to simulate. It is `component_id * 1000000 + Rupture Index`, where the component ids are crustal 1, hikurangi 2 and puysegur 3. For example, the crustal rupture with Rupture Index 71072 in the [rupture explorer](https://nshm.gns.cri.nz/RuptureMap) has `fault_rupture_id` 1071072. Alternatively, you can use the visualisation tools to find one.
3. The version of the [scientific defaults](https://github.com/ucgmsim/workflow/blob/pegasus/workflow/default_parameters/README.md#L1) to use. If you don't know what version to use, choose the latest version. Versions are specified as `YY.M.D.R`, where `R` is the resolution of the simulation (1 = 100m). For example `24.2.2.1`. The special `develop` version is for testing workflow iterations and not to be used for accurate scientific simulation.

`nshm-ds`:

1. A copy of the NSHM 2022 database, as for `nshm-rupture`.
2. The `ds_rupture_id` of the DS rupture. It is `ds_source_id * 100000 + round(magnitude * 100) * 100 + plane_rank * 10 + depth_rank`. Use `NSHMDB.ds_ruptures` to find one.
3. The version of the scientific defaults to use, as for `nshm-rupture`.

`gcmt`:

1. event_id: The event ID in the catalogue, such as `2016p858000` (GeoNet) or `us20003k7a` (USGS).
2. defaults_version: Scientific defaults to use (determines simulation resolution among many other things).
3. realisation_ffp: Path to output realisation.
4. source_type: The type of source to generate (finite fault or point source).

Outputs
-------
`nshm-rupture` writes a realisation file in EPSG:2193 (NZTM2000), the CRS of the NSHM 2022, with the tag `nshm` and the region `nz`. It contains:

1. The definition of all the faults in the the rupture,
2. A rupture propagation plan (i.e. how the rupture jumps between faults, and where),
3. The estimated rupture magnitude and apportionment to the involved faults.
4. The definition of the rakes.

`nshm-ds` writes a realisation file in EPSG:2193 (NZTM2000), region `nz`, with the tag `nshm-ds`. It has the source plane, the rupture propagation plan (the hypocentre), the magnitude and the rake. The tectonic type follows the component: crustal is crustal, hikurangi and puysegur are interface, and slab is slab. A plane that reaches too far outside the area of EPSG:2193 raises an error. All DS source locations are inside the allowed area, so only a large plane far to the east can fail.

`gcmt` writes a realisation file containing source configurations, rupture propagation configurations, and metadata. The realisation is in the CRS given by `--crs`, EPSG:2193 (NZTM2000) by default; an event outside New Zealand needs a CRS that covers it, such as its UTM zone. Its region is `--region`, `nz` by default; an event outside New Zealand needs another, such as `global`.

Environment
-----------
Can be run in the cybershake container. Can also be run from your own computer using the `realisation-gen` command which is installed after running `pip install ucgmsim-workflow@git+https://github.com/ucgmsim/workflow`.

Usage
-----
`realisation-gen nshm-rupture [OPTIONS] NSHM_DB_FILE FAULT_RUPTURE_ID REALISATION_FFP DEFAULTS_VERSION`

`realisation-gen nshm-ds [OPTIONS] NSHM_DB_FILE DS_RUPTURE_ID REALISATION_FFP DEFAULTS_VERSION`

`realisation-gen gcmt [OPTIONS] EVENT_ID DEFAULTS_VERSION REALISATION_FFP SOURCE_TYPE`

For More Help
-------------
See the output of `realisation-gen --help`, and `realisation-gen nshm-rupture --help`, `realisation-gen nshm-ds --help` and `realisation-gen gcmt --help`.
"""

from pathlib import Path
from typing import Annotated

import pyproj
import typer

from nshmdb.read import NSHMDB
from qcore import cli
from source_modelling import focal_mechanism, magnitude_scaling
from workflow import crs as realisation_crs
from workflow import region as realisation_region
from workflow.defaults import DefaultsVersion
from workflow.log_utils import log_call
from workflow.realisation_gen import gcmt, nshm

app = typer.Typer()


@cli.from_docstring(app, name="nshm-rupture")
@log_call()
def nshm_rupture(
    nshmdb_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    fault_rupture_id: Annotated[int, typer.Argument()],
    realisation_ffp: Annotated[
        Path,
        typer.Argument(writable=True),
    ],
    defaults_version: Annotated[
        DefaultsVersion,
        typer.Argument(),
    ],
    initial_fault: Annotated[
        str | None,
        typer.Option(),
    ] = None,
    strategy: Annotated[
        nshm.SamplingStrategy,
        typer.Option(),
    ] = nshm.SamplingStrategy.random,
    magnitude_strategy: Annotated[
        nshm.SamplingStrategy, typer.Option()
    ] = nshm.SamplingStrategy.random,
    jump_cutoff: Annotated[
        float,
        typer.Option(min=0),
    ] = 15,
    shypo: Annotated[
        float | None,
        typer.Option(
            min=0,
            max=1,
        ),
    ] = None,
    dhypo: Annotated[
        float | None,
        typer.Option(
            min=0,
            max=1,
        ),
    ] = None,
    lat_hypo: Annotated[
        float | None,
        typer.Option(
            min=-90,
            max=90,
        ),
    ] = None,
    lon_hypo: Annotated[
        float | None,
        typer.Option(
            min=-180,
            max=180,
        ),
    ] = None,
    separation_distance: Annotated[float, typer.Option()] = 5.0,
    dip_delta: Annotated[float, typer.Option()] = 30.0,
    min_connected_depth: Annotated[float, typer.Option()] = 5.0,
) -> None:
    """Generate a realisation stub from a fault rupture in the NSHM 2022 database.

    This command opens the NSHM database, retrieves
    the faults and fault information for the given rupture ID, estimates the
    most likely rupture propagation, and creates configurations and metadata
    for the realisation. The resulting realisation is then written to the
    specified file path.

    Parameters
    ----------
    nshmdb_path : Path
        Path to NSHMDB.
    fault_rupture_id : int
        The NSHMDB ``fault_rupture_id`` of the rupture to generate the
        realisation stub for. It is ``component_id * 1000000`` plus the
        Rupture Index from the NSHM Rupture Explorer, so it is unique across
        components.
    realisation_ffp : Path
        Location to write out the realisation.
    defaults_version : DefaultsVersion
        Scientific default parameters version to use.
    initial_fault : str, optional
        The name of the fault to use as the initial fault for rupture
        propagation. If not specified, the initial fault will be drawn
        in proportion to its area.
    strategy : SamplingStrategy, optional
        The strategy to use when sampling rupture propagation. "maximising" will
        choose the maximally likely rupture propagation tree. "random" will
        choose a random rupture propagation tree.
    magnitude_strategy : SamplingStrategy, optional
        The strategy to use when sampling total rupture magnitude. "maximising"
        will choose the median rupture magnitude. Otherwise, sample from the magnitude
        distribution for the total rupture area.
    jump_cutoff : float, optional
        The maximum jump distance between faults in km.
    shypo : float, optional
        The initial hypocentre strike coordinate (0 - 1). If not supplied, draw
        shypo from a truncated normal distribution.
    dhypo : float, optional
        The initial hypocentre down-dip coordinate (0 - 1). If not supplied, draw
        dhypo from a weibull distribution. May be combined with lat_hypo and
        lon_hypo, where it is required to place the hypocentre on a vertical
        fault (and ignored on dipping faults).
    lat_hypo : float, optional
        The initial hypocentre latitude (degrees). Will cause an error
        if latitude and longitude are both not supplied, or specify a
        point not on the rupture geometry. Incompatible with shypo and initial fault.
    lon_hypo : float, optional
        The initial hypocentre longitude (degrees). Will cause an error
        if latitude and longitude are both not supplied, or specify a
        point not on the rupture geometry. Incompatible with shypo and initial fault.
    separation_distance : float, optional
        The maximum distance between faults to consider them connected in km.
        Defaults to 5 km.
    dip_delta : float, optional
        The maximum difference in dip angle between connected faults in degrees.
        Defaults to 30 degrees.
    min_connected_depth : float, optional
        The depth to measure the fault distance. Defaults to 5km.
    """
    with NSHMDB(nshmdb_path) as db:
        try:
            nshm.write_fault_rupture_realisation(
                db,
                fault_rupture_id,
                realisation_ffp,
                defaults_version,
                initial_fault=initial_fault,
                strategy=strategy,
                magnitude_strategy=magnitude_strategy,
                jump_cutoff=jump_cutoff,
                shypo=shypo,
                dhypo=dhypo,
                lat_hypo=lat_hypo,
                lon_hypo=lon_hypo,
                separation_distance=separation_distance,
                dip_delta=dip_delta,
                min_connected_depth=min_connected_depth,
            )
        except KeyError as error:
            print(f"{error.args[0]} in {nshmdb_path}.")
            raise typer.Exit(code=1) from None
        except ValueError as error:
            print(error)
            raise typer.Exit(code=1) from None


@cli.from_docstring(app, name="nshm-ds")
@log_call()
def nshm_ds(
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
            nshm.write_ds_rupture_realisation(
                db, ds_rupture_id, realisation_ffp, defaults_version
            )
        except KeyError as error:
            print(f"{error.args[0]} in {nshmdb_path}.")
            raise typer.Exit(code=1) from None


@cli.from_docstring(app, name="gcmt")
def gcmt_realisation(
    event_id: Annotated[str, typer.Argument()],
    defaults_version: Annotated[DefaultsVersion, typer.Argument()],
    realisation_ffp: Annotated[Path, typer.Argument(writable=True, dir_okay=False)],
    source_type: Annotated[gcmt.SourceType, typer.Argument()],
    hypocentre_strategy: Annotated[
        gcmt.SamplingStrategy, typer.Option()
    ] = gcmt.SamplingStrategy.CENTROID,
    shypo: Annotated[float | None, typer.Option(min=0, max=1)] = None,
    dhypo: Annotated[float | None, typer.Option(min=0, max=1)] = None,
    lat_hypo: Annotated[
        float | None,
        typer.Option(min=-90, max=90),
    ] = None,
    lon_hypo: Annotated[
        float | None,
        typer.Option(min=-180, max=180),
    ] = None,
    scaling_relation: Annotated[
        magnitude_scaling.ScalingRelation | None, typer.Option(case_sensitive=False)
    ] = None,
    nodal_plane: Annotated[
        gcmt.NodalPlaneChoice, typer.Option()
    ] = gcmt.NodalPlaneChoice.MOST_LIKELY,
    tectonic_type: Annotated[
        focal_mechanism.TectonicType | None, typer.Option()
    ] = None,
    catalogue: Annotated[gcmt.Catalogue, typer.Option()] = gcmt.Catalogue.GEONET,
    solution_origin: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ] = None,
    crs: Annotated[
        pyproj.CRS, typer.Option(parser=realisation_crs.parse_crs)
    ] = realisation_crs.DEFAULT_CRS,
    region: Annotated[
        str, typer.Option(parser=realisation_region.check_region)
    ] = realisation_region.DEFAULT_REGION,
) -> None:
    """Generate a realisation from a CMT solution.

    Parameters
    ----------
    event_id : str
        The event ID in the catalogue, such as ``2016p858000`` (GeoNet) or
        ``us20003k7a`` (USGS).
    defaults_version : DefaultsVersion
        Scientific defaults to use (determines simulation resolution among many other things).
    realisation_ffp : Path
        Path to output realisation.
    source_type : SourceType
        The type of source to generate. FINITE_FAULT creates a finite fault plane,
        POINT_SOURCE creates a point source approximation.
    hypocentre_strategy : SamplingStrategy
        Sampling strategy for the hypocentre strike and dip coordinates.
    shypo : float, optional
        The initial hypocentre strike coordinate (0 - 1). Must be given with dhypo. Distribution is truncated normal with mean 0.5 and standard deviation 0.25.
    dhypo : float, optional
        The initial hypocentre down-dip coordinate (0 - 1). Must be given with shypo. Distribution is truncated Weibull.
    lat_hypo : float, optional
        The latitude coordinate of the hypocentre. Must be given with lon_hypo. Conflicts with shypo and dhypo.
    lon_hypo : float, optional
        The longitude coordinate of the hypocentre. Must be given with lat_hypo. Conflicts with shypo and dhypo.
    scaling_relation : magnitude_scaling.ScalingRelation, optional
        The magnitude scaling relation from source modelling to use.
        Defaults to the tectonic type's in `SCALING_RELATIONS`.
    nodal_plane : NodalPlaneChoice
        The nodal plane to use. Most likely will use the region's fault model to
        choose a nodal plane that agrees with the tectonic fabric.
        Defaults to `MOST_LIKELY`.
    tectonic_type : focal_mechanism.TectonicType | None
        The tectonic type used to select the empirical ground motion models,
        the scaling relation and the source's own defaults.
        If not provided, it is classified from the solution by the region's
        classifier (see `source_modelling.focal_mechanism`).
    catalogue : Catalogue
        The catalogue to read the solution from: ``geonet`` (the default) or
        ``usgs``, the preferred moment tensor of the USGS event.
    solution_origin : Path | None
        If provided, use a supplied CSV of CMT solutions to lookup geometry.
        Must follow the format of the Geonet CMT solutions file. Only with the
        ``geonet`` catalogue.
    crs : pyproj.CRS
        The projected CRS the realisation is in (an authority code such as
        ``EPSG:32719``, a PROJ string or WKT). Defaults to EPSG:2193 (NZTM2000),
        for New Zealand. It must cover the source without distorting lengths
        by more than 1%; the error names a UTM zone that does.
    region : str
        The region of the realisation, a `region_geo` key: ``nz`` (New
        Zealand, the default), ``global`` (a coarse coastline for anywhere
        else) or a region registered with `region_geo.register_region`. Its
        land mask bounds the domain and its back-arc polygon locates back-arc
        stations. The nodal plane and the tectonic type come from the
        `source_modelling` classifier of the same region, or of its ``global``
        region (the GEM Global Active Faults Database) for a region that
        `source_modelling` has no data for.
    """
    try:
        gcmt.write_gcmt_realisation(
            event_id,
            defaults_version,
            realisation_ffp,
            source_type,
            hypocentre_strategy=hypocentre_strategy,
            shypo=shypo,
            dhypo=dhypo,
            lat_hypo=lat_hypo,
            lon_hypo=lon_hypo,
            scaling_relation=scaling_relation,
            nodal_plane=nodal_plane,
            tectonic_type=tectonic_type,
            catalogue=catalogue,
            solution_origin=solution_origin,
            crs=crs,
            region=region,
        )
    except gcmt.CatalogueEventError as error:
        raise typer.BadParameter(str(error), param_hint="EVENT_ID") from error
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
