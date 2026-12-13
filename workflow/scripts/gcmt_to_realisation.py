"""
Generate a realisation from a GCMT solution.

Description
-----------
This script generates a realisation from a GCMT solution by fetching the solution from the GeoNet CMT solutions catalogue (or a user-supplied CSV via `--solution-origin`), selecting the most likely nodal plane, classifying the tectonic type for the empirical ground motion models, and generating a rupture geometry using the magnitude scaling relations in `source_modelling.magnitude_scaling`.

Inputs
------
1. gcmt_event_id: The GCMT event ID to source the simulation for.
2. defaults_version: Scientific defaults to use (determines simulation resolution among many other things).
3. realisation_ffp: Path to output realisation.
4. source_type: The type of source to generate (finite fault or point source).

Outputs
-------
A realisation file containing source configurations, rupture propagation configurations, and metadata. The realisation is in the CRS given by `--crs`, EPSG:2193 (NZTM2000) by default; an event outside New Zealand needs a CRS that covers it, such as its UTM zone. Its region is `--region`, `nz` by default; an event outside New Zealand needs another, such as `global`.

Environment
-----------
Can be run in the cybershake container. Can also be run from your own computer using the `gcmt-to-realisation` command which is installed after running `pip install ucgmsim-workflow@git+https://github.com/ucgmsim/workflow`.

Usage
-----
`gcmt-to-realisation [OPTIONS] GCMT_EVENT_ID DEFAULTS_VERSION REALISATION_FFP SOURCE_TYPE`

For More Help
-------------
See the output of `gcmt-to-realisation --help`.
"""

import warnings
from enum import StrEnum, auto
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyproj
import typer

from gm_models.constants import TectType
from qcore import cli
from qcore.uncertainties import distributions
from source_modelling import focal_mechanism, magnitude_scaling, moment, sources
from source_modelling.community_fault_model import NodalPlane
from workflow import crs as realisation_crs
from workflow import defaults, realisations
from workflow import region as realisation_region
from workflow.defaults import DefaultsVersion
from workflow.realisations import (
    EmpiricalParameters,
    Magnitudes,
    Rakes,
    RealisationMetadata,
    RupturePropagationConfig,
    SourceConfig,
)

MOMENT_TENSOR_SOLUTION_URL = "https://raw.githubusercontent.com/GeoNet/data/main/moment-tensor/GeoNet_CMT_solutions.csv"
NAN_PUBLIC_ID = "9999999"
TECT_TYPES = {
    focal_mechanism.TectonicType.CRUSTAL: TectType.ACTIVE_SHALLOW,
    focal_mechanism.TectonicType.INTERFACE: TectType.SUBDUCTION_INTERFACE,
    focal_mechanism.TectonicType.SLAB: TectType.SUBDUCTION_SLAB,
}
"""The ground motion model tectonic type for each tectonic type."""
SCALING_RELATIONS = {
    focal_mechanism.TectonicType.CRUSTAL: magnitude_scaling.ScalingRelation.LEONARD2014,
    # Contreras (2022), from the group's subduction parameters summary (2026-04-09).
    focal_mechanism.TectonicType.INTERFACE: magnitude_scaling.ScalingRelation.CONTRERAS_INTERFACE2017,
    focal_mechanism.TectonicType.SLAB: magnitude_scaling.ScalingRelation.CONTRERAS_SLAB2020,
}
"""The default magnitude scaling relation for each tectonic type."""
app = typer.Typer()


class NodalPlaneChoice(StrEnum):
    """Nodal plane choice for GCMT solutions."""

    PLANE_1 = auto()
    """First nodal plane."""
    PLANE_2 = auto()
    """Second nodal plane."""
    MOST_LIKELY = auto()
    """The most likely nodal plane estimated from the community fault model (see `source_modelling.focal_mechanism`)."""


class SamplingStrategy(StrEnum):
    """Sampling strategy for hypocentre location."""

    AVERAGE = auto()
    """Average of the distribution."""
    RANDOM = auto()
    """Random sample from the distribution."""
    CENTROID = auto()
    """Use the solution centroid."""


class SourceType(StrEnum):
    """Source type for GCMT solutions."""

    FINITE_FAULT = "finite-fault"
    """Use a finite fault plane."""
    POINT_SOURCE = "point-source"
    """Use a point source approximation."""


@cli.from_docstring(app)
def gcmt_to_realisation(
    gcmt_event_id: Annotated[str, typer.Argument()],
    defaults_version: Annotated[DefaultsVersion, typer.Argument()],
    realisation_ffp: Annotated[Path, typer.Argument(writable=True, dir_okay=False)],
    source_type: Annotated[SourceType, typer.Argument()],
    hypocentre_strategy: Annotated[
        SamplingStrategy, typer.Option()
    ] = SamplingStrategy.CENTROID,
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
        NodalPlaneChoice, typer.Option()
    ] = NodalPlaneChoice.MOST_LIKELY,
    tectonic_type: Annotated[
        focal_mechanism.TectonicType | None, typer.Option()
    ] = None,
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
    """Generate a realisation from a GCMT solution.

    Parameters
    ----------
    gcmt_event_id : str
        The GCMT event ID to source the simulation for.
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
        The nodal plane to use. Most likely will use the community fault model to
        choose a nodal plane that agrees with the tectonic fabric.
        Defaults to `MOST_LIKELY`.
    tectonic_type : focal_mechanism.TectonicType | None
        The tectonic type used to select the empirical ground motion models,
        the scaling relation and the source's own defaults.
        If not provided, it is classified from the solution with the NZ NSHM
        2022 rule (see `source_modelling.focal_mechanism`).
    solution_origin : Path | None
        If provided, use a supplied CSV of CMT solutions to lookup geometry.
        Must follow the format of the Geonet CMT solutions file.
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
        stations.
    """
    if (shypo is not None or dhypo is not None) and (
        lat_hypo is not None or lon_hypo is not None
    ):
        raise typer.BadParameter(
            "The options shypo and dhypo are mutually exclusive with lat_hypo and lon_hypo."
        )
    if (shypo is None) != (dhypo is None):
        raise typer.BadParameter("The options shypo and dhypo must be given together.")
    if (lat_hypo is None) != (lon_hypo is None):
        raise typer.BadParameter(
            "The options lat_hypo and lon_hypo must be given together."
        )

    if solution_origin:
        gcmt_solutions = pd.read_csv(
            solution_origin, dtype={"PublicID": str}
        ).set_index("PublicID")
    else:
        gcmt_solutions = pd.read_csv(
            MOMENT_TENSOR_SOLUTION_URL, dtype={"PublicID": str}
        )

        gcmt_solutions = gcmt_solutions[
            gcmt_solutions["PublicID"] != NAN_PUBLIC_ID
        ].set_index("PublicID")

    if gcmt_event_id in gcmt_solutions.index:
        row = gcmt_solutions.loc[gcmt_event_id]
        latitude = float(row["Latitude"])  # ty: ignore[invalid-argument-type]
        longitude = float(gcmt_solutions.at[gcmt_event_id, "Longitude"])  # ty: ignore[invalid-argument-type]
        centroid_depth = float(gcmt_solutions.at[gcmt_event_id, "CD"])  # ty: ignore[invalid-argument-type]
        solution_moment = float(gcmt_solutions.at[gcmt_event_id, "Mo"])  # ty: ignore[invalid-argument-type]

        strike1 = float(gcmt_solutions.at[gcmt_event_id, "strike1"])  # ty: ignore[invalid-argument-type]
        dip1 = float(gcmt_solutions.at[gcmt_event_id, "dip1"])  # ty: ignore[invalid-argument-type]
        rake1 = float(gcmt_solutions.at[gcmt_event_id, "rake1"])  # ty: ignore[invalid-argument-type]

        strike2 = float(gcmt_solutions.at[gcmt_event_id, "strike2"])  # ty: ignore[invalid-argument-type]
        dip2 = float(gcmt_solutions.at[gcmt_event_id, "dip2"])  # ty: ignore[invalid-argument-type]
        rake2 = float(gcmt_solutions.at[gcmt_event_id, "rake2"])  # ty: ignore[invalid-argument-type]

        nodal_plane_1 = NodalPlane(strike1, dip1, rake1)
        nodal_plane_2 = NodalPlane(strike2, dip2, rake2)

    else:
        raise typer.BadParameter(
            f"GCMT event ID {gcmt_event_id} not found in the GCMT solutions.",
            param_hint="GCMT_EVENT_ID",
        )

    magnitude = moment.moment_to_magnitude(
        moment.dyne_cm_to_newton_metre(solution_moment), bold_m=True
    )
    centroid = np.array([latitude, longitude, centroid_depth])
    classifier = focal_mechanism.CMTClassifier.load()

    match nodal_plane:
        case NodalPlaneChoice.PLANE_1:
            selected_nodal_plane = nodal_plane_1
        case NodalPlaneChoice.PLANE_2:
            selected_nodal_plane = nodal_plane_2
        case NodalPlaneChoice.MOST_LIKELY:
            selected_nodal_plane = classifier.most_likely_nodal_plane(
                centroid, nodal_plane_1, nodal_plane_2
            )

    if tectonic_type is None:
        tectonic_type = classifier.tectonic_type(centroid, nodal_plane_1, nodal_plane_2)
    empirical_parameters = EmpiricalParameters.read_from_defaults(defaults_version)
    empirical_parameters.tect_type = TECT_TYPES[tectonic_type]
    if scaling_relation is None:
        scaling_relation = SCALING_RELATIONS[tectonic_type]

    # Calculate dip direction from strike (strike + 90 degrees for right-hand rule)
    dip_direction = (selected_nodal_plane.strike + 90) % 360

    length, width = magnitude_scaling.magnitude_to_length_width(
        scaling_relation, magnitude, selected_nodal_plane.rake
    )

    # Create source based on source_type parameter
    if source_type == SourceType.POINT_SOURCE:
        source_geometry = sources.Point.from_lat_lon_depth(
            point_coordinates=np.array(
                [latitude, longitude, centroid_depth * 1000]
            ),  # Convert km to meters
            length_m=length * 1000,  # convert km to metres
            width_m=width * 1000,  # convert km to metres
            strike=selected_nodal_plane.strike,
            dip=selected_nodal_plane.dip,
            dip_dir=dip_direction,
            crs=crs,
        )

    else:
        plane = sources.Plane.from_centroid_strike_dip(
            centroid,
            selected_nodal_plane.dip,
            length,
            width,
            strike=selected_nodal_plane.strike,
            crs=crs,
        )

        if plane.bounds[:, 2].min() < 0:
            warnings.warn(
                f"Scaling relationship produced a plane with negative depth ({plane.bounds[:, 2].min() / 1000:.2f}km)."
                " Shifting the plane down to correct."
            )
            plane.bounds[:, 2] -= plane.bounds[:, 2].min()

        source_geometry = sources.Fault([plane])

    if lat_hypo is not None and lon_hypo is not None:
        if source_type == SourceType.POINT_SOURCE:
            # For point sources, hypocentre is always at the center (0.5, 0.5)
            hypocentre = np.array([0.5, 0.5])
        else:
            # For plane sources, convert lat/lon to fault coordinates
            hypocentre = plane.wgs_depth_coordinates_to_fault_coordinates(
                np.array([lat_hypo, lon_hypo])
            )
    elif shypo is not None and dhypo is not None:
        hypocentre = np.array([shypo, dhypo])
    elif hypocentre_strategy == SamplingStrategy.AVERAGE:
        hypocentre = np.array(
            [
                1 / 2,
                distributions.truncated_weibull_expected_value(1),
            ]
        )
    elif hypocentre_strategy == SamplingStrategy.RANDOM:
        hypocentre = np.array(
            [
                distributions.truncated_normal(1 / 2, 1 / 4),
                distributions.truncated_weibull(1),
            ]
        )
    else:
        hypocentre = np.array([1 / 2, 1 / 2])

    source_config = SourceConfig(
        source_geometries={gcmt_event_id: source_geometry}, crs=crs
    )
    realisation_crs.check_sources(crs, source_config.source_geometries.values())
    # A subduction source's own defaults, in the sections they change.
    source_sections = realisations.source_sections(
        defaults_version,
        {
            gcmt_event_id: defaults.source_overrides(
                defaults_version, tectonic_type.value, centroid_depth
            )
        },
    )
    magnitudes = Magnitudes(magnitudes={gcmt_event_id: magnitude})
    rakes = Rakes(rakes={gcmt_event_id: float(selected_nodal_plane.rake)})
    rupture_config = RupturePropagationConfig(
        rupture_causality_tree={gcmt_event_id: None},
        jump_points={},
        hypocentre=hypocentre,
    )
    metadata = RealisationMetadata(
        name=gcmt_event_id,
        version="1",
        defaults_version=defaults_version,
        tag="gcmt",
        region=region,
    )

    realisation_ffp.parent.mkdir(parents=True, exist_ok=True)

    for config in [
        metadata,
        source_config,
        rupture_config,
        magnitudes,
        rakes,
        empirical_parameters,
        *source_sections,
    ]:
        config.write_to_realisation(realisation_ffp)

    realisations.append_log_entry(realisation_ffp)
