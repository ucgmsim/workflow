"""Write a realisation for one source from its centroid, magnitude and nodal plane."""

import warnings
from pathlib import Path

import numpy as np
import pyproj

from gm_models.constants import TectType
from source_modelling import focal_mechanism, magnitude_scaling, sources
from source_modelling.community_fault_model import NodalPlane
from source_modelling.moment import BoldM
from workflow import crs as realisation_crs
from workflow import defaults, realisations
from workflow.defaults import DefaultsVersion
from workflow.realisations import (
    EmpiricalParameters,
    Magnitudes,
    Rakes,
    RealisationMetadata,
    RupturePropagationConfig,
    SourceConfig,
)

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


def write_centroid_source_realisation(
    realisation_ffp: Path,
    *,
    name: str,
    tag: str,
    region: str,
    defaults_version: DefaultsVersion,
    crs: pyproj.CRS,
    centroid: np.ndarray,
    magnitude: BoldM,
    nodal_plane: NodalPlane,
    tectonic_type: focal_mechanism.TectonicType,
    scaling_relation: magnitude_scaling.ScalingRelation | None = None,
    point_source: bool = False,
    hypocentre: np.ndarray | None = None,
    hypocentre_lat_lon: np.ndarray | None = None,
) -> sources.Fault | sources.Point:
    """Write a realisation of one source centred on a centroid.

    The source is a plane (a `sources.Fault` of one plane) or a point source.
    A plane that reaches above the surface is shifted down.

    Parameters
    ----------
    realisation_ffp : Path
        The realisation to write. Its parent directory is created.
    name : str
        The realisation name, also the source name.
    tag : str
        The realisation tag.
    region : str
        The realisation region.
    defaults_version : DefaultsVersion
        The scientific defaults version.
    crs : pyproj.CRS
        The projected CRS of the realisation.
    centroid : np.ndarray
        The centroid as (lat, lon, depth in km).
    magnitude : BoldM
        The moment magnitude.
    nodal_plane : NodalPlane
        The strike, dip and rake of the source.
    tectonic_type : focal_mechanism.TectonicType
        The tectonic type. It sets the empirical model type, the scaling
        relation and the source's own defaults.
    scaling_relation : magnitude_scaling.ScalingRelation | None
        The scaling relation. Defaults to that of the tectonic type in
        `SCALING_RELATIONS`.
    point_source : bool
        Write a point source instead of a plane.
    hypocentre : np.ndarray | None
        The hypocentre in fault coordinates (strike, down-dip), each 0 to 1.
        Ignored if `hypocentre_lat_lon` is given. Defaults to the centre.
    hypocentre_lat_lon : np.ndarray | None
        The hypocentre as (lat, lon). A point source ignores it and uses the
        centre.

    Returns
    -------
    sources.Fault | sources.Point
        The source geometry as written, after any shift down.
    """
    empirical_parameters = EmpiricalParameters.read_from_defaults(defaults_version)
    empirical_parameters.tect_type = TECT_TYPES[tectonic_type]
    if scaling_relation is None:
        scaling_relation = SCALING_RELATIONS[tectonic_type]

    length, width = magnitude_scaling.magnitude_to_length_width(
        scaling_relation, magnitude, nodal_plane.rake
    )

    if point_source:
        source_geometry = sources.Point.from_lat_lon_depth(
            point_coordinates=centroid * [1, 1, 1000],  # Convert km to metres
            length_m=length * 1000,
            width_m=width * 1000,
            strike=nodal_plane.strike,
            dip=nodal_plane.dip,
            # Strike + 90 degrees for the right-hand rule.
            dip_dir=(nodal_plane.strike + 90) % 360,
            crs=crs,
        )
        hypocentre = np.array([0.5, 0.5])
    else:
        plane = sources.Plane.from_centroid_strike_dip(
            centroid,
            nodal_plane.dip,
            length,
            width,
            strike=nodal_plane.strike,
            crs=crs,
        )
        if plane.bounds[:, 2].min() < 0:
            warnings.warn(
                f"Scaling relationship produced a plane with negative depth ({plane.bounds[:, 2].min() / 1000:.2f}km)."
                " Shifting the plane down to correct."
            )
            plane.bounds[:, 2] -= plane.bounds[:, 2].min()
        source_geometry = sources.Fault([plane])
        if hypocentre_lat_lon is not None:
            hypocentre = plane.wgs_depth_coordinates_to_fault_coordinates(
                hypocentre_lat_lon
            )
        elif hypocentre is None:
            hypocentre = np.array([0.5, 0.5])

    source_config = SourceConfig(source_geometries={name: source_geometry}, crs=crs)
    realisation_crs.check_sources(crs, source_config.source_geometries.values())
    # A subduction source's own defaults, in the sections they change.
    source_sections = realisations.source_sections(
        defaults_version,
        {
            name: defaults.source_overrides(
                defaults_version, tectonic_type.value, centroid[2]
            )
        },
    )
    realisation_ffp.parent.mkdir(parents=True, exist_ok=True)
    for config in [
        RealisationMetadata(
            name=name,
            version="1",
            defaults_version=defaults_version,
            tag=tag,
            region=region,
        ),
        source_config,
        RupturePropagationConfig(
            rupture_causality_tree={name: None},
            jump_points={},
            hypocentre=hypocentre,
        ),
        Magnitudes(magnitudes={name: magnitude}),
        Rakes(rakes={name: float(nodal_plane.rake)}),
        empirical_parameters,
        *source_sections,
    ]:
        config.write_to_realisation(realisation_ffp)

    realisations.append_log_entry(realisation_ffp)
    return source_geometry
