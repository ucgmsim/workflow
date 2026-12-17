"""Realisations from NSHM 2022 fault ruptures and distributed seismicity ruptures."""

import random
import warnings
from enum import StrEnum
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.cluster.hierarchy import DisjointSet

from nshmdb.read import NSHMDB, FaultSection
from qcore.uncertainties import distributions
from source_modelling import (
    focal_mechanism,
    magnitude_scaling,
    moment,
    rupture_propagation,
    sources,
)
from source_modelling.community_fault_model import NodalPlane
from source_modelling.moment import BoldM
from source_modelling.sources import Fault
from workflow import crs as realisation_crs
from workflow import realisations
from workflow.defaults import DefaultsVersion
from workflow.realisation_gen import common
from workflow.realisations import (
    Magnitudes,
    Rakes,
    RealisationMetadata,
    RupturePropagationConfig,
    Seeds,
    SourceConfig,
    SRFConfig,
)


class SamplingStrategy(StrEnum):
    """Sampling strategy to employ."""

    maximising = "maximising"
    random = "random"


def default_magnitude_estimation(
    faults: dict[str, Fault],
    # NOTE: this must be in quotes because the runtime class DisjointSet is
    # not generic, just the stub implementation.
    components: "DisjointSet[str]",
    avg_rake: float,
    strategy: SamplingStrategy,
) -> dict[str, magnitude_scaling.BoldM]:
    """Estimate the magnitudes for a set of faults based on their areas and average rake.

    Parameters
    ----------
    faults : dict
        A dictionary where the keys are fault names and the values are `Fault` objects containing information about each fault.
    components : DisjointSet
        A disjoint set representing the connected components of the faults.
        Each component corresponds to a group of faults that are connected
        and share a common rupture propagation path.
    avg_rake : float
        The average rake angle of the rupture.
    strategy : SamplingStrategy
        Sampling strategy for magnitude estimation. If maximising choose the
        mean leonard scaling relation magnitude, else sample from the magnitude
        distribution for the total rupture area.

    Returns
    -------
    dict
        A dictionary where the keys are fault names and the values are the
        estimated magnitudes (in the `BoldM` convention) for each fault.
    """
    total_area = sum(fault.area() for fault in faults.values())

    estimated_magnitude = magnitude_scaling.area_to_magnitude(
        magnitude_scaling.ScalingRelation.LEONARD2014,
        total_area,
        avg_rake,
        random=strategy == SamplingStrategy.random,
    )
    estimated_moment = moment.magnitude_to_moment(estimated_magnitude, bold_m=True)
    roots = {components[fault_name] for fault_name in faults}
    component_areas = {
        root: sum(faults[name].area() for name in components.subset(root))
        for root in roots
    }
    total_component_area = sum(
        component_area ** (3 / 2) for component_area in component_areas.values()
    )
    component_moments = {
        root: (component_area ** (3 / 2) / total_component_area) * estimated_moment
        for root, component_area in component_areas.items()
    }
    segment_moments = {}

    for fault_name, fault in faults.items():
        component = components[fault_name]
        component_area = component_areas[component]
        component_moment = component_moments[component]
        segment_moments[fault_name] = (fault.area() / component_area) * component_moment

    return {
        fault_name: moment.moment_to_magnitude(fault_moment, bold_m=True)
        for fault_name, fault_moment in segment_moments.items()
    }


def mean_rake(sections: list[FaultSection]) -> float:
    """Average the rakes of fault sections as unit vectors.

    Parameters
    ----------
    sections : list[FaultSection]
        The fault sections.

    Returns
    -------
    float
        The mean rake, in degrees.
    """
    rakes = np.radians([section.rake for section in sections])
    return float(np.degrees(np.arctan2(np.sin(rakes).mean(), np.cos(rakes).mean())))


def draw_initial_fault(faults: dict[str, Fault]) -> str:
    """Draw the fault a rupture starts from, in proportion to its area.

    Draws with numpy's global random state, so seeding it makes the draw
    reproducible.

    Parameters
    ----------
    faults : dict[str, Fault]
        The faults of the rupture.

    Returns
    -------
    str
        The name of the drawn fault.
    """
    areas = np.array([fault.area() for fault in faults.values()])
    return str(np.random.choice(list(faults), p=areas / areas.sum()))


def find_fault_and_hypocentre(
    faults: dict[str, Fault],
    lat_hypo: float,
    lon_hypo: float,
    dhypo: float | None = None,
) -> tuple[str, npt.NDArray[np.float64]]:
    """Find the fault and fault-local hypocentre coordinates corresponding to a hypocentre in lat, lon coordinates.

    Parameters
    ----------
    faults : dict[str, Fault]
        The faults in the rupture.
    lat_hypo : float
        The hypocentre latitude.
    lon_hypo : float
        The hypocentre longitude.
    dhypo : float, optional
        The hypocentre down-dip coordinate (0 - 1). A lat, lon pair does not
        determine the depth of a point on a vertical plane, so this is
        required to locate a hypocentre on a vertical plane. It is ignored
        for dipping planes, where the lat, lon pair determines the down-dip
        position.

    Returns
    -------
    tuple[str, np.ndarray]
        The name of the fault and the hypocentre coordinates on the fault.

    Raises
    ------
    ValueError
        If the hypocentre is not on any fault, or if it lies only on vertical
        planes and `dhypo` is not given.
    """
    hypocentre_wgs = np.array([lat_hypo, lon_hypo])
    on_vertical_plane_without_depth = False
    for fault_name, fault in faults.items():
        # The left edges of each plane as a proportion of the fault length.
        left_edges = np.insert(fault.lengths.cumsum() / fault.length, 0, 0)
        for i, plane in enumerate(fault.planes):
            try:
                if plane.dip == 90:
                    # Locate the point at the depth implied by dhypo (or the
                    # top of the plane to check it is on the trace at all).
                    depth = plane.top_m + (dhypo or 0.0) * (
                        plane.bottom_m - plane.top_m
                    )
                    plane_coordinates = (
                        plane.wgs_depth_coordinates_to_fault_coordinates(
                            np.append(hypocentre_wgs, depth)
                        )
                    )
                    if dhypo is None:
                        on_vertical_plane_without_depth = True
                        continue
                else:
                    plane_coordinates = (
                        plane.wgs_depth_coordinates_to_fault_coordinates(hypocentre_wgs)
                    )
            except sources.CoordinatesNotOnPlaneError:
                continue
            hypocentre: npt.NDArray[np.float64] = np.array(
                [left_edges[i], 0]
            ) + plane_coordinates * np.array([left_edges[i + 1] - left_edges[i], 1])
            return fault_name, hypocentre
    if on_vertical_plane_without_depth:
        raise ValueError(
            "A depth is required (--dhypo) for a hypocentre on a vertical fault."
        )
    raise ValueError("Hypocentre not on any fault.")


DS_TECTONIC_TYPES = {
    "crustal": focal_mechanism.TectonicType.CRUSTAL,
    "hikurangi": focal_mechanism.TectonicType.INTERFACE,
    "puysegur": focal_mechanism.TectonicType.INTERFACE,
    "slab": focal_mechanism.TectonicType.SLAB,
}
"""The tectonic type of each NSHM DS component."""


def write_fault_rupture_realisation(
    db: NSHMDB,
    fault_rupture_id: int,
    realisation_ffp: Path,
    defaults_version: DefaultsVersion,
    initial_fault: str | None = None,
    strategy: SamplingStrategy = SamplingStrategy.random,
    magnitude_strategy: SamplingStrategy = SamplingStrategy.random,
    jump_cutoff: float = 15,
    shypo: float | None = None,
    dhypo: float | None = None,
    lat_hypo: float | None = None,
    lon_hypo: float | None = None,
    separation_distance: float = 5.0,
    dip_delta: float = 30.0,
    min_connected_depth: float = 5.0,
) -> None:
    """Write a realisation stub from a fault rupture in the NSHM 2022 database.

    Retrieves the faults and fault information for the given rupture ID,
    estimates the most likely rupture propagation, and writes the
    configurations and metadata for the realisation to the given path.

    Parameters
    ----------
    db : NSHMDB
        An open NSHM 2022 database.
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
        The initial hypocentre latitude (degrees). Must be given with
        lon_hypo, and must be on the rupture geometry. Incompatible with
        shypo and initial fault.
    lon_hypo : float, optional
        The initial hypocentre longitude (degrees). Must be given with
        lat_hypo, and must be on the rupture geometry. Incompatible with
        shypo and initial fault.
    separation_distance : float, optional
        The maximum distance between faults to consider them connected in km.
        Defaults to 5 km.
    dip_delta : float, optional
        The maximum difference in dip angle between connected faults in degrees.
        Defaults to 30 degrees.
    min_connected_depth : float, optional
        The depth to measure the fault distance. Defaults to 5km.

    Raises
    ------
    KeyError
        If the database has no rupture with `fault_rupture_id`.
    ValueError
        If the hypocentre options are an invalid combination, if
        `initial_fault` is not in the rupture, or if the hypocentre
        coordinates are not on the rupture.
    """
    # Check a compatible combination of hypocentre parameters is supplied.
    if (lat_hypo is None) != (lon_hypo is None):
        raise ValueError("Both latitude and longitude must be supplied.")
    if lat_hypo is not None and (shypo is not None or initial_fault):
        raise ValueError(
            "Latitude and longitude are incompatible with shypo and initial fault."
        )

    metadata = RealisationMetadata(
        name=f"Rupture {fault_rupture_id}",
        version="1",
        tag="nshm",
        defaults_version=defaults_version,
        # The NSHM 2022 is New Zealand's, whatever the default region.
        region="nz",
    )

    realisation_ffp.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_to_realisation(realisation_ffp)
    srf_config = SRFConfig.read_from_realisation_or_defaults(
        realisation_ffp, defaults_version
    )
    try:
        rupture = db.rupture(fault_rupture_id)
    except KeyError:
        raise KeyError(f"No rupture with fault_rupture_id {fault_rupture_id}") from None
    rupture_faults = rupture.faults

    if initial_fault and initial_fault not in rupture_faults:
        raise ValueError(
            f"Initial fault '{initial_fault}' not found in rupture. Options are {', '.join(list(rupture_faults))}"
        )
    faults = {
        fault_name: sources.simplify_fault(fault, srf_config.resolution)
        for fault_name, fault in rupture_faults.items()
    }
    seeds = Seeds.read_from_realisation_or_random(realisation_ffp)
    np.random.seed(seed=seeds.nshm_to_realisation_seed)
    random.seed(seeds.nshm_to_realisation_seed)
    source_config = SourceConfig(dict(faults))
    # nshmdb builds its planes in EPSG:2193, so this checks the coverage that
    # every realisation creator checks.
    realisation_crs.check_sources(
        source_config.crs, source_config.source_geometries.values()
    )

    rakes = {
        fault_name: mean_rake(section_list)
        for fault_name, section_list in rupture.fault_parts.items()
    }
    avg_rake_vector = np.mean(list(Rakes(rakes).as_vectors().values()), axis=0)
    avg_rake = np.degrees(np.arctan2(avg_rake_vector[1], avg_rake_vector[0]))
    components = moment.find_connected_faults(
        dict(faults), separation_distance, dip_delta, min_connected_depth
    )
    magnitudes = default_magnitude_estimation(
        faults, components, float(avg_rake), magnitude_strategy
    )
    if lat_hypo is not None and lon_hypo is not None:
        initial_fault, hypocentre = find_fault_and_hypocentre(
            faults, lat_hypo, lon_hypo, dhypo
        )
    elif initial_fault:
        hypocentre = np.array(
            [
                shypo
                if shypo is not None
                else distributions.truncated_normal(1 / 2, 1 / 4),
                dhypo if dhypo is not None else distributions.truncated_weibull(1),
            ]
        )
    else:
        initial_fault = draw_initial_fault(faults)
        hypocentre = np.array(
            [
                shypo
                if shypo is not None
                else distributions.truncated_normal(1 / 2, 1 / 4),
                dhypo if dhypo is not None else distributions.truncated_weibull(1),
            ]
        )

    rupture_causality_tree = rupture_propagation.sample_rupture_propagation(
        dict(faults),
        initial_source=initial_fault,
        strategy=str(strategy),  # type: ignore
        jump_impossibility_limit_distance=round(jump_cutoff * 1000),
    )
    magnitudes = Magnitudes(magnitudes)
    rakes = Rakes(rakes)
    rupture_propagation_config = RupturePropagationConfig(
        rupture_causality_tree=rupture_causality_tree,
        jump_points=rupture_propagation.jump_points_from_rupture_tree(
            dict(faults), rupture_causality_tree, min_depth=min_connected_depth
        ),
        hypocentre=hypocentre,
    )
    for section in [source_config, rupture_propagation_config, magnitudes, rakes]:
        section.write_to_realisation(realisation_ffp)
    realisations.append_log_entry(realisation_ffp)


def write_ds_rupture_realisation(
    db: NSHMDB,
    ds_rupture_id: int,
    realisation_ffp: Path,
    defaults_version: DefaultsVersion,
) -> None:
    """Write a realisation from a DS rupture in the NSHM 2022 database.

    The plane is centred on the DS source location at the hypocentre depth,
    and the hypocentre is at the plane centre. A plane above the surface is
    shifted down, which moves the hypocentre. A warning reports a plane whose
    bottom is below the lower seismogenic depth.

    Parameters
    ----------
    db : NSHMDB
        An open NSHM 2022 database.
    ds_rupture_id : int
        The NSHMDB ``ds_rupture_id`` of the DS rupture.
    realisation_ffp : Path
        Location to write out the realisation.
    defaults_version : DefaultsVersion
        Scientific default parameters version to use.

    Raises
    ------
    KeyError
        If the database has no DS rupture with `ds_rupture_id`.
    """
    try:
        rupture = db.ds_rupture(ds_rupture_id)
    except KeyError:
        raise KeyError(f"No DS rupture with ds_rupture_id {ds_rupture_id}") from None

    source = common.write_centroid_source_realisation(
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
        tectonic_type=DS_TECTONIC_TYPES[rupture.component],
    )
    bottom_km = source.bounds[:, 2].max() / 1000
    if bottom_km > rupture.lower_seismogenic_depth:
        warnings.warn(
            f"The plane bottom ({bottom_km:.2f}km) is below the lower seismogenic depth"
            f" ({rupture.lower_seismogenic_depth:.2f}km). Keeping the plane."
        )
