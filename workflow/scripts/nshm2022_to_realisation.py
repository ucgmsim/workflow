#!/usr/bin/env python3
"""NSHM To Realisation.

Description
-----------
Construct a realisation from a rupture in the [NSHM 2022](https://nshm.gns.cri.nz/RuptureMap).

Inputs
------

1. A copy of the [NSHM 2022 database](https://github.com/ucgmsim/NSHM2022DB/releases) (`nshmdb.zip`, unzipped), in the schema that `nshmdb.read` reads. Databases built by nshmdb 2026.10.2 or earlier have the old schema and do not load.
2. A rupture id to simulate. You can find a rupture id from the [rupture explorer](https://nshm.gns.cri.nz/RuptureMap). Alternatively, you can use the visualisation tools to find one.
3. The version of the [scientific defaults](https://github.com/ucgmsim/workflow/blob/pegasus/workflow/default_parameters/README.md#L1) to use. If you don't know what version to use, choose the latest version. Versions are specified as `YY.M.D.R`, where `R` is the resolution of the simulation (1 = 100m). For example `24.2.2.1`. The special `develop` version is for testing workflow iterations and not to be used for accurate scientific simulation.

Outputs
-------
A realisation file in EPSG:2193 (NZTM2000), the CRS of the NSHM 2022, containing:

1. The definition of all the faults in the the rupture,
2. A rupture propagation plan (i.e. how the rupture jumps between faults, and where),
3. The estimated rupture magnitude and apportionment to the involved faults.
4. The definition of the rakes.

Environment
-----------
Can be run in the cybershake container. Can also be run from your own computer using the `nshm2022-to-realisation` command which is installed after running `pip install ucgmsim-workflow@git+https://github.com/ucgmsim/workflow`.

Usage
-----
`nshm2022-to-realisation [OPTIONS] NSHM_DB_FILE RUPTURE_ID REALISATION_FFP DEFAULTS_VERSION`

For More Help
-------------
See the output of `nshm2022-to-realisation --help`.
"""

import random
from collections import defaultdict
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import numpy as np
import numpy.typing as npt
import typer
from scipy.cluster.hierarchy import DisjointSet

from nshmdb.read import NSHMDB, FaultSection, Rupture
from qcore import cli
from qcore.uncertainties import distributions
from source_modelling import magnitude_scaling, moment, rupture_propagation, sources
from source_modelling.sources import Fault
from workflow import crs as realisation_crs
from workflow import realisations
from workflow.defaults import DefaultsVersion
from workflow.log_utils import log_call
from workflow.realisations import (
    Magnitudes,
    Rakes,
    RealisationMetadata,
    RupturePropagationConfig,
    Seeds,
    SourceConfig,
    SRFConfig,
)
from workflow.schemas import REALISATION_FORMAT_VERSION

app = typer.Typer()


class Component(StrEnum):
    """An NSHM 2022 component with fault sources."""

    crustal = "crustal"
    hikurangi = "hikurangi"
    puysegur = "puysegur"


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


def fault_sections(
    rupture: Rupture, fault_names: Iterable[str]
) -> dict[str, list[FaultSection]]:
    """Find the fault sections of each fault of a rupture.

    `Rupture.faults` names a crustal fault by its fault name, or
    ``"<fault name> (<n>)"`` when the rupture skips fault sections of it, and
    each subduction fault section by ``"<fault name>: <fault section name>"``.

    Parameters
    ----------
    rupture : Rupture
        The rupture.
    fault_names : Iterable[str]
        The keys of ``rupture.faults``.

    Returns
    -------
    dict[str, list[FaultSection]]
        The fault sections of each fault. A crustal fault that the rupture
        splits into parts gets every fault section of the fault in the rupture.
    """
    if rupture.component != Component.crustal:
        return {
            f"{section.fault_name}: {section.name}": [section]
            for section in rupture.sections
        }
    sections_by_fault: dict[str, list[FaultSection]] = defaultdict(list)
    for section in rupture.sections:
        sections_by_fault[section.fault_name].append(section)
    return {
        name: sections_by_fault[
            name if name in sections_by_fault else name.rsplit(" (", 1)[0]
        ]
        for name in fault_names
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


def participation_rates(
    db: NSHMDB, component: Component, sections: dict[str, list[FaultSection]]
) -> dict[str, float]:
    """Find the participation rate of each fault of a rupture.

    The participation rate of a fault is the weighted mean annual rate, over
    the branches of the component, of all ruptures that include the fault.
    The parts of a crustal fault, and the fault sections of a subduction
    interface, share the rate of their fault.

    Parameters
    ----------
    db : NSHMDB
        The NSHM database.
    component : Component
        The component of the rupture.
    sections : dict[str, list[FaultSection]]
        The fault sections of each fault of the rupture.

    Returns
    -------
    dict[str, float]
        The participation rate of each fault, in 1/yr.
    """
    rates: dict[str, float] = {}
    for section_list in sections.values():
        fault_name = section_list[0].fault_name
        if fault_name not in rates:
            rates[fault_name] = float(
                db.ruptures(component, fault_name=fault_name)["rate"].sum()
            )
    return {
        name: rates[section_list[0].fault_name]
        for name, section_list in sections.items()
    }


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


@cli.from_docstring(app)
@log_call()
def generate_realisation(
    nshmdb_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    rupture_id: Annotated[int, typer.Argument()],
    realisation_ffp: Annotated[
        Path,
        typer.Argument(writable=True),
    ],
    defaults_version: Annotated[
        DefaultsVersion,
        typer.Argument(),
    ],
    component: Annotated[Component, typer.Option()] = Component.crustal,
    initial_fault: Annotated[
        str | None,
        typer.Option(),
    ] = None,
    strategy: Annotated[
        SamplingStrategy,
        typer.Option(),
    ] = SamplingStrategy.random,
    magnitude_strategy: Annotated[
        SamplingStrategy, typer.Option()
    ] = SamplingStrategy.random,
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
    """Generate realisation stub files from ruptures in the NSHM 2022 database.

    This function initializes a connection to the NSHM database, retrieves
    the faults and fault information for the given rupture ID, estimates the
    most likely rupture propagation, and creates configurations and metadata
    for the realisation. The resulting realisation is then written to the
    specified file path.

    Parameters
    ----------
    nshmdb_path : Path
        Path to NSHMDB.
    rupture_id : int
        The ID of the rupture to generate the realisation stub for (find this using the NSHM Rupture Explorer).
    realisation_ffp : Path
        Location to write out the realisation.
    defaults_version : DefaultsVersion
        Scientific default parameters version to use.
    component : Component, optional
        The NSHM component rupture_id belongs to. Defaults to crustal.
        rupture_id is an NSHM id, unique only within one component, not
        a database primary key.
    initial_fault : str, optional
        The name of the fault to use as the initial fault for rupture
        propagation. If not specified, the initial fault will be drawn
        in proportion to its participation rate: the weighted mean annual
        rate of all ruptures that include it.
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
    # Check a compatible combination of hypocentre parameters is supplied.
    if (lat_hypo is None) != (lon_hypo is None):
        print("Both latitude and longitude must be supplied.")
        raise typer.Exit(code=1)
    if lat_hypo is not None and (shypo is not None or initial_fault):
        print("Latitude and longitude are incompatible with shypo and initial fault.")
        raise typer.Exit(code=1)

    metadata = RealisationMetadata(
        name=f"Rupture {rupture_id}",
        version=REALISATION_FORMAT_VERSION,
        tag="nshm",
        defaults_version=defaults_version,
        crs=realisation_crs.DEFAULT_CRS,
    )

    realisation_ffp.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_to_realisation(realisation_ffp)
    srf_config = SRFConfig.read_from_realisation_or_defaults(
        realisation_ffp, defaults_version
    )
    with NSHMDB(nshmdb_path) as db:
        try:
            rupture = db.rupture(component, rupture_id)
        except KeyError:
            print(f"No {component} rupture with NSHM ID {rupture_id} in {nshmdb_path}.")
            raise typer.Exit(code=1) from None
        rupture_faults = rupture.faults
        sections = fault_sections(rupture, rupture_faults)

        if initial_fault and initial_fault not in rupture_faults:
            print(
                f"Initial fault '{initial_fault}' not found in rupture. Options are {', '.join(list(rupture_faults))}"
            )
            raise typer.Exit(code=1)
        # Only drawing the initial fault needs the rates.
        rates = (
            participation_rates(db, component, sections)
            if lat_hypo is None and not initial_fault
            else {}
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
        metadata.crs, source_config.source_geometries.values()
    )

    rakes = {
        fault_name: mean_rake(section_list)
        for fault_name, section_list in sections.items()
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
        probabilities = np.array(list(rates.values()))
        probabilities /= probabilities.sum()
        initial_fault = np.random.choice(list(rates), p=probabilities)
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
