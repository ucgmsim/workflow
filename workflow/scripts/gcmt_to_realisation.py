"""
Generate a realisation from a CMT solution.

Description
-----------
This script generates a realisation from a centroid moment tensor (CMT) solution. It fetches the solution from a catalogue chosen with `--catalogue`: the GeoNet CMT solutions catalogue (the default, New Zealand only, or a user-supplied CSV via `--solution-origin`) or the USGS ComCat event API (global, the event's preferred moment tensor). It then selects the most likely nodal plane, classifies the tectonic type for the empirical ground motion models, and generates a rupture geometry using the magnitude scaling relations in `source_modelling.magnitude_scaling`. The nodal plane and the tectonic type come from the `source_modelling.focal_mechanism` classifier of the realisation's region, or of the `global` region (the GEM Global Active Faults Database) where source_modelling has no data for the region.

Inputs
------
1. event_id: The event ID in the catalogue, such as `2016p858000` (GeoNet) or `us20003k7a` (USGS).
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
`gcmt-to-realisation [OPTIONS] EVENT_ID DEFAULTS_VERSION REALISATION_FFP SOURCE_TYPE`

For More Help
-------------
See the output of `gcmt-to-realisation --help`.
"""

import dataclasses
import io
import json
import warnings
from enum import StrEnum, auto
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyproj
import requests
import typer

from gm_models.constants import TectType
from qcore import cli
from qcore.uncertainties import distributions
from source_modelling import (
    focal_mechanism,
    magnitude_scaling,
    moment,
    regions,
    sources,
)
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
USGS_EVENT_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
"""The USGS ComCat FDSN event service, queried for one event's detail GeoJSON."""
CATALOGUE_TIMEOUT_S = 30.0
"""How long to wait for a catalogue's web service, in seconds."""
CLASSIFIER_FALLBACK_REGION = "global"
"""The `source_modelling` region whose classifier is used for a realisation
region that `source_modelling` has no data for."""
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


class Catalogue(StrEnum):
    """The catalogue a CMT solution is read from."""

    GEONET = auto()
    """The GeoNet CMT solutions catalogue (New Zealand earthquakes only)."""
    USGS = auto()
    """The USGS ComCat event API (global): the event's preferred moment tensor."""


TAGS = {Catalogue.GEONET: "gcmt", Catalogue.USGS: "usgs"}
"""The realisation metadata tag of each catalogue."""


@dataclasses.dataclass(frozen=True)
class CMTSolution:
    """A CMT solution, the same for every catalogue."""

    latitude: float
    """Centroid latitude."""
    longitude: float
    """Centroid longitude."""
    centroid_depth: float
    """Centroid depth (km)."""
    moment: float
    """Scalar seismic moment (N m)."""
    nodal_planes: tuple[NodalPlane, NodalPlane]
    """The two nodal planes."""

    @property
    def centroid(self) -> np.ndarray:
        """The centroid as (lat, lon, depth in km)."""
        return np.array([self.latitude, self.longitude, self.centroid_depth])


def _get(url: str, failure: str, params: dict[str, str] | None = None) -> str:
    """The body of a catalogue's response, with `CATALOGUE_TIMEOUT_S`.

    Raises
    ------
    ValueError
        If the response is not OK; its message is `failure` with the status
        and the first line of the body.
    """
    response = requests.get(url, params=params, timeout=CATALOGUE_TIMEOUT_S)
    if response.status_code != requests.codes.ok:
        reason = response.text.strip().partition("\n")[0]
        raise ValueError(f"{failure} (HTTP {response.status_code}: {reason}).")
    return response.text


def read_geonet_solution(event_id: str, solution_origin: Path | None) -> CMTSolution:
    """Read a CMT solution from the GeoNet catalogue, or a CSV in its format.

    Parameters
    ----------
    event_id : str
        The GeoNet public ID of the event.
    solution_origin : Path | None
        A CSV in the format of the GeoNet CMT solutions file, or None for the
        GeoNet file itself (`MOMENT_TENSOR_SOLUTION_URL`).

    Returns
    -------
    CMTSolution
        The solution.

    Raises
    ------
    ValueError
        If the GeoNet file cannot be fetched, or the event is not in the
        solutions.
    """
    solutions = pd.read_csv(
        solution_origin
        or io.StringIO(
            _get(
                MOMENT_TENSOR_SOLUTION_URL,
                "The GeoNet CMT solutions could not be fetched",
            )
        ),
        dtype={"PublicID": str},
    )
    solutions = solutions[solutions["PublicID"] != NAN_PUBLIC_ID].set_index("PublicID")

    if event_id not in solutions.index:
        raise ValueError(f"GCMT event ID {event_id} not found in the GCMT solutions.")
    row = solutions.loc[event_id].to_dict()
    return CMTSolution(
        latitude=float(row["Latitude"]),
        longitude=float(row["Longitude"]),
        centroid_depth=float(row["CD"]),
        moment=moment.dyne_cm_to_newton_metre(float(row["Mo"])),
        nodal_planes=(
            NodalPlane(float(row["strike1"]), float(row["dip1"]), float(row["rake1"])),
            NodalPlane(float(row["strike2"]), float(row["dip2"]), float(row["rake2"])),
        ),
    )


_USGS_TENSOR_COMPONENTS = ("rr", "tt", "pp", "rt", "rp", "tp")
"""The moment tensor components of a USGS product (``tensor-mrr`` and so on),
in (up, south, east) coordinates."""


def _plane_from_normal_and_slip(normal: np.ndarray, slip: np.ndarray) -> NodalPlane:
    """The nodal plane with a unit normal and slip vector, in (north, east, down).

    Uses the convention of Aki & Richards (2002, box 4.4): the normal points
    up, from the footwall into the hanging wall.
    """
    if normal[2] > 0:
        normal, slip = -normal, -slip
    dip = np.arccos(np.clip(-normal[2], -1.0, 1.0))
    strike = np.arctan2(-normal[0], normal[1])
    rake = np.arctan2(
        -slip[2] / np.sin(dip), slip[0] * np.cos(strike) + slip[1] * np.sin(strike)
    )
    return NodalPlane(
        float(np.degrees(strike) % 360), float(np.degrees(dip)), float(np.degrees(rake))
    )


def nodal_planes_from_tensor(
    tensor: dict[str, float],
) -> tuple[NodalPlane, NodalPlane]:
    """The nodal planes of the best double couple of a moment tensor.

    The planes bisect the tension (T) and pressure (P) axes, the eigenvectors
    of the largest and smallest eigenvalues (Jost & Herrmann, 1989).

    Parameters
    ----------
    tensor : dict[str, float]
        The components ``rr``, ``tt``, ``pp``, ``rt``, ``rp`` and ``tp`` in
        (up, south, east) coordinates, as USGS and GCMT give them.

    Returns
    -------
    tuple[NodalPlane, NodalPlane]
        The two nodal planes.
    """
    # (up, south, east) to (north, east, down).
    m = np.array(
        [
            [tensor["tt"], -tensor["tp"], tensor["rt"]],
            [-tensor["tp"], tensor["pp"], -tensor["rp"]],
            [tensor["rt"], -tensor["rp"], tensor["rr"]],
        ]
    )
    _, eigenvectors = np.linalg.eigh(m)
    pressure, tension = eigenvectors[:, 0], eigenvectors[:, 2]
    normal = (tension + pressure) / np.sqrt(2)
    slip = (tension - pressure) / np.sqrt(2)
    return (
        _plane_from_normal_and_slip(normal, slip),
        _plane_from_normal_and_slip(slip, normal),
    )


def _usgs_nodal_plane(properties: dict[str, str], index: int) -> NodalPlane:
    """Read nodal plane 1 or 2 from the properties of a USGS moment tensor."""
    prefix = f"nodal-plane-{index}"
    # Some products name the rake "slip".
    rake = properties.get(f"{prefix}-rake") or properties[f"{prefix}-slip"]
    return NodalPlane(
        float(properties[f"{prefix}-strike"]),
        float(properties[f"{prefix}-dip"]),
        float(rake),
    )


def _usgs_tensor(properties: dict[str, str]) -> dict[str, float]:
    """The tensor components of a USGS moment tensor (see `nodal_planes_from_tensor`)."""
    return {
        component: float(properties[f"tensor-m{component}"])
        for component in _USGS_TENSOR_COMPONENTS
    }


def _usgs_nodal_planes(properties: dict[str, str]) -> tuple[NodalPlane, NodalPlane]:
    """The nodal planes of a USGS moment tensor: its own, or its tensor's.

    Products from some regional networks give only the tensor.
    """
    if "nodal-plane-1-strike" in properties:
        return _usgs_nodal_plane(properties, 1), _usgs_nodal_plane(properties, 2)
    return nodal_planes_from_tensor(_usgs_tensor(properties))


def usgs_solution_from_geojson(event: dict) -> CMTSolution:
    """Read the preferred moment tensor of a USGS event.

    The centroid is the moment tensor's own (``derived-*``), or the event's
    hypocentre where the product has none. The nodal planes are the
    product's own, or for a product that gives only the tensor, those of its
    best double couple (see `nodal_planes_from_tensor`).

    Parameters
    ----------
    event : dict
        The event's detail GeoJSON from the USGS event service.

    Returns
    -------
    CMTSolution
        The solution.

    Raises
    ------
    ValueError
        If the event has no moment tensor, or its preferred moment tensor has
        no nodal planes or scalar moment.
    """
    event_id = event["id"]
    moment_tensors = event["properties"].get("products", {}).get("moment-tensor", [])
    if not moment_tensors:
        raise ValueError(f"The USGS event {event_id} has no moment tensor.")
    # ComCat lists the products of a type with the preferred one first.
    product = moment_tensors[0]
    properties = product["properties"]
    try:
        nodal_planes = _usgs_nodal_planes(properties)
        scalar_moment = float(properties["scalar-moment"])
    except KeyError as error:
        raise ValueError(
            f"The preferred moment tensor of the USGS event {event_id}"
            f" ({product['code']}) has no {error}."
        ) from error
    longitude, latitude, depth = event["geometry"]["coordinates"]
    return CMTSolution(
        latitude=float(properties.get("derived-latitude", latitude)),
        longitude=float(properties.get("derived-longitude", longitude)),
        centroid_depth=float(properties.get("derived-depth", depth)),
        moment=scalar_moment,
        nodal_planes=nodal_planes,
    )


def fetch_usgs_solution(event_id: str) -> CMTSolution:
    """Fetch the preferred moment tensor of an event from the USGS event service.

    Parameters
    ----------
    event_id : str
        The USGS event ID, such as ``us20003k7a``.

    Returns
    -------
    CMTSolution
        The solution (see `usgs_solution_from_geojson`).

    Raises
    ------
    ValueError
        If the service does not return the event, or the event has no usable
        moment tensor.
    """
    # 404 for an unknown event, 409 for one merged into another or deleted.
    body = _get(
        USGS_EVENT_URL,
        f"The USGS event service has no event {event_id}",
        params={"eventid": event_id, "format": "geojson"},
    )
    return usgs_solution_from_geojson(json.loads(body))


def classifier_region(region: str) -> str:
    """The `source_modelling` region whose classifier a realisation region uses.

    Parameters
    ----------
    region : str
        The realisation's region, a `region_geo` key.

    Returns
    -------
    str
        The region, if `source_modelling` has it (the two packages share
        keys), otherwise `CLASSIFIER_FALLBACK_REGION`.
    """
    if region in regions.list_regions():
        return region
    return CLASSIFIER_FALLBACK_REGION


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
    event_id: Annotated[str, typer.Argument()],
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
    catalogue: Annotated[Catalogue, typer.Option()] = Catalogue.GEONET,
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

    if solution_origin and catalogue != Catalogue.GEONET:
        raise typer.BadParameter(
            "The option solution_origin is only for the geonet catalogue."
        )

    try:
        match catalogue:
            case Catalogue.GEONET:
                solution = read_geonet_solution(event_id, solution_origin)
            case Catalogue.USGS:
                solution = fetch_usgs_solution(event_id)
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="EVENT_ID") from error

    magnitude = moment.moment_to_magnitude(solution.moment, bold_m=True)
    centroid = solution.centroid
    classifier = focal_mechanism.CMTClassifier.load(classifier_region(region))

    match nodal_plane:
        case NodalPlaneChoice.PLANE_1:
            selected_nodal_plane = solution.nodal_planes[0]
        case NodalPlaneChoice.PLANE_2:
            selected_nodal_plane = solution.nodal_planes[1]
        case NodalPlaneChoice.MOST_LIKELY:
            selected_nodal_plane = classifier.most_likely_nodal_plane(
                centroid, *solution.nodal_planes
            )

    if tectonic_type is None:
        tectonic_type = classifier.tectonic_type(centroid, *solution.nodal_planes)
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
            point_coordinates=centroid * [1, 1, 1000],  # Convert km to metres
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

    source_config = SourceConfig(source_geometries={event_id: source_geometry}, crs=crs)
    realisation_crs.check_sources(crs, source_config.source_geometries.values())
    # A subduction source's own defaults, in the sections they change.
    source_sections = realisations.source_sections(
        defaults_version,
        {
            event_id: defaults.source_overrides(
                defaults_version, tectonic_type.value, solution.centroid_depth
            )
        },
    )
    magnitudes = Magnitudes(magnitudes={event_id: magnitude})
    rakes = Rakes(rakes={event_id: float(selected_nodal_plane.rake)})
    rupture_config = RupturePropagationConfig(
        rupture_causality_tree={event_id: None},
        jump_points={},
        hypocentre=hypocentre,
    )
    metadata = RealisationMetadata(
        name=event_id,
        version="1",
        defaults_version=defaults_version,
        tag=TAGS[catalogue],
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
