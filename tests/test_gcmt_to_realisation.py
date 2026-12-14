import dataclasses
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyproj
import pytest
import requests
import typer

from gm_models.constants import TectType
from source_modelling import focal_mechanism, magnitude_scaling, moment, sources
from source_modelling.community_fault_model import NodalPlane
from workflow import defaults
from workflow.defaults import DefaultsVersion
from workflow.realisations import (
    BroadbandParameters,
    EmpiricalParameters,
    HFConfig,
    Magnitudes,
    Rakes,
    RealisationMetadata,
    RuptureGenerationConfig,
    RuptureVelocity,
    SourceConfig,
)
from workflow.scripts import gcmt_to_realisation

SOLUTIONS = pd.DataFrame(
    {
        "PublicID": ["2103645", "2016p858000", "2017p795065"],
        "Latitude": [-45.1929, -42.6925, -42.3581],
        "Longitude": [166.83, 173.0221, 173.4589],
        "CD": [22.0, 16.0, 11.0],
        "Mo": [5.61e26, 7.04e27, 4.29e23],
        "strike1": [213.0, 219.0, 347.0],
        "dip1": [56.0, 38.0, 76.0],
        "rake1": [98.0, 128.0, 33.0],
        "strike2": [20.0, 354.0, 248.0],
        "dip2": [35.0, 61.0, 58.0],
        "rake2": [79.0, 64.0, 163.0],
    }
)


@pytest.mark.parametrize(
    "event_id, tect_type",
    [
        ("2103645", TectType.SUBDUCTION_INTERFACE),  # 2003 Fiordland
        ("2016p858000", TectType.ACTIVE_SHALLOW),  # 2016 Kaikoura
        ("2017p795065", TectType.SUBDUCTION_SLAB),
    ],
)
def test_gcmt_to_realisation_tectonic_type(
    tmp_path: Path, event_id: str, tect_type: TectType
) -> None:
    solutions_ffp = tmp_path / "solutions.csv"
    SOLUTIONS.to_csv(solutions_ffp, index=False)
    realisation_ffp = tmp_path / "realisation.json"

    gcmt_to_realisation.gcmt_to_realisation(
        event_id,
        DefaultsVersion.v24_2_2_1,
        realisation_ffp,
        gcmt_to_realisation.SourceType.FINITE_FAULT,
        solution_origin=solutions_ffp,
    )

    empirical = EmpiricalParameters.read_from_realisation(realisation_ffp)
    assert empirical.tect_type == tect_type
    defaults = EmpiricalParameters.read_from_defaults(DefaultsVersion.v24_2_2_1)
    assert empirical.models == defaults.models


def test_gcmt_to_realisation_most_likely_nodal_plane(tmp_path: Path) -> None:
    solutions_ffp = tmp_path / "solutions.csv"
    SOLUTIONS.to_csv(solutions_ffp, index=False)
    realisation_ffp = tmp_path / "realisation.json"

    gcmt_to_realisation.gcmt_to_realisation(
        "2103645",
        DefaultsVersion.v24_2_2_1,
        realisation_ffp,
        gcmt_to_realisation.SourceType.FINITE_FAULT,
        solution_origin=solutions_ffp,
    )

    # The 2003 Fiordland earthquake ruptured the shallow-dipping interface.
    fault = SourceConfig.read_from_realisation(realisation_ffp).source_geometries[
        "2103645"
    ]
    assert isinstance(fault, sources.Fault)
    (plane,) = fault.planes
    assert plane.strike == pytest.approx(20.0, abs=0.5)
    assert plane.dip == pytest.approx(35.0, abs=0.5)
    assert Rakes.read_from_realisation(realisation_ffp).rakes["2103645"] == 79.0


def test_gcmt_to_realisation_tectonic_type_override(tmp_path: Path) -> None:
    solutions_ffp = tmp_path / "solutions.csv"
    SOLUTIONS.to_csv(solutions_ffp, index=False)
    realisation_ffp = tmp_path / "realisation.json"

    gcmt_to_realisation.gcmt_to_realisation(
        "2103645",
        DefaultsVersion.v24_2_2_1,
        realisation_ffp,
        gcmt_to_realisation.SourceType.FINITE_FAULT,
        tectonic_type=focal_mechanism.TectonicType.CRUSTAL,
        solution_origin=solutions_ffp,
    )

    empirical = EmpiricalParameters.read_from_realisation(realisation_ffp)
    assert empirical.tect_type is TectType.ACTIVE_SHALLOW


def test_gcmt_to_realisation_all_numeric_public_ids(tmp_path: Path) -> None:
    # A CSV with only numeric PublicIDs must still be looked up by string ID.
    solutions_ffp = tmp_path / "solutions.csv"
    SOLUTIONS[SOLUTIONS["PublicID"] == "2103645"].to_csv(solutions_ffp, index=False)
    realisation_ffp = tmp_path / "realisation.json"

    gcmt_to_realisation.gcmt_to_realisation(
        "2103645",
        DefaultsVersion.v24_2_2_1,
        realisation_ffp,
        gcmt_to_realisation.SourceType.FINITE_FAULT,
        solution_origin=solutions_ffp,
    )

    assert (
        "2103645"
        in SourceConfig.read_from_realisation(realisation_ffp).source_geometries
    )


INTERFACE = focal_mechanism.TectonicType.INTERFACE
CRUSTAL = focal_mechanism.TectonicType.CRUSTAL
SLAB = focal_mechanism.TectonicType.SLAB
LEONARD = magnitude_scaling.ScalingRelation.LEONARD2014


@pytest.mark.parametrize(
    ("event_id", "tectonic_type", "scaling_relation", "expected_type", "relation"),
    [
        ("2103645", None, None, INTERFACE, "contreras_interface2017"),
        ("2016p858000", None, None, CRUSTAL, LEONARD),
        ("2017p795065", None, None, SLAB, "contreras_slab2020"),
        # An explicit tectonic type drives the overrides too.
        ("2103645", CRUSTAL, None, CRUSTAL, LEONARD),
        # An explicit scaling relation wins, and leaves the overrides alone.
        ("2103645", None, LEONARD, INTERFACE, LEONARD),
    ],
)
def test_gcmt_to_realisation_source_defaults(
    tmp_path: Path,
    event_id: str,
    tectonic_type: focal_mechanism.TectonicType | None,
    scaling_relation: magnitude_scaling.ScalingRelation | None,
    expected_type: focal_mechanism.TectonicType,
    relation: str,
) -> None:
    """The tectonic type picks the scaling relation and the source's own defaults."""
    solutions_ffp = tmp_path / "solutions.csv"
    SOLUTIONS.to_csv(solutions_ffp, index=False)
    realisation_ffp = tmp_path / "realisation.json"

    with patch.object(
        magnitude_scaling,
        "magnitude_to_length_width",
        wraps=magnitude_scaling.magnitude_to_length_width,
    ) as scaling:
        gcmt_to_realisation.gcmt_to_realisation(
            event_id,
            DefaultsVersion.v24_2_2_1,
            realisation_ffp,
            gcmt_to_realisation.SourceType.FINITE_FAULT,
            scaling_relation=scaling_relation,
            tectonic_type=tectonic_type,
            solution_origin=solutions_ffp,
        )

    assert scaling.call_args.args[0] == relation
    depth_km = SOLUTIONS.loc[SOLUTIONS["PublicID"] == event_id, "CD"].item()
    overrides = defaults.source_overrides(
        DefaultsVersion.v24_2_2_1, expected_type.value, depth_km
    )
    realisation = json.loads(realisation_ffp.read_text())
    # Crustal events write no more sections than before there were overrides.
    assert set(realisation) == {
        "metadata",
        "sources",
        "rupture_propagation",
        "magnitudes",
        "rakes",
        "empirical",
        "log_trail",
        *overrides,
    }
    # Each overridden section is the defaults, with the source's own values as its
    # segment table.
    for config in (RuptureGenerationConfig, RuptureVelocity, HFConfig):
        if config._config_key in overrides:
            assert config.read_from_realisation(realisation_ffp) == dataclasses.replace(
                config.read_from_defaults(DefaultsVersion.v24_2_2_1),
                segments={event_id: overrides[config._config_key]},
            )
    # `bb` holds for the whole event, and takes the source's values as its own.
    assert BroadbandParameters.read_from_realisation_or_defaults(
        realisation_ffp, DefaultsVersion.v24_2_2_1
    ) == dataclasses.replace(
        BroadbandParameters.read_from_defaults(DefaultsVersion.v24_2_2_1),
        **overrides.get("bb", {}),
    )


def test_gcmt_to_realisation_warns_below_scaling_range(tmp_path: Path) -> None:
    """A slab event below Contreras' magnitude range is extrapolated, with a warning."""
    solutions_ffp = tmp_path / "solutions.csv"
    SOLUTIONS.to_csv(solutions_ffp, index=False)

    with pytest.warns(UserWarning, match="out of range"):
        gcmt_to_realisation.gcmt_to_realisation(
            "2017p795065",
            DefaultsVersion.v24_2_2_1,
            tmp_path / "realisation.json",
            gcmt_to_realisation.SourceType.FINITE_FAULT,
            solution_origin=solutions_ffp,
        )


@pytest.mark.parametrize(
    "hypocentre_option",
    [
        {"shypo": 0.1},
        {"dhypo": 0.2},
        {"lat_hypo": -42.69},
        {"lon_hypo": 173.02},
    ],
)
def test_gcmt_to_realisation_rejects_lone_hypocentre_option(
    tmp_path: Path, hypocentre_option: dict[str, float]
) -> None:
    """Half of a hypocentre pair is rejected rather than silently ignored."""
    solutions_ffp = tmp_path / "solutions.csv"
    SOLUTIONS.to_csv(solutions_ffp, index=False)
    realisation_ffp = tmp_path / "realisation.json"

    with pytest.raises(typer.BadParameter, match="must be given together"):
        gcmt_to_realisation.gcmt_to_realisation(
            "2016p858000",
            DefaultsVersion.v24_2_2_1,
            realisation_ffp,
            gcmt_to_realisation.SourceType.FINITE_FAULT,
            solution_origin=solutions_ffp,
            shypo=hypocentre_option.get("shypo"),
            dhypo=hypocentre_option.get("dhypo"),
            lat_hypo=hypocentre_option.get("lat_hypo"),
            lon_hypo=hypocentre_option.get("lon_hypo"),
        )

    assert not realisation_ffp.exists()


USGS_EVENT_FFP = Path(__file__).parent / "data" / "usgs_us20003k7a.geojson"
"""The 2015 Illapel, Chile, earthquake from the USGS event service, trimmed to
its moment tensors. The preferred one is the USGS W-phase solution."""


USGS_TENSOR_ONLY_EVENT_FFP = Path(__file__).parent / "data" / "usgs_ci38457511.geojson"
"""The 2019 Ridgecrest, California, earthquake from the USGS event service,
trimmed to its moment tensors. The preferred one, from the Southern California
Seismic Network, gives the tensor without nodal planes."""


def usgs_event(ffp: Path = USGS_EVENT_FFP) -> dict:
    """A recorded USGS event, a fresh copy for each test to change."""
    return json.loads(ffp.read_text())


def same_plane(plane: NodalPlane, expected: NodalPlane, tolerance: float) -> bool:
    """Whether two nodal planes agree to within a tolerance in degrees."""
    return all(
        abs((x - y + 180) % 360 - 180) <= tolerance
        for x, y in zip(plane, expected, strict=True)
    )


def same_planes(
    planes: tuple[NodalPlane, NodalPlane],
    expected: tuple[NodalPlane, NodalPlane],
    tolerance: float,
) -> bool:
    """Whether two pairs of nodal planes are the same, in either order."""
    first, second = planes
    return (
        same_plane(first, expected[0], tolerance)
        and same_plane(second, expected[1], tolerance)
    ) or (
        same_plane(first, expected[1], tolerance)
        and same_plane(second, expected[0], tolerance)
    )


@pytest.mark.parametrize("ffp", [USGS_EVENT_FFP, USGS_TENSOR_ONLY_EVENT_FFP])
def test_nodal_planes_from_tensor(ffp: Path) -> None:
    """Each product's tensor gives its published nodal planes, to their rounding."""
    products = usgs_event(ffp)["properties"]["products"]["moment-tensor"]
    with_planes = [
        product["properties"]
        for product in products
        if "nodal-plane-1-strike" in product["properties"]
    ]
    assert with_planes
    for properties in with_planes:
        tensor = {
            component: float(properties[f"tensor-m{component}"])
            for component in gcmt_to_realisation.USGS_TENSOR_COMPONENTS
        }
        nodal_plane_1, nodal_plane_2 = (
            NodalPlane(
                *(
                    float(properties[f"nodal-plane-{i}-{key}"])
                    for key in ("strike", "dip", "rake")
                )
            )
            for i in (1, 2)
        )
        assert same_planes(
            gcmt_to_realisation.nodal_planes_from_tensor(tensor),
            (nodal_plane_1, nodal_plane_2),
            tolerance=0.6,
        )


@pytest.mark.parametrize(
    ("strike", "dip", "rake"),
    [(30.0, 60.0, 90.0), (200.0, 45.0, -90.0), (310.0, 85.0, 5.0), (90.0, 20.0, 120.0)],
)
def test_nodal_planes_from_tensor_round_trip(
    strike: float, dip: float, rake: float
) -> None:
    """A double couple's tensor (Aki & Richards, box 4.4) gives back its plane."""
    phi, delta, lam = np.radians([strike, dip, rake])
    sin, cos = np.sin, np.cos
    m_xx = -(
        sin(delta) * cos(lam) * sin(2 * phi) + sin(2 * delta) * sin(lam) * sin(phi) ** 2
    )
    m_xy = sin(delta) * cos(lam) * cos(2 * phi) + 0.5 * sin(2 * delta) * sin(lam) * sin(
        2 * phi
    )
    m_xz = -(cos(delta) * cos(lam) * cos(phi) + cos(2 * delta) * sin(lam) * sin(phi))
    m_yy = (
        sin(delta) * cos(lam) * sin(2 * phi) - sin(2 * delta) * sin(lam) * cos(phi) ** 2
    )
    m_yz = -(cos(delta) * cos(lam) * sin(phi) - cos(2 * delta) * sin(lam) * cos(phi))
    m_zz = sin(2 * delta) * sin(lam)
    # (north, east, down) to (up, south, east).
    tensor = {
        "rr": m_zz,
        "tt": m_xx,
        "pp": m_yy,
        "rt": m_xz,
        "rp": -m_yz,
        "tp": -m_xy,
    }

    planes = gcmt_to_realisation.nodal_planes_from_tensor(tensor)

    assert any(
        same_plane(plane, NodalPlane(strike, dip, rake), 1e-6) for plane in planes
    )


def usgs_response(status_code: int, body: dict | str) -> requests.Response:
    """A response of the USGS event service."""
    response = requests.Response()
    response.status_code = status_code
    response._content = (json.dumps(body) if isinstance(body, dict) else body).encode()
    return response


def test_usgs_solution_from_geojson() -> None:
    """The preferred moment tensor's centroid, moment and nodal planes are read."""
    solution = gcmt_to_realisation.usgs_solution_from_geojson(usgs_event())

    assert solution == gcmt_to_realisation.CMTSolution(
        latitude=-31.38,
        longitude=-71.77,
        centroid_depth=25.5,
        moment=3.19e21,
        nodal_plane_1=NodalPlane(180.0, 71.0, 92.0),
        nodal_plane_2=NodalPlane(353.0, 19.0, 83.0),
    )


def test_usgs_solution_reads_slip_as_rake_and_hypocentre_without_centroid() -> None:
    event = usgs_event()
    properties = event["properties"]["products"]["moment-tensor"][0]["properties"]
    properties["nodal-plane-1-slip"] = properties.pop("nodal-plane-1-rake")
    for key in ("derived-latitude", "derived-longitude", "derived-depth"):
        del properties[key]

    solution = gcmt_to_realisation.usgs_solution_from_geojson(event)

    assert solution.nodal_plane_1 == NodalPlane(180.0, 71.0, 92.0)
    assert (solution.latitude, solution.longitude, solution.centroid_depth) == (
        -31.5729,
        -71.6744,
        22.44,
    )


def test_usgs_solution_without_moment_tensor() -> None:
    event = usgs_event()
    del event["properties"]["products"]["moment-tensor"]

    with pytest.raises(typer.BadParameter, match="has no moment tensor"):
        gcmt_to_realisation.usgs_solution_from_geojson(event)


def test_usgs_solution_without_nodal_planes() -> None:
    event = usgs_event()
    del event["properties"]["products"]["moment-tensor"][0]["properties"][
        "nodal-plane-2-dip"
    ]

    with pytest.raises(typer.BadParameter, match="us_20003k7a_mww.*nodal-plane-2-dip"):
        gcmt_to_realisation.usgs_solution_from_geojson(event)


def test_gcmt_to_realisation_from_usgs(tmp_path: Path) -> None:
    """A realisation outside New Zealand from the USGS event, classified globally."""
    realisation_ffp = tmp_path / "realisation.json"

    with patch.object(
        gcmt_to_realisation.requests,
        "get",
        return_value=usgs_response(200, usgs_event()),
    ) as get:
        gcmt_to_realisation.gcmt_to_realisation(
            "us20003k7a",
            DefaultsVersion.v24_2_2_1,
            realisation_ffp,
            gcmt_to_realisation.SourceType.FINITE_FAULT,
            catalogue=gcmt_to_realisation.Catalogue.USGS,
            crs=pyproj.CRS.from_epsg(32719),
            region="global",
        )

    assert get.call_args.kwargs["params"] == {
        "eventid": "us20003k7a",
        "format": "geojson",
    }
    metadata = RealisationMetadata.read_from_realisation(realisation_ffp)
    assert (metadata.name, metadata.tag, metadata.region) == (
        "us20003k7a",
        "usgs",
        "global",
    )
    # The megathrust: the interface, on the shallow-dipping plane.
    empirical = EmpiricalParameters.read_from_realisation(realisation_ffp)
    assert empirical.tect_type is TectType.SUBDUCTION_INTERFACE
    fault = SourceConfig.read_from_realisation(realisation_ffp).source_geometries[
        "us20003k7a"
    ]
    assert isinstance(fault, sources.Fault)
    (plane,) = fault.planes
    assert plane.crs == pyproj.CRS.from_epsg(32719)
    assert plane.strike == pytest.approx(353.0, abs=0.5)
    assert plane.dip == pytest.approx(19.0, abs=0.5)
    assert Rakes.read_from_realisation(realisation_ffp).rakes["us20003k7a"] == 83.0
    assert Magnitudes.read_from_realisation(realisation_ffp).magnitudes[
        "us20003k7a"
    ] == pytest.approx(moment.moment_to_magnitude(3.19e21, bold_m=True))


@pytest.mark.parametrize(
    ("status_code", "body"),
    [
        (404, ""),
        (409, "Error 409: Conflict\n\nThe requested event has been deleted."),
    ],
)
def test_gcmt_to_realisation_unknown_usgs_event(
    tmp_path: Path, status_code: int, body: str
) -> None:
    realisation_ffp = tmp_path / "realisation.json"

    with (
        patch.object(
            gcmt_to_realisation.requests,
            "get",
            return_value=usgs_response(status_code, body),
        ),
        pytest.raises(typer.BadParameter, match=f"HTTP {status_code}"),
    ):
        gcmt_to_realisation.gcmt_to_realisation(
            "us0000none",
            DefaultsVersion.v24_2_2_1,
            realisation_ffp,
            gcmt_to_realisation.SourceType.FINITE_FAULT,
            catalogue=gcmt_to_realisation.Catalogue.USGS,
        )

    assert not realisation_ffp.exists()


def test_gcmt_to_realisation_rejects_solution_origin_for_usgs(tmp_path: Path) -> None:
    solutions_ffp = tmp_path / "solutions.csv"
    SOLUTIONS.to_csv(solutions_ffp, index=False)

    with pytest.raises(typer.BadParameter, match="only for the geonet catalogue"):
        gcmt_to_realisation.gcmt_to_realisation(
            "2016p858000",
            DefaultsVersion.v24_2_2_1,
            tmp_path / "realisation.json",
            gcmt_to_realisation.SourceType.FINITE_FAULT,
            catalogue=gcmt_to_realisation.Catalogue.USGS,
            solution_origin=solutions_ffp,
        )


def test_gcmt_to_realisation_geonet_tag(tmp_path: Path) -> None:
    solutions_ffp = tmp_path / "solutions.csv"
    SOLUTIONS.to_csv(solutions_ffp, index=False)
    realisation_ffp = tmp_path / "realisation.json"

    gcmt_to_realisation.gcmt_to_realisation(
        "2016p858000",
        DefaultsVersion.v24_2_2_1,
        realisation_ffp,
        gcmt_to_realisation.SourceType.FINITE_FAULT,
        solution_origin=solutions_ffp,
    )

    assert RealisationMetadata.read_from_realisation(realisation_ffp).tag == "gcmt"


@pytest.mark.parametrize(
    ("region", "expected"),
    [("nz", "nz"), ("global", "global"), ("chile_square", "global")],
)
def test_classifier_region(region: str, expected: str) -> None:
    """A region source_modelling has no data for uses the global classifier."""
    assert gcmt_to_realisation.classifier_region(region) == expected


def test_gcmt_to_realisation_from_usgs_tensor_only(tmp_path: Path) -> None:
    """A preferred moment tensor without nodal planes is used, through its tensor."""
    realisation_ffp = tmp_path / "realisation.json"

    with patch.object(
        gcmt_to_realisation.requests,
        "get",
        return_value=usgs_response(200, usgs_event(USGS_TENSOR_ONLY_EVENT_FFP)),
    ):
        gcmt_to_realisation.gcmt_to_realisation(
            "ci38457511",
            DefaultsVersion.v24_2_2_1,
            realisation_ffp,
            gcmt_to_realisation.SourceType.FINITE_FAULT,
            catalogue=gcmt_to_realisation.Catalogue.USGS,
            crs=pyproj.CRS.from_epsg(32611),
            region="global",
        )

    empirical = EmpiricalParameters.read_from_realisation(realisation_ffp)
    assert empirical.tect_type is TectType.ACTIVE_SHALLOW
    # The preferred (SCSN) moment, not the larger W-phase one.
    assert Magnitudes.read_from_realisation(realisation_ffp).magnitudes[
        "ci38457511"
    ] == pytest.approx(moment.moment_to_magnitude(2.711e19, bold_m=True))
    fault = SourceConfig.read_from_realisation(realisation_ffp).source_geometries[
        "ci38457511"
    ]
    assert isinstance(fault, sources.Fault)
    (plane,) = fault.planes
    # A near-vertical strike-slip fault, on one of the two planes.
    assert plane.dip > 80.0
    assert min(abs(plane.strike - 230.8), abs(plane.strike - 322.0)) < 0.5
