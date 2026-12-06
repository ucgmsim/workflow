import dataclasses
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
import typer

from gm_models.constants import TectType
from source_modelling import focal_mechanism, magnitude_scaling, sources
from workflow import defaults
from workflow.defaults import DefaultsVersion
from workflow.realisations import (
    BroadbandParameters,
    EmpiricalParameters,
    HFConfig,
    Rakes,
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
