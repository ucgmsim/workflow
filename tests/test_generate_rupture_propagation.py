"""Tests for `generate-rupture-propagation`."""

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from source_modelling import sources
from workflow.realisations import RupturePropagationConfig, SourceConfig
from workflow.scripts import generate_rupture_propagation


def _write_one_plane_realisation(realisation_ffp: Path) -> None:
    """Write a realisation with a single plane named ``A``."""
    plane = sources.Point.from_lat_lon_depth(
        np.array([-43.0, 172.0, 10000.0]),
        length_m=1000,
        width_m=1000,
        strike=90.0,
        dip=45.0,
        dip_dir=180.0,
    )
    SourceConfig({"A": plane}).write_to_realisation(realisation_ffp)


@pytest.mark.parametrize("option", [["--shypo", "0.1"], ["--dhypo", "0.2"]])
def test_lone_hypocentre_option_is_rejected(tmp_path: Path, option: list[str]) -> None:
    """Half of a hypocentre pair is rejected rather than silently ignored."""
    realisation_ffp = tmp_path / "realisation.json"
    _write_one_plane_realisation(realisation_ffp)

    result = CliRunner().invoke(
        generate_rupture_propagation.app, [str(realisation_ffp), "A", *option]
    )

    assert result.exit_code != 0
    assert "must be given together" in result.output
    assert "rupture_propagation" not in json.loads(realisation_ffp.read_text())


def test_both_hypocentre_options_are_written(tmp_path: Path) -> None:
    """Giving both coordinates writes exactly that hypocentre."""
    realisation_ffp = tmp_path / "realisation.json"
    _write_one_plane_realisation(realisation_ffp)

    result = CliRunner().invoke(
        generate_rupture_propagation.app,
        [str(realisation_ffp), "A", "--shypo", "0.1", "--dhypo", "0.2"],
    )

    assert result.exit_code == 0, result.output
    hypocentre = RupturePropagationConfig.read_from_realisation(
        realisation_ffp
    ).hypocentre
    np.testing.assert_allclose(hypocentre, [0.1, 0.2])
