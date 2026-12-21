# NOTE: this fix contains tests that mirror the Realisations wiki. If
# these tests fail, you should update the wiki if necesary to ensure
# it stays consistent with the codebase.
import dataclasses
import json
import struct
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import schema

from IM import im_calculation
from site_calculation.backarc import BackarcModel
from source_modelling import magnitude_scaling, rupture_propagation, sources
from workflow import bounding_box, crs, defaults, realisations, schemas
from workflow.realisations import SourceConfig, SW4Command


def test_bounding_box_example(tmp_path: Path) -> None:
    domain_parameters = realisations.DomainParameters(
        domain=bounding_box.BoundingBox.from_centroid_bearing_extents(
            centroid=np.array([-43.53092, 172.63701]),
            bearing=45.0,
            extent_x=100.0,
            extent_y=100.0,
        ),
        depth=40.0,
        duration=60.0,
    )
    realisation_ffp = tmp_path / "realisation.json"
    domain_parameters.write_to_realisation(realisation_ffp)
    with open(realisation_ffp, "r") as realisation_handle:
        assert json.load(realisation_handle) == {
            "domain": {
                "domain": [
                    {"latitude": -43.524793866326725, "longitude": 171.76204128885567},
                    {"latitude": -44.16756820707226, "longitude": 172.63312824122775},
                    {"latitude": -43.53034935969409, "longitude": 173.51210368762364},
                    {"latitude": -42.894200350955856, "longitude": 172.64076673694242},
                ],
                "depth": 40.0,
                "duration": 60.0,
                "crs": "EPSG:2193",
            }
        }
    domain_parameters_read = realisations.DomainParameters.read_from_realisation(
        realisation_ffp
    )
    assert domain_parameters_read.depth == domain_parameters.depth
    assert domain_parameters_read.duration == domain_parameters.duration
    assert (
        domain_parameters_read.domain.corners == domain_parameters.domain.corners
    ).all()


def test_domain_parameters_discretisation() -> None:
    """Test domain parameter discretisation to nx, ny, nz"""
    domain_parameters = realisations.DomainParameters(
        domain=bounding_box.BoundingBox.from_centroid_bearing_extents(
            centroid=np.array([-43.53092, 172.63701]),
            bearing=0.0,
            extent_x=100.0,
            extent_y=100.0,
        ),
        depth=40.0,
        duration=60.0,
    )
    assert domain_parameters.nx(0.1) == 1000
    assert domain_parameters.ny(0.1) == 1000
    assert domain_parameters.nz(0.1) == 400

    domain_parameters = realisations.DomainParameters(
        domain=bounding_box.BoundingBox.from_centroid_bearing_extents(
            centroid=np.array([-43.53092, 172.63701]),
            bearing=0.0,
            extent_x=100.5,
            extent_y=100.5,
        ),
        depth=40.5,
        duration=60.0,
    )
    # NOTE: different behaviour to round()
    assert domain_parameters.nx(1) == 101
    assert domain_parameters.ny(1) == 101
    assert domain_parameters.nz(1) == 41

    domain_parameters = realisations.DomainParameters(
        domain=bounding_box.BoundingBox.from_centroid_bearing_extents(
            centroid=np.array([-43.53092, 172.63701]),
            bearing=0.0,
            extent_x=100.04,
            extent_y=100.09,
        ),
        depth=40.03,
        duration=60.0,
    )

    assert domain_parameters.nx(0.1) == 1000
    assert domain_parameters.ny(0.1) == 1001
    assert domain_parameters.nz(0.1) == 400


def test_srf_config_example(tmp_path: Path) -> None:
    domain_parameters = realisations.DomainParameters(
        domain=bounding_box.BoundingBox.from_centroid_bearing_extents(
            centroid=np.array([-43.53092, 172.63701]),
            bearing=45.0,
            extent_x=100.0,
            extent_y=100.0,
        ),
        depth=40.0,
        duration=60.0,
    )
    srf_config = realisations.SRFConfig(
        resolution=0.1,
        dt=0.005,
        point_source_params=schemas.PointSourceParams(
            stype=schemas.Stype.cos,
            risetime=0.5,
            risetimefac=1.0,
            risetimedep=0.0,
            inittime=0.0,
        ),
        side_taper=0.02,
        bot_taper=0.02,
        top_taper=0.0,
        alpha_rough=0.0,
        gwid=[],
        rvfac_seg=[],
        seg_delay=False,
        slip_sigma=1.0,
        risetime_coef=1.6,
        ymag_exponent=None,
        xmag_exponent=None,
        kx_corner=None,
        ky_corner=None,
        beta_asp=0.3,
        beta_deep=0.13,
        beta_mid=0.13,
        beta_mid_depth=6.5,
        beta_mid_depth_range=1.5,
        beta_shal=0.5,
        beta_shal_depth=2.0,
        beta_shal_depth_range=1.0,
        beta_subevt=0.1,
        deep_risetimedep=17.5,
        deep_risetimedep_range=2.5,
        deep_risetimefac=2.0,
        risetimedep=6.5,
        risetimedep_range=1.5,
        risetimefac=2.0,
        rt_rand=0.0,
        rt_scalefac=1.0,
        stype=None,
        hyb_corlen_deep_wt_end=1.0,
        hyb_corlen_deep_wt_start=0.0,
        hyb_corlen_dep=6.5,
        hyb_corlen_dep_range=1.5,
        hyb_corlen_fac=2.0,
        hyb_corlen_flag=False,
        hyb_corlen_kmodel=schemas.KModel.SUZUKI,
        hyb_corlen_shal_wt_end=0.0,
        hyb_corlen_shal_wt_start=1.0,
        hyb_corlen_side_taper=0.08,
        fdrup_scale_slip=False,
        fdrup_time=False,
        rupture_delay=0.0,
        rvfmax=1.414,
        rvfmin=0.25,
        truncate_zero_slip=True,
        slip_water_level=None,
        rake_sigma=15.0,
        fractal_rake=False,
        tsfac1_scor=0.8,
        tsfac1_sigma=1.0,
        tsfac2_lambda_max=5.0,
        tsfac2_lambda_min=None,
        tsfac2_scor=0.5,
        tsfac2_sigma=1.0,
        tsfac_bzero=-0.1,
        tsfac_coef=1.1,
        tsfac_main=None,
        tsfac_slope=-0.5,
        circular_average=False,
        kmodel=schemas.KModel.MAI,
        kord=4,
        magC=6.3,
        mag_area_Acoef=None,
        mag_area_Bcoef=None,
        mai_wt=0.5,
        modified_corners=False,
        somerville_wt=0.5,
        stretch_kcorner=False,
        use_gaus=True,
        use_median_mag=False,
        lambda_max=None,
        lambda_min=None,
        wavelength_max=None,
        wavelength_min=None,
        asp_taper_fac=0.05,
        extend_fac=None,
        flen_max=None,
        fwid_max=None,
        moment_fraction=None,
        perturb_subfault_location=True,
        rand_rake_degs=60.0,
        rtime1_depth=2.0,
        rtime1_depth_range=1.0,
        rtime1_scor=0.8,
        rtime1_sigma=0.85,
        rtime2_scor=0.5,
        rtime2slip_exp=0.5,
        rtime_rand=None,
        set_rake=None,
        svr_wt=0.0,
        target_savg=None,
        use_Mw=True,
        aseis_flag=False,
        aseis_smooth=False,
        aseis_dep=10.0,
        aseis_fac=None,
        xshift=0.0,
        yshift=0.0,
        read_erf=False,
        read_gsf=False,
        srf_version="1.0",
        write_gsf=False,
        write_srf=False,
        dump_last_seed=False,
        print_command=False,
        print_seed=False,
    )

    realisation_ffp = tmp_path / "realisation.json"
    domain_parameters.write_to_realisation(realisation_ffp)
    srf_config.write_to_realisation(realisation_ffp)
    with open(realisation_ffp, "r") as realisation_handle:
        assert json.load(realisation_handle) == {
            "domain": {
                "domain": [
                    {"latitude": -43.524793866326725, "longitude": 171.76204128885567},
                    {"latitude": -44.16756820707226, "longitude": 172.63312824122775},
                    {"latitude": -43.53034935969409, "longitude": 173.51210368762364},
                    {"latitude": -42.894200350955856, "longitude": 172.64076673694242},
                ],
                "depth": 40.0,
                "duration": 60.0,
                "crs": "EPSG:2193",
            },
            "srf": {
                "resolution": 0.1,
                "dt": 0.005,
                "point_source_params": {
                    "stype": "cos",
                    "risetime": 0.5,
                    "risetimefac": 1.0,
                    "risetimedep": 0.0,
                    "inittime": 0.0,
                },
                "side_taper": 0.02,
                "bot_taper": 0.02,
                "top_taper": 0.0,
                "alpha_rough": 0.0,
                "slip_sigma": 1.0,
                "risetime_coef": 1.6,
                "gwid": [],
                "rvfac_seg": [],
                "seg_delay": False,
                "ymag_exponent": None,
                "xmag_exponent": None,
                "kx_corner": None,
                "ky_corner": None,
                "beta_asp": 0.3,
                "beta_deep": 0.13,
                "beta_mid": 0.13,
                "beta_mid_depth": 6.5,
                "beta_mid_depth_range": 1.5,
                "beta_shal": 0.5,
                "beta_shal_depth": 2.0,
                "beta_shal_depth_range": 1.0,
                "beta_subevt": 0.1,
                "deep_risetimedep": 17.5,
                "deep_risetimedep_range": 2.5,
                "deep_risetimefac": 2.0,
                "risetimedep": 6.5,
                "risetimedep_range": 1.5,
                "risetimefac": 2.0,
                "rt_rand": 0.0,
                "rt_scalefac": 1.0,
                "stype": None,
                "hyb_corlen_deep_wt_end": 1.0,
                "hyb_corlen_deep_wt_start": 0.0,
                "hyb_corlen_dep": 6.5,
                "hyb_corlen_dep_range": 1.5,
                "hyb_corlen_fac": 2.0,
                "hyb_corlen_flag": False,
                "hyb_corlen_kmodel": schemas.KModel.SUZUKI,
                "hyb_corlen_shal_wt_end": 0.0,
                "hyb_corlen_shal_wt_start": 1.0,
                "hyb_corlen_side_taper": 0.08,
                "fdrup_scale_slip": False,
                "fdrup_time": False,
                "rupture_delay": 0.0,
                "rvfmax": 1.414,
                "rvfmin": 0.25,
                "truncate_zero_slip": True,
                "slip_water_level": None,
                "rake_sigma": 15.0,
                "fractal_rake": False,
                "tsfac1_scor": 0.8,
                "tsfac1_sigma": 1.0,
                "tsfac2_lambda_max": 5.0,
                "tsfac2_lambda_min": None,
                "tsfac2_scor": 0.5,
                "tsfac2_sigma": 1.0,
                "tsfac_bzero": -0.1,
                "tsfac_coef": 1.1,
                "tsfac_main": None,
                "tsfac_slope": -0.5,
                "circular_average": False,
                "kmodel": 2,
                "kord": 4,
                "magC": 6.3,
                "mag_area_Acoef": None,
                "mag_area_Bcoef": None,
                "mai_wt": 0.5,
                "modified_corners": False,
                "somerville_wt": 0.5,
                "stretch_kcorner": False,
                "use_gaus": True,
                "use_median_mag": False,
                "lambda_max": None,
                "lambda_min": None,
                "wavelength_max": None,
                "wavelength_min": None,
                "asp_taper_fac": 0.05,
                "extend_fac": None,
                "flen_max": None,
                "fwid_max": None,
                "moment_fraction": None,
                "perturb_subfault_location": True,
                "rand_rake_degs": 60.0,
                "rtime1_depth": 2.0,
                "rtime1_depth_range": 1.0,
                "rtime1_scor": 0.8,
                "rtime1_sigma": 0.85,
                "rtime2_scor": 0.5,
                "rtime2slip_exp": 0.5,
                "rtime_rand": None,
                "set_rake": None,
                "svr_wt": 0.0,
                "target_savg": None,
                "use_Mw": True,
                "aseis_flag": False,
                "aseis_smooth": False,
                "aseis_dep": 10.0,
                "aseis_fac": None,
                "xshift": 0.0,
                "yshift": 0.0,
                "read_erf": False,
                "read_gsf": False,
                "srf_version": "1.0",
                "write_gsf": False,
                "write_srf": False,
                "dump_last_seed": False,
                "print_command": False,
                "print_seed": False,
            },
        }

    assert realisations.SRFConfig.read_from_realisation(realisation_ffp) == srf_config


def test_bad_config_key(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad_domain_parameters.json"
    bad_json.write_text(
        json.dumps(
            {
                "not the correct domain key": {
                    "domain": [
                        {
                            "latitude": -43.524793866326725,
                            "longitude": 171.76204128885567,
                        },
                        {
                            "latitude": -42.894200350955856,
                            "longitude": 172.64076673694242,
                        },
                        {
                            "latitude": -43.53034935969409,
                            "longitude": 173.51210368762364,
                        },
                        {
                            "latitude": -44.16756820707226,
                            "longitude": 172.63312824122775,
                        },
                    ],
                    "depth": 40.0,
                    "duration": 60.0,
                }
            }
        )
    )
    with pytest.raises(realisations.RealisationParseError):
        realisations.DomainParameters.read_from_realisation(bad_json)


def test_metadata(tmp_path: Path) -> None:
    metadata = realisations.RealisationMetadata(
        name="consecutive write test",
        version="1",
        defaults_version=defaults.DefaultsVersion.v24_2_2_1,
    )
    realisation_ffp = tmp_path / "realisation.json"
    metadata.write_to_realisation(realisation_ffp)
    with open(realisation_ffp, "r") as realisation_handle:
        assert json.load(realisation_handle) == {
            "metadata": {
                "name": "consecutive write test",
                "version": "1",
                "defaults_version": "24.2.2.1",
                "tag": None,
                "event_time": None,
                "region": "nz",
            },
        }

    assert (
        realisations.RealisationMetadata.read_from_realisation(realisation_ffp)
        == metadata
    )


def test_metadata_event_time_round_trips_as_iso_8601(tmp_path: Path) -> None:
    metadata = realisations.RealisationMetadata(
        name="Darfield",
        version="1",
        defaults_version=defaults.DefaultsVersion.v24_2_2_1,
        event_time=datetime(2010, 9, 3, 16, 35, 46, tzinfo=UTC),
    )
    realisation_ffp = tmp_path / "realisation.json"
    metadata.write_to_realisation(realisation_ffp)

    assert (
        json.loads(realisation_ffp.read_text())["metadata"]["event_time"]
        == "2010-09-03T16:35:46+00:00"
    )
    assert (
        realisations.RealisationMetadata.read_from_realisation(realisation_ffp)
        == metadata
    )


def test_metadata_without_event_time_reads_as_none() -> None:
    """Realisations written before `event_time` existed still load."""
    metadata = realisations.RealisationMetadata.from_dict(
        {"name": "old", "version": "1", "defaults_version": "24.2.2.1"}
    )
    assert metadata.event_time is None


@pytest.mark.parametrize("event_time", ["2010-09-03T16:35:46", "not a time"])
def test_metadata_event_time_needs_a_timezone_aware_timestamp(event_time: str) -> None:
    with pytest.raises(schema.SchemaError):
        realisations.RealisationMetadata.from_dict(
            {
                "name": "Darfield",
                "version": "1",
                "defaults_version": "24.2.2.1",
                "event_time": event_time,
            }
        )


def test_velocity_model(tmp_path: Path) -> None:
    velocity_model = realisations.VelocityModelParameters(
        min_vs=1.0,
        version="2.06",
        topo_type="SQUASHED_TAPERED",
        ds_multiplier=1.2,
        vs30=300.0,
        fault_buffer=2000.0,
        s_wave_velocity=3500.0,
        rrup_interpolants=np.ones(shape=(2, 2), dtype=np.float32),
    )
    realisation_ffp = tmp_path / "realisation.json"
    velocity_model.write_to_realisation(realisation_ffp)
    with open(realisation_ffp, "r") as realisation_handle:
        assert json.load(realisation_handle) == {
            "velocity_model": {
                "min_vs": 1.0,
                "version": "2.06",
                "topo_type": "SQUASHED_TAPERED",
                "ds_multiplier": 1.2,
                "vs30": 300.0,
                "fault_buffer": 2000.0,
                "s_wave_velocity": 3500.0,
                "rrup_interpolants": [[1, 1], [1, 1]],
            }
        }

    assert (
        realisations.VelocityModelParameters.read_from_realisation(
            realisation_ffp
        ).to_dict()
        == velocity_model.to_dict()
    )


def test_rupture_prop_config(tmp_path: Path) -> None:
    rup_prop = realisations.RupturePropagationConfig(
        rupture_causality_tree={"A": None, "B": "A", "C": "B"},
        jump_points={
            "B": rupture_propagation.JumpPair(
                from_point=np.array([0.0, 1.0]), to_point=np.array([0.0, 0.0])
            ),
            "C": rupture_propagation.JumpPair(
                from_point=np.array([0.25, 0.8]), to_point=np.array([0.5, 0.333])
            ),
        },
        hypocentre=np.array([0.0, 0.6]),
    )

    realisation_ffp = tmp_path / "realisation.json"
    rup_prop.write_to_realisation(realisation_ffp)
    with open(realisation_ffp, "r") as realisation_handle:
        assert json.load(realisation_handle) == {
            "rupture_propagation": {
                "rupture_causality_tree": {"A": None, "B": "A", "C": "B"},
                "jump_points": {
                    "B": {
                        "from_point": {"s": 0.0, "d": 1.0},
                        "to_point": {"s": 0.0, "d": 0.0},
                    },
                    "C": {
                        "from_point": {"s": 0.25, "d": 0.8},
                        "to_point": {"s": 0.5, "d": 0.333},
                    },
                },
                "hypocentre": {"s": 0.0, "d": 0.6},
            }
        }
    rupture_prop_config = realisations.RupturePropagationConfig.read_from_realisation(
        realisation_ffp
    )
    assert rupture_prop_config.rupture_causality_tree == {"A": None, "B": "A", "C": "B"}
    assert rupture_prop_config.jump_points["B"].from_point.tolist() == [0.0, 1.0]
    assert rupture_prop_config.jump_points["B"].to_point.tolist() == [0.0, 0.0]
    assert rupture_prop_config.jump_points["C"].from_point.tolist() == [0.25, 0.8]
    assert rupture_prop_config.jump_points["C"].to_point.tolist() == [0.5, 0.333]
    assert rupture_prop_config.hypocentre.tolist() == [0.0, 0.6]


def test_magnitudes(tmp_path: Path) -> None:
    magnitudes = realisations.Magnitudes(
        magnitudes={
            "A": magnitude_scaling.BoldM(6.5),
            "B": magnitude_scaling.BoldM(6.7),
            "C": magnitude_scaling.BoldM(6.9),
        },
    )

    realisation_ffp = tmp_path / "realisation.json"
    magnitudes.write_to_realisation(realisation_ffp)
    with open(realisation_ffp, "r") as realisation_handle:
        assert json.load(realisation_handle) == {
            "magnitudes": {
                "magnitudes": {"A": 6.5, "B": 6.7, "C": 6.9},
            }
        }
    magnitudes = realisations.Magnitudes.read_from_realisation(realisation_ffp)
    assert magnitudes.magnitudes == {"A": 6.5, "B": 6.7, "C": 6.9}


def test_rakes(tmp_path: Path) -> None:
    rakes = realisations.Rakes(
        rakes={"A": 100.0, "B": 67.0, "C": 125.0},
    )

    realisation_ffp = tmp_path / "realisation.json"
    rakes.write_to_realisation(realisation_ffp)
    with open(realisation_ffp, "r") as realisation_handle:
        assert json.load(realisation_handle) == {
            "rakes": {
                "rakes": {"A": 100.0, "B": 67.0, "C": 125.0},
            }
        }
    rakes = realisations.Rakes.read_from_realisation(realisation_ffp)
    assert rakes.rakes == {"A": 100.0, "B": 67.0, "C": 125.0}


def test_rupture_prop_properties() -> None:
    rup_prop = realisations.RupturePropagationConfig(
        rupture_causality_tree={"A": None, "B": "A", "C": "B"},
        jump_points={
            "B": rupture_propagation.JumpPair(
                from_point=np.array([0.0, 1.0]), to_point=np.array([0.0, 0.0])
            ),
            "C": rupture_propagation.JumpPair(
                from_point=np.array([0.25, 0.8]), to_point=np.array([0.5, 0.333])
            ),
        },
        hypocentre=np.array([0.0, 0.6]),
    )
    assert rup_prop.initial_fault == "A"


def test_hf_config(tmp_path: Path) -> None:
    test_realisation = tmp_path / "realisation.json"
    test_realisation.write_text("{}")
    hf_config = realisations.HFConfig.read_from_realisation_or_defaults(
        test_realisation, defaults.DefaultsVersion.v24_2_2_1
    )
    hf_config.write_to_realisation(test_realisation)
    assert realisations.HFConfig.read_from_realisation(test_realisation) == hf_config
    # Test that realisation parameters override defaults.
    hf_config.source["stress_drop_bars"] = 75.0
    hf_config.write_to_realisation(test_realisation)
    assert (
        realisations.HFConfig.read_from_realisation_or_defaults(
            test_realisation, defaults.DefaultsVersion.v24_2_2_1
        )
        == hf_config
    )


def test_emod3d(tmp_path: Path) -> None:
    test_realisation = tmp_path / "realisation.json"
    test_realisation.write_text("{}")
    emod3d = realisations.EMOD3DParameters.read_from_realisation_or_defaults(
        test_realisation, defaults.DefaultsVersion.v24_2_2_1
    )
    emod3d.write_to_realisation(test_realisation)
    assert (
        realisations.EMOD3DParameters.read_from_realisation(test_realisation) == emod3d
    )
    emod3d.write_to_realisation(test_realisation)
    assert (
        realisations.EMOD3DParameters.read_from_realisation_or_defaults(
            test_realisation, defaults.DefaultsVersion.v24_2_2_1
        )
        == emod3d
    )


@pytest.mark.parametrize("backarc_model", [None, BackarcModel.A16_SLAB])
def test_broadband_parameters(
    tmp_path: Path, backarc_model: BackarcModel | None
) -> None:
    test_realisation = tmp_path / "realisation.json"
    broadband_parameters = realisations.BroadbandParameters(
        flo=0.5,
        fmidbot=0.5,
        fmin=0.2,
        fhightop=100.0,
        fmax=101.0,
        site_amp_version=schemas.SiteAmpModel.BA2018,
        backarc_model=backarc_model,
    )
    broadband_parameters.write_to_realisation(test_realisation)
    expected = {
        "flo": 0.5,
        "fmidbot": 0.5,
        "fmin": 0.2,
        "fhightop": 100.0,
        "fmax": 101.0,
        "site_amp_version": "ba2018",
    }
    # Realisations written before the back-arc model existed read and write unchanged.
    if backarc_model:
        expected["backarc_model"] = "a16_slab"
    with open(test_realisation, "r") as realisation_handle:
        assert json.load(realisation_handle) == {"bb": expected}
    assert (
        realisations.BroadbandParameters.read_from_realisation(test_realisation)
        == broadband_parameters
    )


def test_logtrail_init_empty() -> None:
    """Test LogTrail initialization with no log provided."""
    trail = realisations.LogTrail([])
    assert trail.log == []
    assert trail._config_key == "log_trail"


def test_logtrail_init_with_log_entries() -> None:
    """Test LogTrail initialization with a list of LogEntry objects."""
    entry1 = realisations.LogEntry(
        utility="util1", args=["a"], version="1", timestamp=datetime.now(tz=UTC)
    )
    entry2 = realisations.LogEntry(
        utility="util2", args=["b", "c"], timestamp=datetime.now(tz=UTC), version="1"
    )
    trail = realisations.LogTrail(log=[entry1, entry2])
    assert trail.log == [entry1, entry2]


def test_schemas_validate_float() -> None:
    assert schemas.NUMBER.validate(1.0)


def test_schemas_validate_int() -> None:
    assert schemas.NUMBER.validate(1)


def test_schemas_do_not_validate_strings() -> None:
    with pytest.raises(schema.SchemaError):
        schemas.NUMBER.validate("1")


def test_logtrail_init_with_dicts_post_init() -> None:
    """Test LogTrail post_init conversion of dicts to LogEntry objects."""
    log_data = [
        {
            "utility": "util1",
            "args": ["a"],
            "version": "1",
            "timestamp": datetime.now(tz=UTC).isoformat(),
        },
        {
            "utility": "util2",
            "args": ["b"],
            "version": "1",
            "timestamp": datetime.now(tz=UTC).isoformat(),
        },
    ]
    # Pass raw list of dicts
    trail = realisations.LogTrail(log=log_data)  # type: ignore
    assert len(trail.log) == 2
    assert isinstance(trail.log[0], realisations.LogEntry)
    assert isinstance(trail.log[1], realisations.LogEntry)
    assert trail.log[0].utility == "util1"
    assert trail.log[0].args == ["a"]
    assert trail.log[1].utility == "util2"
    assert trail.log[1].args == ["b"]


def test_logtrail_init_with_dict_missing_args() -> None:
    """Test LogTrail post_init handles log entries without 'args' (schema-optional)."""
    log_data = [
        {
            "utility": "util1",
            "version": "1",
            "timestamp": datetime.now(tz=UTC).isoformat(),
        }
    ]
    trail = realisations.LogTrail(log=log_data)  # type: ignore
    assert isinstance(trail.log[0], realisations.LogEntry)
    assert trail.log[0].args == []


def test_logtrail_read_from_realisation_missing_args(tmp_path: Path) -> None:
    """Test reading a realisation with a log entry lacking 'args' does not crash."""
    realisation_ffp = tmp_path / "realisation.json"
    realisation_ffp.write_text(
        json.dumps(
            {
                "log_trail": {
                    "log": [
                        {
                            "utility": "x",
                            "version": "1",
                            "timestamp": "2024-01-01T00:00:00",
                        }
                    ]
                }
            }
        )
    )
    trail = realisations.LogTrail.read_from_realisation(realisation_ffp)
    assert trail.log[0].args == []


def test_logtrail_log_entry_method() -> None:
    """Test adding an entry using the log_entry method."""
    trail = realisations.LogTrail([])
    trail.log_entry("my_util", ["--flag", "value"])
    assert len(trail.log) == 1
    assert isinstance(trail.log[0], realisations.LogEntry)
    assert trail.log[0].utility == "my_util"
    assert trail.log[0].args == ["--flag", "value"]
    assert isinstance(trail.log[0].timestamp, datetime)


def test_logtrail_to_dict() -> None:
    """Test converting LogTrail to a dictionary."""
    ts = datetime.now(tz=UTC)
    entry1 = realisations.LogEntry(
        utility="util1", args=["a"], version="1", timestamp=ts
    )
    entry2 = realisations.LogEntry(
        utility="util2", args=["b", "c"], timestamp=ts, version="1"
    )
    trail = realisations.LogTrail(log=[entry1, entry2])
    trail_dict = trail.to_dict()

    assert isinstance(trail_dict, dict)
    assert "log" in trail_dict
    assert len(trail_dict["log"]) == 2
    # Check if realisations.LogEntry objects were converted back to dicts with ISO timestamps
    assert isinstance(trail_dict["log"][0], dict)
    assert trail_dict["log"][0]["utility"] == "util1"
    assert trail_dict["log"][0]["version"] == "1"
    assert trail_dict["log"][0]["timestamp"] == ts.isoformat()
    assert trail_dict["log"][0]["args"] == ["a"]
    assert isinstance(
        trail_dict["log"][0]["timestamp"], str
    )  # Should be ISO format string
    assert isinstance(trail_dict["log"][1], dict)
    assert trail_dict["log"][1]["utility"] == "util2"
    assert trail_dict["log"][1]["args"] == ["b", "c"]
    assert trail_dict["log"][1]["version"] == "1"
    assert trail_dict["log"][1]["timestamp"] == ts.isoformat()
    assert isinstance(
        trail_dict["log"][1]["timestamp"], str
    )  # Should be ISO format string

    datetime.fromisoformat(trail_dict["log"][0]["timestamp"])


def test_append_log_entry_file_exists_no_key(
    tmp_path: Path,
) -> None:
    """Test append_log_entry when file exists but lacks the 'log_trail' key."""
    realisation_file = tmp_path / "test_realisation.json"
    # Create a file with unrelated content
    initial_content = {"other_key": "some_value"}
    with open(realisation_file, "w") as f:
        json.dump(initial_content, f)

    # Mock realisations.LogEntry.from_utility for the creation case
    with mock.patch("sys.argv", new=["script_name.py", "--flag", "value"]):
        realisations.append_log_entry(realisation_file)

    # Optionally: Check the file content (if not mocking write_to_realisation)
    assert realisation_file.exists()
    with open(realisation_file, "r") as f:
        data = json.load(f)
    assert "log_trail" in data
    assert (
        "other_key" in data
    )  # Check if update worked (depends on write_to_realisation mock/impl)
    assert len(data["log_trail"]["log"]) == 1
    assert data["log_trail"]["log"][0]["utility"] == "script_name.py"


def test_seeds() -> None:
    seeds = realisations.Seeds.random_seeds()
    assert all(
        0 <= seed <= 2 ** (struct.Struct("i").size * 8 - 1) - 1
        for seed in seeds.to_dict().values()
    )


def test_seeds_from_random(tmp_path: Path) -> None:
    """Test read from realisation or random"""
    realisation_file = tmp_path / "test_realisation.json"
    # Create a file with unrelated content
    initial_content = {"other_key": "some_value"}
    with open(realisation_file, "w") as f:
        json.dump(initial_content, f)

    seeds = realisations.Seeds.read_from_realisation_or_random(realisation_file)
    assert all(
        0 <= seed <= 2 ** (struct.Struct("i").size * 8 - 1) - 1
        for seed in seeds.to_dict().values()
    )

    realisation_file = tmp_path / "test_realisation_1.json"
    # Create a file with unrelated content
    seeds = realisations.Seeds(
        nshm_to_realisation_seed=0,
        rupture_propagation_seed=0,
        genslip_seed=0,
        srfgen_seed=0,
        hf_seed=0,
    )
    seeds.write_to_realisation(realisation_file)

    seeds_read = realisations.Seeds.read_from_realisation_or_random(realisation_file)
    assert seeds == seeds_read


def test_velocity_model_1d(tmp_path: Path) -> None:
    velocity_model_1d = realisations.VelocityModel1D(
        model=pd.DataFrame(
            {
                "thickness": [0.1, 10.0, 20.0],
                "Vp": [1500.0, 2000.0, 2500.0],
                "Vs": [800.0, 1000.0, 1200.0],
                "Qp": [1500.0, 2000.0, 2500.0],
                "Qs": [800.0, 1000.0, 1200.0],
                "rho": [1800.0, 2000.0, 2200.0],
            }
        )
    )
    realisation_ffp = tmp_path / "realisation.json"
    velocity_model_1d.write_to_realisation(realisation_ffp)
    with open(realisation_ffp, "r") as realisation_handle:
        assert json.load(realisation_handle) == {
            "velocity_model_1d": {
                "model": [
                    {
                        "thickness": 0.1,
                        "Vp": 1500.0,
                        "Vs": 800.0,
                        "Qp": 1500.0,
                        "Qs": 800.0,
                        "rho": 1800.0,
                    },
                    {
                        "thickness": 10.0,
                        "Vp": 2000.0,
                        "Vs": 1000.0,
                        "Qp": 2000.0,
                        "Qs": 1000.0,
                        "rho": 2000.0,
                    },
                    {
                        "thickness": 20.0,
                        "Vp": 2500.0,
                        "Vs": 1200.0,
                        "Qp": 2500.0,
                        "Qs": 1200.0,
                        "rho": 2200.0,
                    },
                ]
            }
        }
    assert (
        realisations.VelocityModel1D.read_from_realisation(realisation_ffp).to_dict()
        == velocity_model_1d.to_dict()
    )


def _velocity_model_1d(
    thickness: list[float], vs: list[float]
) -> realisations.VelocityModel1D:
    layers = len(thickness)
    return realisations.VelocityModel1D(
        model=pd.DataFrame(
            {
                "thickness": thickness,
                "Vp": [2.0] * layers,
                "Vs": vs,
                "Qp": [100.0] * layers,
                "Qs": [50.0] * layers,
                "rho": [2.0] * layers,
            }
        )
    )


@pytest.mark.parametrize(
    "thickness, vs, expected",
    [
        # A top layer at least 30 m thick sets the Vs30 alone.
        ([0.05, 1.0], [0.5, 2.0], 500.0),
        ([0.03, 1.0], [0.5, 2.0], 500.0),
        # 10 m at 250 m/s then 20 m at 500 m/s: 30 / (0.04 + 0.04) s.
        ([0.01, 0.05], [0.25, 0.5], 375.0),
        # The last layer is a half-space, however thin it is written.
        ([0.01, 0.0], [0.25, 0.5], 375.0),
    ],
)
def test_velocity_model_1d_vs30(
    thickness: list[float], vs: list[float], expected: float
) -> None:
    """Vs30 is the travel-time average over the top 30 m, in m/s."""
    assert _velocity_model_1d(thickness, vs).vs30 == pytest.approx(expected)


def test_hf_velocity_model_1d_defaults_vs30() -> None:
    """The shipped HF model's Vs30 is its top layer's Vs, which hf-sim used before."""
    for version in defaults.DefaultsVersion:
        model = realisations.HFVelocityModel1D.read_from_defaults(version)
        assert model.vs30 == pytest.approx(model.model["Vs"].iloc[0] * 1000)


def test_intensity_measure_calculation_parameters(tmp_path: Path) -> None:
    im_calc_params = realisations.IntensityMeasureCalculationParameters(
        ims=[im_calculation.IM("PGA"), im_calculation.IM("PGV")],
        valid_periods=np.array([0.1, 0.2, 0.3]),
        fas_frequencies=np.array([0.5, 1.0, 2.0]),
    )
    realisation_ffp = tmp_path / "realisation.json"
    im_calc_params.write_to_realisation(realisation_ffp)
    with open(realisation_ffp, "r") as realisation_handle:
        assert json.load(realisation_handle) == {
            "im": {
                "ims": ["PGA", "PGV"],
                "valid_periods": [0.1, 0.2, 0.3],
                "fas_frequencies": [0.5, 1.0, 2.0],
            }
        }
    assert (
        realisations.IntensityMeasureCalculationParameters.read_from_realisation(
            realisation_ffp
        ).to_dict()
        == im_calc_params.to_dict()
    )


def test_resolution(tmp_path: Path) -> None:
    resolution = realisations.Resolution(resolution=0.1)
    assert resolution.dt == 0.005

    resolution_200m = realisations.Resolution(resolution=0.2)
    assert resolution_200m.dt == 0.01

    resolution_400m = realisations.Resolution(resolution=0.4)
    assert resolution_400m.dt == 0.02

    realisation_path = tmp_path / "realisation.json"

    resolution.write_to_realisation(realisation_path)
    with open(realisation_path, "r") as realisation_handle:
        assert json.load(realisation_handle) == {"resolution": {"resolution": 0.1}}

    assert realisations.Resolution.read_from_realisation(realisation_path) == resolution


def test_refinements(tmp_path: Path) -> None:
    refinements = realisations.Refinements(
        refinements=[
            realisations.Refinement(resolution=50.0, bottom=2000.0),
            realisations.Refinement(resolution=100.0, bottom=5000.0),
            realisations.Refinement(resolution=200.0, bottom=25000.0),
        ],
        unbounded_refinement_resolution=400.0,
    )

    realisation_path = tmp_path / "realisation.json"
    refinements.write_to_realisation(realisation_path)
    with open(realisation_path, "r") as realisation_handle:
        assert json.load(realisation_handle) == {
            "refinements": {
                "refinements": [
                    {"resolution": 50.0, "bottom": 2000.0},
                    {"resolution": 100.0, "bottom": 5000.0},
                    {"resolution": 200.0, "bottom": 25000.0},
                ],
                "unbounded_refinement_resolution": 400.0,
            }
        }

    assert (
        realisations.Refinements.read_from_realisation(realisation_path) == refinements
    )


def test_sw4_command() -> None:
    command = SW4Command(
        "imagehdf5",
        {
            "mode": "hmax",
            "plane": "z",
            "plane_value": 0,
            "file": "surf_hmax",
            "time": None,
        },
    )
    assert (
        command.render() == "imagehdf5 mode=hmax plane=z plane_value=0 file=surf_hmax"
    )

    merged = command.merged(time=10.0, cycle=None)
    assert (
        merged.render()
        == "imagehdf5 mode=hmax plane=z plane_value=0 file=surf_hmax time=10.0"
    )
    # merged() must not mutate the original command.
    assert command.parameters["time"] is None


@pytest.mark.parametrize("accuracy", [1.0e-4, 1.0e-5, 2.5e-7, 0.05])
def test_sw4_command_renders_hyphenated_zfp_keys(accuracy: float) -> None:
    """SW4's ZFP options are hyphenated, and small tolerances must survive `atof`.

    Python renders tolerances below 1e-4 in exponent form (`1e-05`), which C's
    `atof` reads, so the rendered value has to read back as the same float.
    """
    command = SW4Command(
        "imagehdf5",
        {"mode": "velmag", "timeInterval": 0.1, "zfp-accuracy": accuracy},
    )
    rendered = command.render()

    assert rendered.startswith("imagehdf5 mode=velmag timeInterval=0.1 zfp-accuracy=")
    _, *tokens = rendered.split(" ")
    parameters = dict(token.split("=", 1) for token in tokens)
    assert float(parameters["zfp-accuracy"]) == accuracy
    # `merged` takes hyphenated keys through `**`, and keeps them.
    assert command.merged(**{"zfp-accuracy": None}).render() == (
        "imagehdf5 mode=velmag timeInterval=0.1"
    )


def test_sw4_parameters_round_trip_hyphenated_keys(tmp_path: Path) -> None:
    """The realisation schema and JSON round trip keep hyphenated SW4 keys."""
    sw4 = realisations.SW4Parameters(
        verbose=2,
        printcycle=10,
        nz_min=12,
        commands=[
            SW4Command("grid", {"proj": "tmerc"}),
            SW4Command(
                "imagehdf5",
                {"mode": "uz", "timeInterval": 0.1, "zfp-accuracy": 1.0e-5},
            ),
        ],
    )

    realisation_path = tmp_path / "realisation.json"
    sw4.write_to_realisation(realisation_path)
    read = realisations.SW4Parameters.read_from_realisation(realisation_path)

    assert read == sw4
    assert read.commands[1].render() == (
        "imagehdf5 mode=uz timeInterval=0.1 zfp-accuracy=1e-05"
    )


def test_sw4_command_renders_bools_as_ints() -> None:
    """SW4 expects 0/1 for boolean flags, not Python's True/False."""
    command = SW4Command("developer", {"reporttiming": True, "failonnan": False})
    assert command.render() == "developer reporttiming=1 failonnan=0"


def test_sw4_parameters(tmp_path: Path) -> None:
    sw4 = realisations.SW4Parameters(
        verbose=2,
        printcycle=10,
        nz_min=12,
        commands=[
            SW4Command("grid", {"proj": "tmerc", "lon_p": 173.0}),
            SW4Command("developer", {"cfl": 0.9, "reporttiming": True}),
        ],
    )

    realisation_path = tmp_path / "realisation.json"
    sw4.write_to_realisation(realisation_path)
    with open(realisation_path, "r") as realisation_handle:
        assert json.load(realisation_handle) == {
            "sw4": {
                "verbose": 2,
                "printcycle": 10,
                "nz_min": 12,
                "commands": [
                    {"name": "grid", "parameters": {"proj": "tmerc", "lon_p": 173.0}},
                    {
                        "name": "developer",
                        "parameters": {"cfl": 0.9, "reporttiming": True},
                    },
                ],
            }
        }

    assert realisations.SW4Parameters.read_from_realisation(realisation_path) == sw4


def test_sources(tmp_path: Path) -> None:
    source_json = {
        "sources": {
            "source_geometries": {
                "2016p661400": {
                    "type": "fault",
                    "corners": [
                        {
                            "latitude": -36.86797068168705,
                            "longitude": 179.27706552534542,
                            "depth": 12615.079012268625,
                        },
                        {
                            "latitude": -36.96567964889889,
                            "longitude": 179.24208519658814,
                            "depth": 12615.079012268625,
                        },
                        {
                            "latitude": -36.94379957660565,
                            "longitude": 179.1474674643655,
                            "depth": 13384.920987731375,
                        },
                        {
                            "latitude": -36.84610827130364,
                            "longitude": 179.18256725416285,
                            "depth": 13384.920987731375,
                        },
                    ],
                }
            }
        }
    }
    realisation_ffp = tmp_path / "realisation_expected.json"
    with open(realisation_ffp, "w") as f:
        json.dump(source_json, f)

    sources = SourceConfig.read_from_realisation(realisation_ffp)
    realisation_generated_ffp = tmp_path / "realisation_generated.json"
    sources.write_to_realisation(realisation_generated_ffp)

    # A sources section without a CRS is in EPSG:2193, and is written with it.
    with (
        open(realisation_ffp, "r") as f_old,
        open(realisation_generated_ffp, "r") as f_new,
    ):
        old = json.load(f_old)
        assert json.load(f_new) == {"sources": {"crs": "EPSG:2193"} | old["sources"]}


SEGMENTED = [
    realisations.RuptureGenerationConfig,
    realisations.RuptureVelocity,
    realisations.HFConfig,
]
VERSION = defaults.DefaultsVersion.v26_7_1Hz
SLAB = defaults.source_overrides(VERSION, "slab", 50.0)


@pytest.mark.parametrize("config", SEGMENTED)
def test_sections_without_segments_read_and_write_unchanged(
    tmp_path: Path, config: type[realisations.PerSourceConfiguration]
) -> None:
    """A section written before `segments` existed reads, and writes back, as it was."""
    realisation_ffp = tmp_path / "realisation.json"
    default = config.read_from_defaults(VERSION)
    realisation_ffp.write_text(json.dumps({config._config_key: default.to_dict()}))
    section = json.loads(realisation_ffp.read_text())

    read = config.read_from_realisation(realisation_ffp)
    read.write_to_realisation(realisation_ffp)

    assert "segments" not in section
    assert read.segments == {}
    assert json.loads(realisation_ffp.read_text()) == section


@pytest.mark.parametrize("config", SEGMENTED)
def test_segments_round_trip(
    tmp_path: Path, config: type[realisations.PerSourceConfiguration]
) -> None:
    realisation_ffp = tmp_path / "realisation.json"
    segmented = dataclasses.replace(
        config.read_from_defaults(VERSION),
        segments={"slab": SLAB[config._config_key]},
    )
    segmented.write_to_realisation(realisation_ffp)
    assert config.read_from_realisation(realisation_ffp) == segmented


def test_segment_tables_replace_the_keys_they_give() -> None:
    """A segment's table replaces the keys it gives of the section's, and a depth
    profile, one key, whole: the generator's own merge."""
    rupture_generation = dataclasses.replace(
        realisations.RuptureGenerationConfig.read_from_defaults(VERSION),
        segments={"slab": {"rise": {"factor": {"type": "constant", "value": 2.0}}}},
    )
    resolved = rupture_generation.for_sources(["slab", "crustal"])
    assert resolved["slab"].rise == rupture_generation.rise | {
        "factor": {"type": "constant", "value": 2.0}
    }
    assert resolved["crustal"] == dataclasses.replace(rupture_generation, segments={})


def test_segments_of_no_source_are_refused() -> None:
    hf = dataclasses.replace(
        realisations.HFConfig.read_from_defaults(VERSION),
        segments={"slab": SLAB["hf"]},
    )
    with pytest.raises(ValueError, match="slab"):
        hf.for_sources(["crustal"])


@pytest.mark.parametrize(
    ("config", "segment"),
    [
        (realisations.RuptureVelocity, {"rvfrac": -1.0}),
        (realisations.RuptureVelocity, {"rvfrac_fast": 1.0}),
        (realisations.HFConfig, {"source": {"stress_drop_bars": -1.0}}),
        # The generator checks the tables' contents, but not which tables there are.
        (realisations.RuptureGenerationConfig, {"speed": {"velocity_fraction": 0.8}}),
    ],
)
def test_bad_segments_fail_validation(
    tmp_path: Path,
    config: type[realisations.PerSourceConfiguration],
    segment: dict,
) -> None:
    realisation_ffp = tmp_path / "realisation.json"
    section = config.read_from_defaults(VERSION).to_dict() | {
        "segments": {"slab": segment}
    }
    realisation_ffp.write_text(json.dumps({config._config_key: section}))
    with pytest.raises(schema.SchemaError):
        config.read_from_realisation(realisation_ffp)


@pytest.mark.parametrize(
    ("tectonic_type", "backarc_model"),
    [
        ("interface", None),
        ("slab", BackarcModel.A16_SLAB),
        ("crustal", None),
    ],
)
def test_subduction_sources_set_the_backarc_model(
    tmp_path: Path, tectonic_type: str, backarc_model: BackarcModel | None
) -> None:
    """`bb` holds for the whole event, so a source's back-arc model is its own value."""
    sections = {
        config._config_key: config
        for config in realisations.source_sections(
            VERSION, {"event": defaults.source_overrides(VERSION, tectonic_type, 50.0)}
        )
    }
    default = realisations.BroadbandParameters.read_from_defaults(VERSION)
    bb = sections.get("bb", default)
    assert bb == dataclasses.replace(default, backarc_model=backarc_model)

    realisation_ffp = tmp_path / "realisation.json"
    bb.write_to_realisation(realisation_ffp)
    assert realisations.BroadbandParameters.read_from_realisation(realisation_ffp) == bb


EMOD3D_VERSIONS = [
    defaults.DefaultsVersion.v24_2_2_1,
    defaults.DefaultsVersion.v24_2_2_2,
    defaults.DefaultsVersion.v24_2_2_4,
]
UNSUPPORTED_PAIRS = {
    # EMOD3D-only versions lack SW4 config, and SW4 versions lack `resolution`.
    *(
        (version, config)
        for version in EMOD3D_VERSIONS
        for config in (realisations.Refinements, realisations.SW4Parameters)
    ),
    *(
        (version, realisations.Resolution)
        for version in (
            defaults.DefaultsVersion.v26_7_0_25Hz,
            defaults.DefaultsVersion.v26_7_0_5Hz,
            defaults.DefaultsVersion.v26_7_1Hz,
        )
    ),
}


@pytest.mark.parametrize(
    "realisation_config",
    [
        realisations.EMOD3DParameters,
        realisations.HFConfig,
        realisations.SRFConfig,
        realisations.RuptureGenerationConfig,
        realisations.VelocityModelParameters,
        realisations.BroadbandParameters,
        realisations.VelocityModel1D,
        realisations.IntensityMeasureCalculationParameters,
        realisations.HFVelocityModel1D,
        realisations.Resolution,
        realisations.RuptureVelocity,
        realisations.Refinements,
        realisations.SW4Parameters,
        realisations.NZCVMSettings,
    ],
)
@pytest.mark.parametrize("defaults_version", list(defaults.DefaultsVersion))
def test_defaults_are_loadable(
    tmp_path: Path,
    realisation_config: realisations.RealisationConfiguration,
    defaults_version: defaults.DefaultsVersion,
) -> None:
    if (defaults_version, realisation_config) in UNSUPPORTED_PAIRS:
        with pytest.raises(realisations.RealisationParseError):
            realisation_config.read_from_defaults(defaults_version)
    else:
        realisation_config.read_from_defaults(defaults_version)


@pytest.mark.parametrize("defaults_version", list(defaults.DefaultsVersion))
def test_mmi_is_a_default_intensity_measure(
    defaults_version: defaults.DefaultsVersion,
) -> None:
    im_params = realisations.IntensityMeasureCalculationParameters.read_from_defaults(
        defaults_version
    )
    assert im_calculation.IM.MMI in im_params.ims


NZCVM_DEFAULTS_VERSIONS = [
    version
    for version in defaults.DefaultsVersion
    if "nzcvm" in defaults.load_defaults(version)
]


@pytest.mark.parametrize("defaults_version", NZCVM_DEFAULTS_VERSIONS)
def test_nzcvm_defaults_are_nzcvm_layers(
    defaults_version: defaults.DefaultsVersion,
) -> None:
    # Straight through nzcvm, not NZCVMSettings, which tolerates the fields
    # nzcvm derives: the defaults themselves must be configs nzcvm accepts.
    from nzcvm.config.layers import LayerConfig

    for layer in defaults.load_defaults(defaults_version)["nzcvm"]["layers"]:
        LayerConfig.from_dict(layer)


@pytest.mark.parametrize("defaults_version", NZCVM_DEFAULTS_VERSIONS)
def test_nzcvm_settings_round_trip(
    tmp_path: Path, defaults_version: defaults.DefaultsVersion
) -> None:
    settings = realisations.NZCVMSettings.read_from_defaults(defaults_version)
    realisation_ffp = tmp_path / "realisation.json"
    settings.write_to_realisation(realisation_ffp)

    written = json.loads(realisation_ffp.read_text())["nzcvm"]
    for layer in written["layers"]:
        assert "provides" not in layer and "requires" not in layer
    assert realisations.NZCVMSettings.read_from_realisation(realisation_ffp) == settings


@pytest.mark.parametrize("defaults_version", NZCVM_DEFAULTS_VERSIONS)
def test_nzcvm_settings_read_derived_layer_fields(
    tmp_path: Path, defaults_version: defaults.DefaultsVersion
) -> None:
    # Realisations written before nzcvm 2026.10.1 carry every layer's
    # `provides` and `requires`, as `dataclasses.asdict` wrote them.
    settings = realisations.NZCVMSettings.read_from_defaults(defaults_version)
    realisation_ffp = tmp_path / "realisation.json"
    realisation_ffp.write_text(
        json.dumps(
            {"nzcvm": dataclasses.asdict(settings)},
            default=realisations.path_serialiser,
        )
    )
    assert realisations.NZCVMSettings.read_from_realisation(realisation_ffp) == settings


def test_nzcvm_settings_round_trip_a_decay(tmp_path: Path) -> None:
    from nzcvm.config.grids.terrain import SleveDecay

    settings = dataclasses.replace(
        realisations.NZCVMSettings.read_from_defaults(
            defaults.DefaultsVersion.v26_7_1Hz
        ),
        decay=SleveDecay(scale=1000.0),
    )
    realisation_ffp = tmp_path / "realisation.json"
    settings.write_to_realisation(realisation_ffp)

    written = json.loads(realisation_ffp.read_text())["nzcvm"]
    assert written["decay"] == {"type": "sleve", "scale": 1000.0}
    assert realisations.NZCVMSettings.read_from_realisation(realisation_ffp) == settings


def test_nzcvm_settings_require_an_explicit_decay(tmp_path: Path) -> None:
    # SW4 with or without topography is never implied: `decay: null` states it.
    settings = realisations.NZCVMSettings.read_from_defaults(
        defaults.DefaultsVersion.v26_7_1Hz
    )
    written = settings.to_dict()
    del written["decay"]
    realisation_ffp = tmp_path / "realisation.json"
    realisation_ffp.write_text(
        json.dumps({"nzcvm": written}, default=realisations.path_serialiser)
    )
    with pytest.raises(schema.SchemaMissingKeyError, match="decay"):
        realisations.NZCVMSettings.read_from_realisation(realisation_ffp)


def test_velocity_model_column_order(tmp_path: Path) -> None:
    velocity_model = realisations.VelocityModel1D(
        model=pd.DataFrame(
            [{"thickness": 0.1, "Vs": 2.5, "Vp": 3.5, "rho": 1.8, "Qp": 50, "Qs": 25}]
        )
    )
    output_path = tmp_path / "velocity_model"
    velocity_model.write_velocity_model(output_path)
    assert output_path.read_text() == "1\n0.1 3.5 2.5 1.8 50 25\n"


def test_random_seeds_bounds() -> None:
    """Seeds are drawn from the full range of a C int: [0, 2**31 - 1]."""
    with mock.patch.object(
        realisations.random, "randint", return_value=7
    ) as mock_randint:
        seeds = realisations.Seeds.random_seeds()
    assert mock_randint.call_count == len(dataclasses.fields(realisations.Seeds))
    for call in mock_randint.call_args_list:
        assert call.args == (0, 2**31 - 1)
    assert set(seeds.to_dict().values()) == {7}


def test_plane_source_to_dict() -> None:
    """Plane sources serialise with a `plane` type and their corners."""
    plane = schemas.PLANE_SCHEMA.validate(
        {
            "type": "plane",
            "corners": [
                {
                    "latitude": -36.86797068168705,
                    "longitude": 179.27706552534542,
                    "depth": 12615.079012268625,
                },
                {
                    "latitude": -36.96567964889889,
                    "longitude": 179.24208519658814,
                    "depth": 12615.079012268625,
                },
                {
                    "latitude": -36.94379957660565,
                    "longitude": 179.1474674643655,
                    "depth": 13384.920987731375,
                },
                {
                    "latitude": -36.84610827130364,
                    "longitude": 179.18256725416285,
                    "depth": 13384.920987731375,
                },
            ],
        }
    )(crs=crs.DEFAULT_CRS)
    config_dict = SourceConfig(source_geometries={"plane": plane}).to_dict()
    plane_dict = config_dict["source_geometries"]["plane"]
    assert set(plane_dict) == {"type", "corners"}
    assert plane_dict["type"] == "plane"
    corners = np.array(
        [
            [corner["latitude"], corner["longitude"], corner["depth"]]
            for corner in plane_dict["corners"]
        ]
    )
    np.testing.assert_allclose(corners, plane.corners)


def test_srf_config_to_dict_without_point_source_params() -> None:
    """Finite-fault SRF configs have no point source parameters to serialise."""
    srf_config = dataclasses.replace(
        realisations.SRFConfig.read_from_defaults(defaults.DefaultsVersion.v24_2_2_1),
        point_source_params=None,
    )
    assert srf_config.to_dict()["point_source_params"] is None


@pytest.mark.parametrize(
    "depth, expected",
    [
        # A domain inside the first layer gives a single, unpadded layer.
        (0.05, [realisations.Refinement(resolution=50.0, bottom=50.0)]),
        (1.0, [realisations.Refinement(resolution=50.0, bottom=1000.0)]),
        # The domain bottom lands exactly on a layer bottom: stop at that layer.
        (
            5.0,
            [
                realisations.Refinement(resolution=50.0, bottom=2000.0),
                realisations.Refinement(resolution=100.0, bottom=5000.0),
            ],
        ),
        # A thin last layer is padded to two of its cells below the previous layer.
        (
            2.1,
            [
                realisations.Refinement(resolution=50.0, bottom=2000.0),
                realisations.Refinement(resolution=100.0, bottom=2200.0),
            ],
        ),
        # Refinements ending above the domain extend with the unbounded layer.
        (
            25.1,
            [
                realisations.Refinement(resolution=50.0, bottom=2000.0),
                realisations.Refinement(resolution=100.0, bottom=5000.0),
                realisations.Refinement(resolution=200.0, bottom=25000.0),
                realisations.Refinement(resolution=400.0, bottom=25800.0),
            ],
        ),
    ],
)
def test_refinements_for_depth(
    depth: float, expected: list[realisations.Refinement]
) -> None:
    refinements = realisations.Refinements(
        refinements=[
            realisations.Refinement(resolution=50.0, bottom=2000.0),
            realisations.Refinement(resolution=100.0, bottom=5000.0),
            realisations.Refinement(resolution=200.0, bottom=25000.0),
        ],
        unbounded_refinement_resolution=400.0,
    )
    assert refinements.refinements_for_depth(depth) == expected


def test_refinements_for_depth_does_not_mutate_refinements() -> None:
    """Truncating, padding or extending the layers leaves the originals intact."""
    refinements = realisations.Refinements(
        refinements=[
            realisations.Refinement(resolution=50.0, bottom=2000.0),
            realisations.Refinement(resolution=100.0, bottom=5000.0),
        ],
        unbounded_refinement_resolution=400.0,
    )
    for depth in [0.05, 2.1, 5.0, 5.1, 40.0]:
        refinements.refinements_for_depth(depth)
    assert refinements.refinements == [
        realisations.Refinement(resolution=50.0, bottom=2000.0),
        realisations.Refinement(resolution=100.0, bottom=5000.0),
    ]


def test_refinements_for_depth_without_refinements() -> None:
    """With no refinements, one unbounded layer covers the whole domain."""
    refinements = realisations.Refinements(
        refinements=[], unbounded_refinement_resolution=400.0
    )
    assert refinements.refinements_for_depth(3.0) == [
        realisations.Refinement(resolution=400.0, bottom=3000.0)
    ]


def test_sw4_command_skips_none_between_parameters() -> None:
    """A None parameter is omitted without dropping the parameters after it."""
    command = SW4Command("block", {"vp": 1.0, "vs": None, "rho": 2.0})
    assert command.render() == "block vp=1.0 rho=2.0"


def test_srf_config_without_point_source_params(tmp_path: Path) -> None:
    """An SRF config without `point_source_params` reads it as None."""
    srf = realisations.SRFConfig.read_from_defaults(list(defaults.DefaultsVersion)[-1])
    srf_dict = srf.to_dict()
    srf_dict.pop("point_source_params", None)
    realisation_ffp = tmp_path / "realisation.json"
    realisation_ffp.write_text(json.dumps({"srf": srf_dict}))
    srf_config = realisations.SRFConfig.read_from_realisation(realisation_ffp)
    assert srf_config.point_source_params is None


def test_hf_velocity_model_1d_without_vs_moho(tmp_path: Path) -> None:
    """An HF velocity model without `vs_moho` reads the dataclass default."""
    model_dict = realisations.HFVelocityModel1D.read_from_defaults(
        list(defaults.DefaultsVersion)[-1]
    ).to_dict()
    model_dict.pop("vs_moho")
    realisation_ffp = tmp_path / "realisation.json"
    realisation_ffp.write_text(json.dumps({"hf_velocity_model_1d": model_dict}))
    model = realisations.HFVelocityModel1D.read_from_realisation(realisation_ffp)
    assert model.vs_moho == 999.9


def test_sw4_command_without_parameters(tmp_path: Path) -> None:
    """An SW4 command without `parameters` reads them as an empty dict."""
    realisation_ffp = tmp_path / "realisation.json"
    realisation_ffp.write_text(
        json.dumps(
            {
                "sw4": {
                    "verbose": 2,
                    "printcycle": 10,
                    "nz_min": 12,
                    "commands": [{"name": "x"}, {"name": "y"}],
                }
            }
        )
    )
    sw4 = realisations.SW4Parameters.read_from_realisation(realisation_ffp)
    assert sw4.commands == [SW4Command("x", {}), SW4Command("y", {})]
    assert sw4.commands[0].parameters is not sw4.commands[1].parameters


def test_path_serialiser_serialises_paths() -> None:
    """Paths are written as their string form."""
    assert json.dumps(
        {"a": Path("/tmp/x")}, default=realisations.path_serialiser
    ) == json.dumps({"a": "/tmp/x"})


def test_path_serialiser_rejects_unknown_types() -> None:
    """Unknown types raise a TypeError naming the type, not a circular reference."""
    with pytest.raises(TypeError, match="ndarray"):
        json.dumps({"a": np.zeros(2)}, default=realisations.path_serialiser)


def test_rakes_lookup_and_unit_vectors() -> None:
    rakes = realisations.Rakes(rakes={"A": 0.0, "B": 90.0, "C": 180.0, "D": -135.0})
    assert rakes["B"] == 90.0
    assert rakes["D"] == -135.0
    with pytest.raises(KeyError):
        rakes["E"]

    vectors = rakes.as_vectors()
    assert set(vectors) == {"A", "B", "C", "D"}
    np.testing.assert_allclose(vectors["A"], [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(vectors["B"], [0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(vectors["C"], [-1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(
        vectors["D"], [-np.sqrt(2) / 2, -np.sqrt(2) / 2], atol=1e-12
    )
    for vector in vectors.values():
        assert np.linalg.norm(vector) == pytest.approx(1.0)


def test_rakes_vectors_average_across_the_wraparound() -> None:
    """The docstring's example: -179 and 179 degrees average to 180, not 0."""
    vectors = realisations.Rakes(rakes={"A": -179.0, "B": 179.0}).as_vectors()
    mean = (vectors["A"] + vectors["B"]) / 2
    assert abs(np.degrees(np.arctan2(mean[1], mean[0]))) == pytest.approx(180.0)


def test_magnitudes_moments() -> None:
    # A magnitude 2/3 larger has exactly ten times the moment.
    magnitudes = realisations.Magnitudes(
        magnitudes={
            "A": magnitude_scaling.BoldM(6.0),
            "B": magnitude_scaling.BoldM(6.0 + 2 / 3),
        }
    )
    assert magnitudes["A"] == 6.0
    with pytest.raises(KeyError):
        magnitudes["C"]

    moments = magnitudes.moments
    assert set(moments) == {"A", "B"}
    assert moments["B"] / moments["A"] == pytest.approx(10.0)
    assert magnitudes.total_moment == pytest.approx(11 * moments["A"])
    assert magnitudes.total_magnitude == pytest.approx(6.0 + 2 / 3 * np.log10(11))


def test_magnitudes_single_fault_total_magnitude() -> None:
    magnitudes = realisations.Magnitudes(magnitudes={"A": magnitude_scaling.BoldM(7.2)})
    assert magnitudes.total_magnitude == pytest.approx(7.2)


def test_magnitudes_moment_averaged() -> None:
    magnitudes = realisations.Magnitudes(
        magnitudes={
            "A": magnitude_scaling.BoldM(6.0),
            "B": magnitude_scaling.BoldM(6.0 + 2 / 3),
        }
    )
    # The moment weights are 1 and 10.
    assert magnitudes.moment_averaged({"A": 0.0, "B": 11.0}) == pytest.approx(10.0)
    # Faults outside the realisation are ignored.
    assert magnitudes.moment_averaged({"A": 0.0, "B": 11.0, "Z": 1e9}) == pytest.approx(
        10.0
    )
    # Arrays are averaged elementwise, keeping their shape.
    averaged = magnitudes.moment_averaged(
        {"A": np.array([11.0, 0.0, 5.0]), "B": np.array([0.0, 11.0, 5.0])}
    )
    assert averaged.shape == (3,)
    np.testing.assert_allclose(averaged, [1.0, 10.0, 5.0])
    # Every fault in the realisation must be present.
    with pytest.raises(KeyError):
        magnitudes.moment_averaged({"A": 1.0})


def test_hf_config_dt() -> None:
    hf_config = realisations.HFConfig.read_from_defaults(
        defaults.DefaultsVersion.v24_2_2_1
    )
    assert hf_config.dt == hf_config.record["dt"] == 0.01
    hf_config.record["dt"] = 0.005
    assert hf_config.dt == 0.005


def test_logtrail_init_none() -> None:
    """A LogTrail built without a log starts empty and can be appended to."""
    trail = realisations.LogTrail(log=None)  # ty: ignore[invalid-argument-type] # __post_init__ accepts None
    assert trail.log == []
    trail.log_entry("utility", ["--flag"])
    assert len(trail.log) == 1
    assert trail.log[0].utility == "utility"
    assert trail.log[0].args == ["--flag"]


UTM_19S = crs.parse_crs("EPSG:32719")


def test_domain_is_read_in_its_own_crs(tmp_path: Path) -> None:
    """The domain is stored in latitude and longitude with its CRS, and read back
    in that CRS."""
    realisation_ffp = tmp_path / "realisation.json"
    domain = bounding_box.BoundingBox.from_centroid_bearing_extents(
        np.array([-33.45, -70.67]), 30.0, 100.0, 80.0, crs=UTM_19S
    )
    realisations.DomainParameters(
        domain=domain, depth=40.0, duration=60.0
    ).write_to_realisation(realisation_ffp)

    assert json.loads(realisation_ffp.read_text())["domain"]["crs"] == "EPSG:32719"
    read = realisations.DomainParameters.read_from_realisation(realisation_ffp)
    assert read.crs == UTM_19S
    np.testing.assert_allclose(read.domain.bounds, domain.bounds, atol=1e-6)


def test_sources_are_read_in_their_own_crs(tmp_path: Path) -> None:
    """The sources are stored in latitude and longitude with their CRS, and read
    back in that CRS."""
    realisation_ffp = tmp_path / "realisation.json"
    point = sources.Point.from_lat_lon_depth(
        np.array([-33.45, -70.67, 10_000.0]),
        length_m=1000.0,
        width_m=1000.0,
        strike=10.0,
        dip=45.0,
        dip_dir=100.0,
        crs=UTM_19S,
    )
    SourceConfig(source_geometries={"p": point}, crs=UTM_19S).write_to_realisation(
        realisation_ffp
    )

    read = SourceConfig.read_from_realisation(realisation_ffp)
    assert read.crs == UTM_19S
    assert read.source_geometries["p"].crs == UTM_19S
    np.testing.assert_allclose(
        read.source_geometries["p"].bounds, point.bounds, atol=1e-6
    )


def test_sections_without_a_crs_are_in_nztm() -> None:
    """Realisations written before the sections stored a CRS load in EPSG:2193."""
    domain = realisations.DomainParameters.from_dict(
        {
            "domain": [
                {"latitude": -43.5, "longitude": 172.0},
                {"latitude": -44.0, "longitude": 172.5},
                {"latitude": -43.5, "longitude": 173.0},
                {"latitude": -43.0, "longitude": 172.5},
            ],
            "depth": 40.0,
            "duration": 60.0,
        }
    )
    assert domain.crs == crs.DEFAULT_CRS
    point = sources.Point.from_lat_lon_depth(
        np.array([-43.5, 172.5, 10_000.0]),
        length_m=1000.0,
        width_m=1000.0,
        strike=10.0,
        dip=45.0,
        dip_dir=100.0,
    )
    section = SourceConfig(source_geometries={"p": point}).to_dict()
    del section["crs"]
    read = SourceConfig.from_dict(section)
    assert read.crs == crs.DEFAULT_CRS
    assert read.source_geometries["p"].crs == crs.DEFAULT_CRS


def test_sources_in_another_crs_are_refused() -> None:
    """A source configuration holds sources in its own CRS only."""
    point = sources.Point.from_lat_lon_depth(
        np.array([-33.45, -70.67, 10_000.0]),
        length_m=1000.0,
        width_m=1000.0,
        strike=10.0,
        dip=45.0,
        dip_dir=100.0,
        crs=UTM_19S,
    )
    with pytest.raises(ValueError, match="sources are in EPSG:32719"):
        SourceConfig(source_geometries={"p": point})


def test_a_crs_not_in_metres_is_refused() -> None:
    with pytest.raises(schema.SchemaError):
        realisations.DomainParameters.from_dict(
            {
                "crs": "EPSG:4326",
                "domain": [
                    {"latitude": -43.5, "longitude": 172.0},
                    {"latitude": -44.0, "longitude": 172.5},
                    {"latitude": -43.5, "longitude": 173.0},
                    {"latitude": -43.0, "longitude": 172.5},
                ],
                "depth": 40.0,
                "duration": 60.0,
            }
        )


def test_metadata_without_a_region_is_nz() -> None:
    """Realisations written before `region` existed are in New Zealand."""
    metadata = realisations.RealisationMetadata.from_dict(
        {"name": "old", "version": "1", "defaults_version": "24.2.2.1"}
    )
    assert metadata.region == "nz"
