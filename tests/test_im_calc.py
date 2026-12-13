"""Tests for workflow.scripts.im_calc."""

import functools
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import xarray as xr

from gm_models.constants import TectType
from IM import ims
from IM.ims import IM
from workflow import realisations
from workflow.distances import Distances
from workflow.scripts import im_calc
from workflow.waveforms import Component


def test_im_function_map_covers_every_im_except_fas_and_mmi() -> None:
    # FAS is added separately by the caller because it additionally requires
    # a KO matrix directory, and MMI is derived from the PGV result rather
    # than from the waveform, so both are expected to be absent here.
    function_map = im_calc._im_function_map(dt=0.01, psa_periods=np.array([1.0]))

    assert set(function_map) == set(IM) - {IM.FAS, IM.MMI}


def test_every_im_has_units_and_a_description() -> None:
    assert set(im_calc.IM_UNITS) == set(IM)
    assert set(im_calc.IM_METADATA) == set(IM)


def test_cav5_uses_a_5_cm_per_s_squared_threshold() -> None:
    function_map = im_calc._im_function_map(dt=0.01, psa_periods=np.array([1.0]))

    cav5_function = function_map[IM.CAV5]
    assert isinstance(cav5_function, functools.partial)
    assert cav5_function.keywords["threshold"] == 5.0


def test_every_empirical_im_has_a_component() -> None:
    assert set(im_calc.EMPIRICAL_COMPONENTS) == set(im_calc.EMPIRICAL_IM_NAMES)


def _station_values(values: list[float]) -> xr.DataArray:
    return xr.DataArray(
        np.array(values, dtype=np.float64),
        dims="station",
        coords={"station": ["A", "B", "C"]},
    )


@pytest.mark.parametrize("tect_type", list(TectType))
def test_calculate_empirical_names_statistics_for_create_imdb(
    tect_type: TectType,
) -> None:
    """The NSHM 2022 logic tree runs for every tectonic type, with the statistic names create-imdb reads."""
    source_parameters = im_calc.SourceParameters(
        mag=6.5,
        avg_rake=90.0,
        avg_dip=60.0,
        avg_ztor=1.0,
        avg_zbot=15.0,
        avg_width=16.2,
        hypo_depth=8.0,
    )
    site_parameters = im_calc.SiteParameters(
        vs30=_station_values([300.0, 500.0, 800.0]),
        z1pt0=_station_values([0.3, 0.2, 0.05]),
        z2pt5=_station_values([2.0, 1.5, 0.6]),
        backarc=_station_values([0.0, 0.0, 0.0]).astype(bool),
    )
    distances = Distances(
        rrup=_station_values([5.0, 30.0, 120.0]),
        rjb=_station_values([3.0, 29.0, 119.0]),
        hyp=_station_values([10.0, 32.0, 121.0]),
        epi=_station_values([6.0, 31.0, 120.0]),
        rx=_station_values([2.0, -20.0, 100.0]),
        ry=_station_values([1.0, 5.0, 50.0]),
        ry0=_station_values([0.0, 0.0, 30.0]),
    )
    periods = np.array([0.1, 1.0])

    with pytest.warns(UserWarning, match="Skipping empirical PGA for NSHM2022"):
        results = im_calc.calculate_empirical(
            realisations.EmpiricalParameters(tect_type=tect_type, models=["NSHM2022"]),
            source_parameters,
            site_parameters,
            distances,
            [IM.PGA, IM.pSA],
            periods,
        )

    assert list(results) == ["pSA/empirical/NSHM2022"]
    psa = results["pSA/empirical/NSHM2022"]
    assert set(psa.data_vars) == {"mean", "std_Total"}
    assert psa["mean"].dims == ("station", "period")
    assert list(psa.station.values) == ["A", "B", "C"]
    np.testing.assert_array_equal(psa.period.values, periods)
    assert np.isfinite(psa.to_array()).all()
    # Ground motion decays with distance.
    assert (psa["mean"].diff("station") < 0).all()


def test_empirical_models_see_stations_in_the_backarc() -> None:
    """The back-arc flag is the station's location in the NZ NSHM 2022 polygon."""
    # New Plymouth is in the back-arc, Wellington and Christchurch are not.
    broadband = xr.Dataset(
        {name: _station_values([400.0] * 3) for name in ("vs30", "z1pt0", "z2pt5")},
        coords={
            "latitude": ("station", [-39.06, -41.3, -43.5]),
            "longitude": ("station", [174.07, 174.8, 172.5]),
        },
    )
    zero = _station_values([0.0] * 3)

    inputs = im_calc.empirical_inputs(
        im_calc.SourceParameters(
            mag=6.5,
            avg_rake=90.0,
            avg_dip=60.0,
            avg_ztor=1.0,
            avg_zbot=15.0,
            avg_width=16.2,
            hypo_depth=8.0,
        ),
        im_calc.read_site_parameters(broadband, "nz"),
        Distances(rrup=zero, rjb=zero, hyp=zero, epi=zero),
    )

    np.testing.assert_array_equal(inputs["backarc"].values, [True, False, False])


@pytest.mark.parametrize("tect_type", ["active_shallow", "ACTIVE_SHALLOW"])
def test_empirical_parameters_read_tect_type_case_insensitively(
    tect_type: str,
) -> None:
    """Realisations written with oq_wrapper's lowercase tectonic types still load."""
    empirical = realisations.EmpiricalParameters.from_dict(
        {"tect_type": tect_type, "models": ["NSHM2022"]}
    )
    assert empirical.tect_type is TectType.ACTIVE_SHALLOW


@pytest.mark.parametrize(
    "requested",
    [[IM.MMI], [IM.PGV, IM.MMI], [IM.MMI, IM.PGV]],
    ids=["mmi-only", "pgv-then-mmi", "mmi-then-pgv"],
)
def test_mmi_reuses_a_single_pgv_calculation(requested: list[IM]) -> None:
    waveform = xr.DataArray(
        np.random.default_rng(0).normal(scale=0.1, size=(3, 2, 500)),
        dims=("component", "station", "time"),
    ).chunk({"station": 1})
    function_map = im_calc._im_function_map(dt=0.01, psa_periods=np.array([1.0]))
    pgv_calls = 0
    pgv_function = function_map[IM.PGV]

    def counting_pgv(waveform: xr.DataArray) -> xr.Dataset:
        nonlocal pgv_calls
        pgv_calls += 1
        return pgv_function(waveform)

    function_map[IM.PGV] = counting_pgv

    results = im_calc._calculate_simulated_ims(waveform, requested, function_map)

    assert pgv_calls == 1
    assert set(results) == set(requested)
    mmi = results[IM.MMI]
    assert all(variable.chunks is not None for variable in mmi.data_vars.values())
    expected = ims.worden_mmi_from_pgv(pgv_function(waveform))
    xr.testing.assert_identical(mmi.compute(), expected.compute())


class _StationsSelectedError(Exception):
    """Stops `calculate_intensity_measures` once it has filtered the stations."""

    def __init__(self, stations: list[str]) -> None:
        super().__init__(stations)
        self.stations = stations


def test_no_simulated_stations_keeps_three_and_four_character_stations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stations = ["WEL", "TCW", "CBGS", "00a1b2c3"]
    broadband = xr.Dataset(
        {
            "waveform": (
                ("component", "station", "time"),
                np.zeros((3, len(stations), 10)),
            )
        },
        coords={"component": list(Component), "station": stations},
        attrs={"dt": 0.01, "units": "g"},
    )
    broadband_ffp = tmp_path / "broadband.nc"
    broadband.to_netcdf(broadband_ffp)
    realisation_ffp = tmp_path / "realisation.json"
    realisation_ffp.write_text("{}")

    for config in (
        im_calc.RealisationMetadata,
        im_calc.SourceConfig,
        im_calc.DomainParameters,
        im_calc.RupturePropagationConfig,
        im_calc.Magnitudes,
    ):
        monkeypatch.setattr(
            config, "read_from_realisation", lambda *_: mock.MagicMock()
        )
    monkeypatch.setattr(
        im_calc.IntensityMeasureCalculationParameters,
        "read_from_realisation_or_defaults",
        lambda *_: mock.MagicMock(),
    )

    def stop(selected: xr.Dataset) -> None:
        raise _StationsSelectedError(list(selected.station.values))

    monkeypatch.setattr(im_calc, "_supergrid_coordinates", stop)

    with pytest.raises(_StationsSelectedError) as selected:
        im_calc.calculate_intensity_measures(
            realisation_ffp,
            broadband_ffp,
            tmp_path / "ims.h5",
            simulated_stations=False,
        )

    assert selected.value.stations == ["WEL", "TCW", "CBGS"]
