"""Tests for workflow.scripts.im_calc."""

import functools
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import gm_models
from gm_models.constants import TectType
from IM import ims
from IM.ims import IM
from workflow import realisations
from workflow.distances import Distances
from workflow.scripts import im_calc


def test_im_function_map_covers_every_im_except_mmi() -> None:
    # MMI is derived from the PGV result rather than from the waveform, so it
    # is expected to be absent here.
    function_map = im_calc._im_function_map(
        dt=0.01, psa_periods=np.array([1.0]), fas_frequencies=np.array([1.0])
    )

    assert set(function_map) == set(IM) - {IM.MMI}


def test_every_im_has_units_and_a_description() -> None:
    assert set(im_calc.IM_UNITS) == set(IM)
    assert set(im_calc.IM_METADATA) == set(IM)


def test_cav5_uses_a_5_cm_per_s_squared_threshold() -> None:
    function_map = im_calc._im_function_map(
        dt=0.01, psa_periods=np.array([1.0]), fas_frequencies=np.array([1.0])
    )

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


def _empirical_context() -> tuple[
    im_calc.SourceParameters, im_calc.SiteParameters, Distances
]:
    """A magnitude 6.5 reverse rupture recorded at three stations."""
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
    return source_parameters, site_parameters, distances


@pytest.mark.parametrize("tect_type", list(TectType))
def test_calculate_empirical_names_statistics_for_create_imdb(
    tect_type: TectType,
) -> None:
    """The NSHM 2022 logic tree runs for every tectonic type, with the statistic names create-imdb reads."""
    periods = np.array([0.1, 1.0])

    with pytest.warns(UserWarning, match="Skipping empirical PGA for NSHM2022"):
        results = im_calc.calculate_empirical(
            realisations.EmpiricalParameters(tect_type=tect_type, models=["NSHM2022"]),
            *_empirical_context(),
            [IM.PGA, IM.pSA],
            periods,
            np.array([1.0]),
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


def test_ba_18_predicts_fas_on_the_simulated_frequencies() -> None:
    """BA_18 matches gm_models within 0.1-100 Hz and is NaN outside it."""
    context = _empirical_context()
    frequencies = np.array([0.05, 0.1, 1.0, 100.0, 125.0])

    results = im_calc.calculate_empirical(
        realisations.EmpiricalParameters(
            tect_type=TectType.ACTIVE_SHALLOW, models=["BA_18"]
        ),
        *context,
        [IM.FAS],
        np.array([1.0]),
        frequencies,
    )

    assert list(results) == ["FAS/empirical/BA_18"]
    fas = results["FAS/empirical/BA_18"]
    assert fas["mean"].dims == ("station", "frequency")
    np.testing.assert_array_equal(fas.frequency.values, frequencies)
    assert fas.attrs["intensity_measure"] == "FAS"
    assert fas.attrs["model"] == "BA_18"
    assert fas.attrs["component"] == "eas"
    assert fas["mean"].attrs["log_units"] == "g * s"

    expected = gm_models.BA_18.run(
        TectType.ACTIVE_SHALLOW,
        im_calc.empirical_inputs(*context).to_dataframe(),
        "EAS",
        frequencies=frequencies[1:4],
    )
    assert set(fas.data_vars) == {"mean", "std_Total", "std_Inter", "std_Intra"}
    for name, output_name in im_calc.EMPIRICAL_STATISTIC_NAMES.items():
        np.testing.assert_array_equal(
            fas[output_name].isel(frequency=slice(1, 4)), expected[name]
        )
        assert fas[output_name].isel(frequency=[0, 4]).isnull().all()


@pytest.mark.parametrize(
    ("tect_type", "model", "im"),
    [
        (TectType.ACTIVE_SHALLOW, "BA_18", IM.PGA),
        (TectType.ACTIVE_SHALLOW, "BA_18", IM.pSA),
        (TectType.SUBDUCTION_SLAB, "BA_18", IM.FAS),
        (TectType.ACTIVE_SHALLOW, "ASK_14", IM.FAS),
    ],
)
def test_unsupported_empirical_combinations_are_skipped(
    tect_type: TectType, model: str, im: IM
) -> None:
    with pytest.warns(UserWarning, match=f"Skipping empirical {im} for {model}"):
        results = im_calc.calculate_empirical(
            realisations.EmpiricalParameters(tect_type=tect_type, models=[model]),
            *_empirical_context(),
            [im],
            np.array([1.0]),
            np.array([1.0]),
        )

    assert results == {}


def test_nshm2022_leaves_out_fas_without_a_warning() -> None:
    """Requesting FAS, as the defaults do, changes nothing for the logic tree."""

    def calculate(intensity_measures: list[IM]) -> dict[str, xr.Dataset]:
        return im_calc.calculate_empirical(
            realisations.EmpiricalParameters(
                tect_type=TectType.ACTIVE_SHALLOW, models=["NSHM2022"]
            ),
            *_empirical_context(),
            intensity_measures,
            np.array([0.1, 1.0]),
            np.array([1.0]),
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        results = calculate([IM.pSA, IM.FAS])

    assert list(results) == ["pSA/empirical/NSHM2022"]
    xr.testing.assert_identical(
        results["pSA/empirical/NSHM2022"],
        calculate([IM.pSA])["pSA/empirical/NSHM2022"],
    )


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
    function_map = im_calc._im_function_map(
        dt=0.01, psa_periods=np.array([1.0]), fas_frequencies=np.array([1.0])
    )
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


def _write_waveforms(
    path: Path, stations: list[str], dt: float, n_time: int = 1000, seed: int = 0
) -> Path:
    """Write a small waveform file, in cm/s^2, as `lf-to-xarray` and `hf-sim` do."""
    rng = np.random.default_rng(seed)
    xr.Dataset(
        {
            "waveform": (
                ("component", "station", "time"),
                rng.normal(scale=50.0, size=(3, len(stations), n_time)),
            )
        },
        coords={
            # Stored out of the workflow's component order.
            "component": ["ver", "000", "090"],
            "station": stations,
            "time": np.arange(n_time) * dt,
        },
        attrs={"dt": dt, "units": "cm/s^2", "start_sec": 0.0},
    ).to_netcdf(path)
    return path


def test_open_waveforms_reads_the_broadband_stations_in_order(tmp_path: Path) -> None:
    """Stations are read in the order asked, the first copy of a repeat kept."""
    ffp = _write_waveforms(tmp_path / "lf.h5", ["B", "A", "A", "C"], dt=0.01)
    with xr.open_dataset(ffp) as raw:
        expected = (
            raw["waveform"].isel(station=[1, 0]).sel(component=["000", "090", "ver"])
        )
        expected = expected.values / 981.0

    waveforms = im_calc.open_waveforms(ffp, np.array(["A", "B"]))

    assert waveforms["station"].values.tolist() == ["A", "B"]
    assert waveforms["component"].values.tolist() == ["000", "090", "ver"]
    np.testing.assert_allclose(waveforms["waveform"].values, expected)


def test_open_waveforms_rejects_a_file_missing_broadband_stations(
    tmp_path: Path,
) -> None:
    ffp = _write_waveforms(tmp_path / "hf.h5", ["A"], dt=0.01)
    with pytest.raises(ValueError, match="lacks 1 of the broadband's stations"):
        im_calc.open_waveforms(ffp, np.array(["A", "B"]))


def test_band_ims_sit_under_the_broadband_on_its_axes(tmp_path: Path) -> None:
    """LF and HF IMs are children of the broadband's, sharing its axes.

    FAS is NaN above each file's Nyquist frequency.
    """
    stations = ["A", "B"]
    broadband = im_calc.open_waveforms(
        _write_waveforms(tmp_path / "bb.h5", stations, dt=0.005, n_time=2000)
    )
    low_frequency = im_calc.open_waveforms(
        _write_waveforms(tmp_path / "lf.h5", ["B", "A"], dt=0.05, n_time=200, seed=1),
        broadband.station.values,
    )
    requested = [IM.PGA, IM.pSA, IM.FAS, IM.MMI]
    periods = np.array([0.1, 1.0])
    # LF's Nyquist frequency is 10 Hz.
    frequencies = np.array([1.0, 5.0, 20.0, 50.0])

    results = im_calc.calculate_band_ims(
        broadband, "bb", requested, periods, frequencies
    ) | im_calc.calculate_band_ims(low_frequency, "lf", requested, periods, frequencies)

    assert set(results) == {str(im) for im in requested} | {
        f"{im}/lf" for im in requested
    }
    dtree = im_calc.add_units(xr.DataTree.from_dict(results, nested=True)).compute()

    lf_fas = dtree["FAS/lf"].dataset
    assert lf_fas.attrs["band"] == "lf"
    assert "low-frequency" in lf_fas.attrs["description"]
    np.testing.assert_array_equal(lf_fas["frequency"].values, frequencies)
    for variable in lf_fas.data_vars.values():
        assert np.isfinite(variable.sel(frequency=[1.0, 5.0]).values).all()
        assert np.isnan(variable.sel(frequency=[20.0, 50.0]).values).all()
    for variable in dtree["FAS"].dataset.data_vars.values():
        assert np.isfinite(variable.values).all()
    assert dtree["PGA"].dataset.attrs["band"] == "bb"
    # The LF file stores B first; its IMs follow the broadband's order.
    assert dtree["pSA/lf"].dataset["station"].values.tolist() == stations
    assert not np.allclose(
        dtree["PGA/lf"].dataset["000"].values, dtree["PGA"].dataset["000"].values
    )
