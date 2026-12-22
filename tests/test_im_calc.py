"""Tests for workflow.scripts.im_calc."""

import functools
from pathlib import Path

import dask
import dask.system
import numpy as np
import pytest
import threadpoolctl
import xarray as xr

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


def _blas_threads() -> int:
    return max(
        pool["num_threads"]
        for pool in threadpoolctl.threadpool_info()
        if pool["user_api"] == "blas"
    )


def test_write_limits_blas_and_dask_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dask workers and BLAS threads together fit OpenBLAS's buffer slots."""
    monkeypatch.setattr(dask.system, "CPU_COUNT", 1000)
    seen = []

    def kernel(block: np.ndarray) -> np.ndarray:
        seen.append((_blas_threads(), dask.config.get("num_workers", None)))
        return block

    lazy = xr.apply_ufunc(
        kernel,
        xr.DataArray(np.arange(4.0), dims="station").chunk({"station": 1}),
        dask="parallelized",
        output_dtypes=[np.float64],
    )
    dtree = xr.DataTree.from_dict({"FAS": lazy.to_dataset(name="000")})
    seen.clear()

    with threadpoolctl.threadpool_limits(limits=4, user_api="blas"):
        im_calc._write_intensity_measures(dtree, tmp_path / "ims.h5")
        assert _blas_threads() == 4

    # The 4 BLAS threads keep their slots while BLAS is limited to one thread.
    assert seen == [(1, im_calc.OPENBLAS_BUFFER_SLOTS - 4)] * 4
    with xr.open_dataset(tmp_path / "ims.h5", group="FAS") as written:
        np.testing.assert_array_equal(written["000"], np.arange(4.0))
