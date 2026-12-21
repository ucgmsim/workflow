import dataclasses
import datetime
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy as sp
import shapely
import xarray as xr

from site_calculation import amplification, backarc
from source_modelling import sources
from workflow import distances, sites
from workflow.defaults import DefaultsVersion
from workflow.realisations import (
    BroadbandParameters,
    RealisationMetadata,
    RupturePropagationConfig,
    SourceConfig,
)
from workflow.scripts import bb_sim, im_calc
from workflow.waveforms import Component, time_axis

STATIONS = ["CHCH", "RICC"]


def site_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "latitude": [-43.5, -43.52],
            "longitude": [172.5, 172.53],
            "vs30": [400.0, 250.0],
            "z1pt0": [0.2, 0.4],
            "z2pt5": [1.2, 2.0],
            "kappa_s": [0.045, 0.03],
            "q_frequency_exponent": [0.6, 0.5],
        },
        index=pd.Index(STATIONS, name="station"),
    )


def waveforms(dt: float, nt: int, seed: int) -> xr.Dataset:
    """Random waveforms for the stations, in the layout hf-sim and lf-to-xarray write."""
    rng = np.random.default_rng(seed)
    table = site_table()
    return xr.Dataset(
        {
            "waveform": (
                ("component", "station", "time"),
                rng.normal(size=(len(Component), len(STATIONS), nt)).astype(np.float32),
            ),
            "vref": ("station", [500.0] * len(STATIONS)),
        },
        coords={
            "component": list(Component),
            "station": STATIONS,
            "time": np.arange(nt) * dt,
            "latitude": ("station", table["latitude"].to_numpy()),
            "longitude": ("station", table["longitude"].to_numpy()),
        },
        attrs={"dt": dt, "start_sec": 0.0, "nt": nt},
    )


def test_site_parameters_reach_im_calc(tmp_path: Path) -> None:
    """im-calc reads back the site parameters bb-sim copies from the site table."""
    realisation = tmp_path / "realisation.json"
    RealisationMetadata(
        name="Test_REL01", version="1", defaults_version=DefaultsVersion.v24_2_2_1
    ).write_to_realisation(realisation)
    sites_ffp = tmp_path / "stations.parquet"
    sites.write_sites(site_table(), sites_ffp)
    lf_ffp = tmp_path / "realisation.lf"
    waveforms(dt=0.02, nt=500, seed=1).drop_vars("vref").to_netcdf(
        lf_ffp, engine="h5netcdf"
    )
    hf_ffp = tmp_path / "realisation.hf"
    waveforms(dt=0.01, nt=1000, seed=2).to_netcdf(hf_ffp, engine="h5netcdf")
    bb_ffp = tmp_path / "realisation.bb"

    bb_sim.combine_hf_and_lf(realisation, sites_ffp, lf_ffp, hf_ffp, bb_ffp)

    with xr.open_dataset(bb_ffp) as broadband:
        site_parameters = im_calc.read_site_parameters(broadband, "nz")
        bb_backarc = broadband["backarc"].values
    for name in ("vs30", "z1pt0", "z2pt5"):
        np.testing.assert_allclose(
            getattr(site_parameters, name).sel(station=STATIONS).values,
            site_table()[name].to_numpy(),
            rtol=1e-6,
            err_msg=name,
        )
    # The empirical models see the back-arc stations bb-sim attenuates.
    np.testing.assert_array_equal(site_parameters.backarc.values, bb_backarc)


def test_an_event_time_stamps_the_broadband_time_axis(tmp_path: Path) -> None:
    """Timestamped LF and HF inputs give the same broadband, on a timestamped axis."""
    event_time = datetime.datetime(2010, 9, 3, 16, 35, 46, tzinfo=datetime.UTC)
    sites_ffp = tmp_path / "stations.parquet"
    sites.write_sites(site_table(), sites_ffp)

    def broadband(
        name: str, metadata_event_time: datetime.datetime | None
    ) -> xr.Dataset:
        directory = tmp_path / name
        directory.mkdir()
        realisation = directory / "realisation.json"
        RealisationMetadata(
            name="Test_REL01",
            version="1",
            defaults_version=DefaultsVersion.v24_2_2_1,
            event_time=metadata_event_time,
        ).write_to_realisation(realisation)
        lf = waveforms(dt=0.02, nt=500, seed=1).drop_vars("vref")
        hf = waveforms(dt=0.01, nt=1000, seed=2)
        for dataset, ffp in ((lf, directory / "lf.nc"), (hf, directory / "hf.nc")):
            dataset.assign_coords(
                time=time_axis(dataset["time"].values, metadata_event_time)
            ).to_netcdf(ffp, engine="h5netcdf")
        bb_ffp = directory / "bb.nc"
        bb_sim.combine_hf_and_lf(
            realisation, sites_ffp, directory / "lf.nc", directory / "hf.nc", bb_ffp
        )
        with xr.open_dataset(bb_ffp) as dataset:
            return dataset.load()

    seconds = broadband("seconds", None)
    stamped = broadband("stamped", event_time)

    np.testing.assert_array_equal(
        stamped["time"].values, time_axis(seconds["time"].values, event_time)
    )
    np.testing.assert_array_equal(
        stamped["waveform"].values, seconds["waveform"].values
    )


def sine_dataset(frequency: float, dt: float, nt: int, start_sec: float) -> xr.Dataset:
    """A single-station, single-component sine wave starting at `start_sec`."""
    time = start_sec + np.arange(nt) * dt
    return xr.Dataset(
        {
            "waveform": (
                ("component", "station", "time"),
                np.sin(2 * np.pi * frequency * time)[np.newaxis, np.newaxis, :],
            )
        },
        coords={"component": ["000"], "station": ["CHCH"], "time": time},
        attrs={"dt": dt, "start_sec": start_sec, "nt": nt},
    ).chunk(time=-1)


def test_resampling_keeps_the_signal_and_its_start_time() -> None:
    """Resampling a sine spans the input's time range and matches it before the taper."""
    frequency, old_dt, dt, nt, start_sec = 0.5, 0.02, 0.005, 2000, -3.0

    resampled = bb_sim._resample_signal(
        sine_dataset(frequency, old_dt, nt, start_sec), dt
    ).compute()

    time = resampled["time"].values
    expected_nt = round((nt - 1) * old_dt / dt) + 1
    assert resampled.sizes["time"] == expected_nt
    assert resampled.attrs["dt"] == dt
    np.testing.assert_allclose(time, start_sec + np.arange(expected_nt) * dt)
    np.testing.assert_allclose(time[-1], start_sec + (nt - 1) * old_dt)
    # Outside the tapered tail, and the first few samples that ring where
    # the FFT resampling wraps the tail round to the start, the resampled
    # signal is the analytic sine.
    core = slice(
        int(0.01 * expected_nt),
        int(expected_nt * (1 - bb_sim.TAIL_TAPER_FRACTION)),
    )
    np.testing.assert_allclose(
        resampled["waveform"].values[0, 0, core],
        np.sin(2 * np.pi * frequency * time[core]),
        atol=1e-3,
    )


def test_alignment_pads_each_leg_at_its_original_times() -> None:
    """LF and HF with different starts and lengths share an axis spanning both."""
    dt = 0.01
    lf = sine_dataset(1.0, dt, nt=100, start_sec=-3.0)
    hf = sine_dataset(2.0, dt, nt=500, start_sec=0.0)

    lf_aligned, hf_aligned = (
        waveform.compute() for waveform in bb_sim._align_datasets(lf, hf, dt)
    )

    # From the LF start at -3 s to the HF end at 4.99 s.
    common_nt = 800
    common_time = -3.0 + np.arange(common_nt) * dt
    for aligned in (lf_aligned, hf_aligned):
        assert aligned.sizes["time"] == common_nt
        np.testing.assert_allclose(aligned["time"].values, common_time)
    # The LF occupies the first 100 samples, the HF the last 500.
    np.testing.assert_array_equal(lf_aligned.values[..., :100], lf["waveform"].values)
    np.testing.assert_array_equal(lf_aligned.values[..., 100:], 0.0)
    np.testing.assert_array_equal(hf_aligned.values[..., :300], 0.0)
    np.testing.assert_array_equal(hf_aligned.values[..., 300:], hf["waveform"].values)


BB_CONFIG = BroadbandParameters.read_from_defaults(DefaultsVersion.v24_2_2_1)
BB_DT = 0.01
BB_NT = 6000


def broadband_chunk(
    lf: np.ndarray,
    hf: np.ndarray,
    filter_legs: bb_sim.FilterLeg,
    pga: float = 100.0,
    config: BroadbandParameters = BB_CONFIG,
    backarc_distance: float | None = None,
) -> np.ndarray:
    """The broadband of one station and component from LF and HF in cm/s^2."""
    coords = {
        "component": ["000"],
        "station": ["CHCH"],
        "time": np.arange(BB_NT) * BB_DT,
    }
    dims = ("component", "station", "time")
    station = {"station": ["CHCH"]}
    bb = bb_sim._process_bb_chunk(
        xr.DataArray(lf[np.newaxis, np.newaxis, :], coords=coords, dims=dims),
        xr.DataArray(hf[np.newaxis, np.newaxis, :], coords=coords, dims=dims),
        xr.DataArray([400.0], coords=station, dims="station"),
        xr.DataArray([500.0], coords=station, dims="station"),
        xr.DataArray(
            [[pga]],
            coords={"component": ["000"]} | station,
            dims=("component", "station"),
        ),
        None
        if backarc_distance is None
        else xr.DataArray([backarc_distance], coords=station, dims="station"),
        dt=BB_DT,
        config=config,
        filter_legs=filter_legs,
    )
    return bb.values[0, 0]


@pytest.mark.parametrize("filter_legs", list(bb_sim.FilterLeg))
def test_filter_legs_filter_only_the_chosen_legs(
    filter_legs: bb_sim.FilterLeg,
) -> None:
    """Each `--filter` choice low-passes the LF and high-passes the HF only as asked."""
    rng = np.random.default_rng(3)
    lf = rng.normal(size=BB_NT)
    hf = rng.normal(size=BB_NT)
    zero = np.zeros(BB_NT)

    lf_only = broadband_chunk(lf, zero, filter_legs)
    hf_only = broadband_chunk(zero, hf, filter_legs)
    amplified_hf = broadband_chunk(zero, hf, bb_sim.FilterLeg.NONE).astype(np.float64)

    # The output is in g, from LF and HF in cm/s^2.
    expected_lf = lf * bb_sim.G
    if filter_legs in (bb_sim.FilterLeg.LF, bb_sim.FilterLeg.BOTH):
        expected_lf = amplification.bwfilter(
            expected_lf, BB_DT, BB_CONFIG.flo, amplification.Band.LOWPASS
        )
    expected_hf = amplified_hf
    if filter_legs in (bb_sim.FilterLeg.HF, bb_sim.FilterLeg.BOTH):
        expected_hf = amplification.bwfilter(
            expected_hf, BB_DT, BB_CONFIG.flo, amplification.Band.HIGHPASS
        )
    np.testing.assert_allclose(lf_only, expected_lf, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(hf_only, expected_hf, rtol=1e-4, atol=1e-7)
    # The broadband is the sum of the two legs.
    np.testing.assert_allclose(
        broadband_chunk(lf, hf, filter_legs), lf_only + hf_only, rtol=1e-4, atol=1e-7
    )


def test_both_filters_pass_a_low_frequency_lf() -> None:
    """An LF well below the merge frequency passes the low-pass mostly unchanged."""
    time = np.arange(BB_NT) * BB_DT
    lf = np.sin(2 * np.pi * 0.1 * time)

    bb = broadband_chunk(lf, np.zeros(BB_NT), bb_sim.FilterLeg.BOTH)

    # Away from the edges of the record.
    core = slice(BB_NT // 4, 3 * BB_NT // 4)
    np.testing.assert_allclose(bb[core], lf[core] * bb_sim.G, atol=0.02 * bb_sim.G)


def test_the_amplification_model_gets_the_hf_pga_in_g(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The site amplification model gets the HF PGA converted from cm/s^2 to g."""
    amp_model_fn, amp_model_freqs = bb_sim.SITE_AMP_MODELS[BB_CONFIG.site_amp_version]
    pgas = []

    def recording_amp_model(
        vs30: np.ndarray, vs30_sim: np.ndarray, pga: np.ndarray
    ) -> np.ndarray:
        pgas.append(pga)
        return amp_model_fn(vs30, vs30_sim, pga)

    monkeypatch.setitem(
        bb_sim.SITE_AMP_MODELS,
        BB_CONFIG.site_amp_version,
        (recording_amp_model, amp_model_freqs),
    )

    broadband_chunk(np.zeros(BB_NT), np.zeros(BB_NT), bb_sim.FilterLeg.BOTH, pga=490.5)

    assert len(pgas) == 1
    np.testing.assert_allclose(pgas[0], [0.5])


BACKARC_CONFIG = dataclasses.replace(
    BB_CONFIG, backarc_model=backarc.BackarcModel.A16_SLAB
)


def test_stations_off_the_backarc_are_untouched() -> None:
    hf = np.random.default_rng(4).normal(size=BB_NT)
    np.testing.assert_array_equal(
        broadband_chunk(
            np.zeros(BB_NT),
            hf,
            bb_sim.FilterLeg.BOTH,
            config=BACKARC_CONFIG,
            backarc_distance=np.nan,
        ),
        broadband_chunk(np.zeros(BB_NT), hf, bb_sim.FilterLeg.BOTH),
    )


def test_the_backarc_factor_attenuates_the_hf_before_site_amplification() -> None:
    """A back-arc station's broadband is that of its attenuated HF, at its PGA."""
    hf = np.random.default_rng(5).normal(scale=100.0, size=BB_NT)
    n_fft = sp.fft.next_fast_len(BB_NT, real=True)
    factor = amplification.interpolate_frequencies(
        backarc.ABRAHAMSON_2016_BACKARC_FREQUENCIES,
        np.fft.rfftfreq(n_fft, BB_DT),
        backarc.abrahamson_2016_backarc(
            backarc.BackarcModel.A16_SLAB, np.array([150.0])
        ),
    )
    attenuated = np.fft.irfft(np.fft.rfft(hf, n_fft) * factor[0], n_fft)[:BB_NT]

    bb = broadband_chunk(
        np.zeros(BB_NT),
        hf,
        bb_sim.FilterLeg.NONE,
        config=BACKARC_CONFIG,
        backarc_distance=150.0,
    )

    np.testing.assert_allclose(
        bb,
        broadband_chunk(
            np.zeros(BB_NT),
            attenuated,
            bb_sim.FilterLeg.NONE,
            pga=np.abs(attenuated).max(),
        ),
        rtol=1e-4,
        atol=1e-7,
    )


# CHCH moves to New Plymouth, in the NZ back-arc; RICC stays in Christchurch.
BACKARC_LATITUDE, BACKARC_LONGITUDE = [-39.06, -43.52], [174.07, 172.53]
BACKARC_SOURCES = SourceConfig(
    source_geometries={
        "plane": sources.Plane.from_centroid_strike_dip(
            np.array([-39.5, 175.5, 60_000.0]),
            dip=45.0,
            length=40.0,
            width=20.0,
            strike_grid=30.0,
        )
    }
)
BACKARC_PROPAGATION = RupturePropagationConfig(
    rupture_causality_tree={"plane": None},
    jump_points={},
    hypocentre=np.array([0.5, 0.5]),
)


def backarc_broadband(
    tmp_path: Path, config: BroadbandParameters, region: str
) -> xr.Dataset:
    """Run bb-sim for a station in the NZ back-arc and one outside it."""
    run = tmp_path / f"{region}-{config.backarc_model}"
    run.mkdir()
    sites_ffp = run / "stations.parquet"
    sites.write_sites(
        site_table().assign(latitude=BACKARC_LATITUDE, longitude=BACKARC_LONGITUDE),
        sites_ffp,
    )
    locations = {
        "latitude": ("station", BACKARC_LATITUDE),
        "longitude": ("station", BACKARC_LONGITUDE),
    }
    lf_ffp, hf_ffp = run / "lf.nc", run / "hf.nc"
    waveforms(dt=0.02, nt=500, seed=1).drop_vars("vref").assign_coords(
        locations
    ).to_netcdf(lf_ffp, engine="h5netcdf")
    waveforms(dt=0.01, nt=1000, seed=2).assign_coords(locations).to_netcdf(
        hf_ffp, engine="h5netcdf"
    )
    realisation = run / "realisation.json"
    for section in (
        RealisationMetadata(
            name="Test_REL01",
            version="1",
            defaults_version=DefaultsVersion.v24_2_2_1,
            region=region,
        ),
        BACKARC_SOURCES,
        BACKARC_PROPAGATION,
        config,
    ):
        section.write_to_realisation(realisation)
    bb_ffp = run / "realisation.bb"
    bb_sim.combine_hf_and_lf(realisation, sites_ffp, lf_ffp, hf_ffp, bb_ffp)
    with xr.open_dataset(bb_ffp) as dataset:
        return dataset.load()


@pytest.mark.parametrize(
    ("backarc_model", "distance"),
    [
        (backarc.BackarcModel.A16_SLAB, "hyp"),
        (backarc.BackarcModel.A16_INTERFACE, "rrup"),
    ],
)
def test_bb_sim_attenuates_backarc_stations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backarc_model: backarc.BackarcModel,
    distance: str,
) -> None:
    """Only the station in the back-arc is attenuated, at the model's distance."""
    factor_distances = []

    def recording_backarc(
        model: backarc.BackarcModel, distance_km: np.ndarray
    ) -> np.ndarray:
        assert model == backarc_model
        factor_distances.append(distance_km)
        return backarc.abrahamson_2016_backarc(model, distance_km)

    monkeypatch.setattr(bb_sim, "abrahamson_2016_backarc", recording_backarc)

    attenuated = backarc_broadband(
        tmp_path, dataclasses.replace(BB_CONFIG, backarc_model=backarc_model), "nz"
    )
    unattenuated = backarc_broadband(tmp_path, BB_CONFIG, "nz")

    expected = getattr(
        distances.calculate_distances(
            BACKARC_SOURCES,
            distances.locate_hypocentre(BACKARC_SOURCES, BACKARC_PROPAGATION),
            attenuated,
        ),
        distance,
    )
    # Once per component, for the back-arc station alone.
    for distance_km in factor_distances:
        np.testing.assert_allclose(distance_km, [expected.sel(station="CHCH")])
    assert len(factor_distances) == len(attenuated["component"])
    np.testing.assert_array_equal(attenuated["backarc"].values, [True, False])
    assert attenuated.attrs["backarc_model"] == backarc_model
    assert unattenuated.attrs["backarc_model"] == "none"
    np.testing.assert_array_equal(
        attenuated["waveform"].sel(station="RICC").values,
        unattenuated["waveform"].sel(station="RICC").values,
    )
    assert (
        np.abs(attenuated["waveform"].sel(station="CHCH")).max()
        < np.abs(unattenuated["waveform"].sel(station="CHCH")).max()
    )


def test_a_region_without_a_backarc_attenuates_no_station(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    register_region: Callable[[str, shapely.Geometry], str],
) -> None:
    """A region with no back-arc polygon puts no station in the back-arc.

    The same stations as above, where CHCH is in New Zealand's back-arc, in a
    region registered at run time without one. A back-arc model is not an
    error: it attenuates nothing.
    """
    region = register_region("nobackarc", shapely.box(160.0, -50.0, 180.0, -30.0))

    def unexpected(*_: object) -> np.ndarray:
        raise AssertionError("no station is in the back-arc")

    monkeypatch.setattr(bb_sim, "abrahamson_2016_backarc", unexpected)
    with_model = backarc_broadband(
        tmp_path,
        dataclasses.replace(BB_CONFIG, backarc_model=backarc.BackarcModel.A16_SLAB),
        region,
    )
    without_model = backarc_broadband(tmp_path, BB_CONFIG, region)

    np.testing.assert_array_equal(with_model["backarc"].values, [False, False])
    assert with_model.attrs["backarc_model"] == "a16_slab"
    np.testing.assert_array_equal(
        with_model["waveform"].values, without_model["waveform"].values
    )
    # im-calc gives the empirical models the same flags.
    site_parameters = im_calc.read_site_parameters(with_model, region)
    np.testing.assert_array_equal(site_parameters.backarc.values, [False, False])
