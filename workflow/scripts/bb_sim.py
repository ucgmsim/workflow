"""Broadband Simulation.

Description
-----------
Combine high-frequency and low-frequency simulation waveforms for each station into a broadband simulation file.

Inputs
------
1. A realisation file containing:
   - Realisation metadata,
   - Domain parameters,
   - Sources and rupture propagation, if the broadband parameters set a back-arc
     model (as a subduction source's defaults do).
2. A site table of the simulated stations (`stations.parquet`, see `workflow.sites`),
3. Low frequency waveform file,
4. High frequency waveform file.

Outputs
-------
An output broadband file in the HDF5 format, carrying each station's `vs30`, `z1pt0`,
`z2pt5` and `backarc` (in the back-arc polygon of the realisation's region, the 2022 NZ NSHM
polygon for `nz`; False everywhere in a region without one) alongside its waveform.

Environment
-----------
Can be run in the cybershake container. Can also be run from your own
computer using the `bb-sim` command which is installed after running
`pip install ucgmsim-workflow@git+https://github.com/ucgmsim/workflow`. If
running on your own computer, you need to configure a work directory
(`--work-directory`).

Usage
-----
`bb-sim REALISATION_FFP SITES_FFP LOW_FREQUENCY_WAVEFORM_FILE HIGH_FREQUENCY_WAVEFORM_FILE OUTPUT_FFP`

For More Help
-------------
See the output of `bb-sim --help`.
"""

from enum import StrEnum, auto
from pathlib import Path
from typing import Annotated

import numpy as np
import scipy as sp
import typer
import xarray as xr

import region_geo
from qcore import cli
from site_calculation import amplification
from site_calculation.backarc import (
    ABRAHAMSON_2016_BACKARC_FREQUENCIES,
    BackarcModel,
    abrahamson_2016_backarc,
)
from workflow import log_utils, realisations, sites, sw4, waveforms
from workflow.distances import calculate_distances, locate_hypocentre
from workflow.realisations import (
    BroadbandParameters,
    RealisationMetadata,
    RupturePropagationConfig,
    SourceConfig,
)
from workflow.schemas import SiteAmpModel

SITE_AMP_MODELS = {
    SiteAmpModel.CB2014: (
        amplification.campbell_bozorgnia_2014,
        amplification.CAMPBELL_BOZORGNIA_2014_FREQUENCIES,
    ),
    SiteAmpModel.BA2018: (
        amplification.bayless_abrahamson_2018,
        amplification.BAYLESS_ABRAHAMSON_2018_FREQUENCIES,
    ),
}

BACKARC_DISTANCES = {
    BackarcModel.A16_SLAB: "hyp",
    BackarcModel.A16_INTERFACE: "rrup",
}
"""The source-to-site distance (a `workflow.distances.Distances` field) each back-arc
model takes."""

app = typer.Typer()

G = 1 / 981.0
TARGET_CHUNK_BYTES = 256 * 2**20
TAIL_TAPER_FRACTION = 0.05


def _align_datasets(
    lf: xr.Dataset, hf: xr.Dataset, dt: float
) -> tuple[xr.DataArray, xr.DataArray]:
    """Lazily align LF and HF waveforms onto a common time axis.

    Both waveforms are zero-padded to span the same time domain,
    running from the earliest start to the latest end of the two
    simulations, and each keeps the whole time axis in one chunk.
    """
    lf_start = lf.attrs["start_sec"]
    hf_start = hf.attrs["start_sec"]
    start = min(lf_start, hf_start)
    lf_offset = round((lf_start - start) / dt)
    hf_offset = round((hf_start - start) / dt)
    common_nt = max(lf_offset + lf.sizes["time"], hf_offset + hf.sizes["time"])
    common_time = start + np.arange(common_nt) * dt

    def pad_waveform(waveform: xr.DataArray, offset: int) -> xr.DataArray:
        padded = waveform.pad(
            time=(offset, common_nt - offset - waveform.sizes["time"]),
            constant_values=0.0,
        )
        # Padding adds a chunk at either end of the time axis, but the
        # broadband FFTs need the whole axis in each block.
        return padded.assign_coords(time=common_time).chunk(time=-1)

    return (
        pad_waveform(lf["waveform"], lf_offset),
        pad_waveform(hf["waveform"], hf_offset),
    )


def _taper_tail(waveform: xr.DataArray) -> xr.DataArray:
    """Lazily taper the last `TAIL_TAPER_FRACTION` of `waveform` to zero."""
    window = np.ones((1, waveform.sizes["time"]), dtype=waveform.dtype)
    amplification.taper(window, TAIL_TAPER_FRACTION)
    return waveform * xr.DataArray(window[0], dims="time")


def _resample_signal(dset: xr.Dataset, dt: float) -> xr.Dataset:
    """Resample waveform dataset to a new time step."""
    old_dt = dset.attrs["dt"]
    n_time = dset["waveform"].sizes["time"]
    # The resampled period is the n_time * old_dt of the input, so resampling
    # to this many samples spaces them exactly dt apart.
    n_period = round(n_time * old_dt / dt)
    # Keep only the samples up to the last input sample at (n_time - 1) * old_dt;
    # the rest of the period is the wrap back to the start.
    nt = round((n_time - 1) * old_dt / dt) + 1

    new_time = np.arange(nt) * dt + dset.attrs["start_sec"]

    resampled_waveform = xr.apply_ufunc(
        sp.signal.resample,
        _taper_tail(dset["waveform"]),
        # This tells xarray that resample expects an array with all of the time component intact.
        # So it will be passed arrays of shape (n_component, n_stations, n_time) = (i, j, nt)
        input_core_dims=[["time"]],
        output_core_dims=[["time"]],
        # The old time coordinates no longer apply to the resampled axis.
        exclude_dims={"time"},
        # xarray moves the core dimension to the last axis.
        kwargs={"num": n_period, "axis": -1},
        dask="parallelized",
        # dask cannot infer the resampled length.
        dask_gufunc_kwargs={"output_sizes": {"time": n_period}},
    ).isel(time=slice(nt))

    resampled_waveform = resampled_waveform.assign_coords(time=new_time)
    # Must drop both waveform variable and time dimension to avoid xarray
    # automatically reindexing the waveform according to the new axes.
    new_dset = dset.drop_vars(["waveform", "time"]).assign(waveform=resampled_waveform)
    new_dset.attrs["dt"] = dt
    return new_dset


class FilterLeg(StrEnum):
    """Which legs the matched Butterworth pair is applied to."""

    BOTH = auto()
    LF = auto()
    HF = auto()
    NONE = auto()


def _broadband_component(
    component: xr.Dataset,
    dt: float,
    config: BroadbandParameters,
    filter_legs: FilterLeg,
) -> xr.Dataset:
    """Amplify the HF and merge it with the LF for one component of a chunk."""
    component = component.squeeze("component")
    amp_model_fn, amp_model_freqs = SITE_AMP_MODELS[config.site_amp_version]

    # Zero-pad to a length a real FFT can transform efficiently, and
    # pre-compute the FFT output frequencies the amplification is
    # sampled at.
    n_fft = sp.fft.next_fast_len(component.sizes["time"], real=True)
    fft_freqs = np.fft.rfftfreq(n_fft, dt)

    hf = component["hf"].values
    pga = component["pga"].values
    distance = component["backarc_distance"].values
    backarc = ~np.isnan(distance)
    if config.backarc_model and backarc.any():
        # Back-arc attenuation comes before site amplification, so the nonlinear
        # site term sees the PGA of the attenuated HF (as merged: tapered and at the
        # broadband dt) rather than of the raw HF.
        factor = amplification.interpolate_frequencies(
            ABRAHAMSON_2016_BACKARC_FREQUENCIES,
            fft_freqs,
            abrahamson_2016_backarc(config.backarc_model, distance[backarc]),
        )
        hf = hf.copy()
        hf[backarc] = amplification.amplify_waveform(hf[backarc], factor, n_fft)
        pga = np.where(backarc, np.abs(hf).max(axis=-1), pga)

    # The amplification models require float64 inputs.
    amp = amp_model_fn(
        component["vs30"].values.astype(np.float64),
        component["vs30_sim"].values.astype(np.float64),
        pga.astype(np.float64) * G,
    )
    amp = amplification.interpolate_frequencies(amp_model_freqs, fft_freqs, amp)
    # Constrain the amplification to the [fmin, fmax] band, tapering
    # logarithmically at either end.
    amplification.amp_lowpass(fft_freqs, amp, config.fmin, config.fmidbot)
    amplification.amp_highpass(fft_freqs, amp, config.fhightop, config.fmax)

    hf = amplification.amplify_waveform(hf, amp, n_fft)
    lf = component["lf"].values
    if filter_legs in (FilterLeg.HF, FilterLeg.BOTH):
        hf = amplification.bwfilter(hf, dt, config.flo, amplification.Band.HIGHPASS)
    if filter_legs in (FilterLeg.LF, FilterLeg.BOTH):
        lf = amplification.bwfilter(lf, dt, config.flo, amplification.Band.LOWPASS)
    bb = component["lf"].copy(data=((hf + lf) * G).astype(np.float32))
    return bb.to_dataset(name="waveform")


def _process_bb_chunk(
    lf_waveform: xr.DataArray,
    hf_waveform: xr.DataArray,
    vs30: xr.DataArray,
    vs30_sim: xr.DataArray,
    hf_pga: xr.DataArray,
    backarc_distance: xr.DataArray | None = None,
    *,
    dt: float,
    config: BroadbandParameters,
    filter_legs: FilterLeg,
) -> xr.DataArray:
    """Compute broadband waveforms for a chunk of stations.

    `backarc_distance` is the back-arc model's distance at back-arc stations and
    NaN elsewhere, or None without a back-arc model.
    """
    # Only the index coordinates: the LF and HF files each carry their own
    # station latitude/longitude (at different precisions), which would
    # conflict when merged.
    chunk = xr.Dataset(
        {
            "lf": lf_waveform.reset_coords(drop=True),
            "hf": hf_waveform.reset_coords(drop=True),
            "pga": hf_pga.reset_coords(drop=True),
            "vs30": vs30.reset_coords(drop=True),
            "vs30_sim": vs30_sim.reset_coords(drop=True),
            "backarc_distance": (
                xr.full_like(vs30, np.nan)
                if backarc_distance is None
                else backarc_distance
            ).reset_coords(drop=True),
        }
    )
    # Site amplification depends on each component's PGA, and one component at
    # a time also bounds the float64 intermediates held in memory.
    bb = chunk.groupby("component").map(
        _broadband_component, dt=dt, config=config, filter_legs=filter_legs
    )
    return lf_waveform.copy(data=bb["waveform"].transpose(*lf_waveform.dims).values)


@cli.from_docstring(app)
@log_utils.log_call()
def combine_hf_and_lf(
    realisation_ffp: Annotated[Path, typer.Argument(dir_okay=False, exists=True)],
    sites_ffp: Annotated[Path, typer.Argument(dir_okay=False, exists=True)],
    low_frequency_waveform_file: Annotated[
        Path, typer.Argument(dir_okay=False, exists=True)
    ],
    high_frequency_waveform_file: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False)
    ],
    output_ffp: Annotated[Path, typer.Argument(dir_okay=False, writable=True)],
    filter_legs: Annotated[FilterLeg, typer.Option("--filter")] = FilterLeg.BOTH,
) -> None:
    """Combine low-frequency and high-frequency seismic waveforms.

    Parameters
    ----------
    realisation_ffp : Path
        Path to the realisation file containing parameters for the simulation.
    sites_ffp : Path
        Path to the site table of the simulated stations (see `workflow.sites`).
    low_frequency_waveform_file : Path
        File containing low-frequency waveform data.
    high_frequency_waveform_file : Path
        File containing high-frequency waveform data.
    output_ffp : Path
        Path to the output file where the combined broadband waveforms will be saved.
    filter_legs : FilterLeg
        Which legs to filter at the merge frequency: both (the default), only
        the LF or HF leg, or neither. Skip the LF filter when the solver has
        already low-passed the LF, so it is not filtered twice.
    """
    metadata = RealisationMetadata.read_from_realisation(realisation_ffp)
    broadband_config = BroadbandParameters.read_from_realisation_or_defaults(
        realisation_ffp, metadata.defaults_version
    )
    # Open lazily (no dask) and select the common stations *before* chunking.
    # The LF and HF files store stations in different orders, so selecting after
    # chunking is an all-to-all dask shuffle in which every output chunk depends
    # on every input chunk. This will result in materialising the whole array
    # in-memory. Selecting on the lazy backend arrays instead lets each dask
    # chunk read just its own stations from disk.
    lf = xr.open_dataset(low_frequency_waveform_file)
    lf = lf.drop_duplicates("station", keep="first")
    hf = xr.open_dataset(high_frequency_waveform_file)
    hf = hf.drop_duplicates("station", keep="first")

    common_stations = sorted(
        set(map(str, hf.station.values)) & set(map(str, lf.station.values))
    )
    # Chunk over stations only, so every chunk holds complete time
    # series for resampling, alignment and filtering.
    nt = max(len(lf["time"]), len(hf["time"]))
    n_stations = max(1, TARGET_CHUNK_BYTES // (3 * nt * np.float64().itemsize))
    chunking = {"component": -1, "station": n_stations, "time": -1}
    lf = lf.sel(station=common_stations).chunk(chunking)
    hf = hf.sel(station=common_stations).chunk(chunking)

    bb_dt = min(float(lf.attrs["dt"]), float(hf.attrs["dt"]))

    # Site amplification depends on the untapered HF PGA, except at stations the
    # back-arc factor attenuates (see `_broadband_component`).
    hf_pga = abs(hf["waveform"]).max("time")

    if not np.isclose(lf.attrs["dt"], bb_dt):
        lf = _resample_signal(lf, bb_dt)
    # The HF tail is tapered once, either for resampling or on its own, before
    # it is zero-padded onto the common time axis, to limit spectral leakage in
    # the amplification.
    if not np.isclose(hf.attrs["dt"], bb_dt):
        hf = _resample_signal(hf, bb_dt)
    else:
        hf["waveform"] = _taper_tail(hf["waveform"])

    lf_waveform, hf_waveform = _align_datasets(lf, hf, bb_dt)

    site_parameters = (
        sites.read_sites(sites_ffp)
        .loc[common_stations, ["vs30", "z1pt0", "z2pt5"]]
        .astype(np.float32)
        .to_xarray()
        .chunk(station=n_stations)
    )
    site_parameters["backarc"] = (
        "station",
        region_geo.in_backarc(lf["longitude"], lf["latitude"], region=metadata.region),
    )
    vs30 = site_parameters["vs30"]
    # The Vs30 the HF waveforms are amplified from, as recorded by hf-sim.
    vs30_sim = hf["vref"]

    backarc_distance = None
    if (
        broadband_config.backarc_model
        and region_geo.get_backarc(metadata.region) is None
    ):
        # No station is in the back-arc, so the model changes nothing.
        log_utils.get_logger(__name__).warning(
            "The region has no back-arc polygon; the back-arc model attenuates"
            " no station",
            region=metadata.region,
            backarc_model=str(broadband_config.backarc_model),
        )
    if broadband_config.backarc_model:
        source_config = SourceConfig.read_from_realisation(realisation_ffp)
        hypocentre = locate_hypocentre(
            source_config,
            RupturePropagationConfig.read_from_realisation(realisation_ffp),
        )
        distances = calculate_distances(source_config, hypocentre, lf)
        distance = getattr(distances, BACKARC_DISTANCES[broadband_config.backarc_model])
        backarc_distance = distance.where(site_parameters["backarc"]).chunk(
            station=n_stations
        )

    # map_blocks hands each block the matching station slice of every
    # argument. The output takes its coordinates from the LF waveform.
    bb_waveform = xr.map_blocks(
        _process_bb_chunk,
        lf_waveform,
        args=(hf_waveform, vs30, vs30_sim, hf_pga, backarc_distance),
        kwargs={"dt": bb_dt, "config": broadband_config, "filter_legs": filter_legs},
        template=lf_waveform.astype(np.float32),
    )
    attributes = {
        "units": "g",
        "dt": bb_dt,
        "flo": broadband_config.flo,
        "fmin": broadband_config.fmin,
        "fmidbot": broadband_config.fmidbot,
        "fhightop": broadband_config.fhightop,
        "fmax": broadband_config.fmax,
        "site_amp_model": str(broadband_config.site_amp_version),
        "backarc_model": str(broadband_config.backarc_model or "none"),
        "filter": str(filter_legs),
    }
    # The LF file's supergrid width describes the run that produced the
    # waveforms, and `im-calc` writes it into the IM file's root attributes,
    # so pass it on.
    attributes |= {
        name: lf.attrs[name]
        for name in sw4.SUPERGRID_WIDTH_ATTRIBUTES.values()
        if name in lf.attrs
    }
    bb = xr.Dataset(
        {"waveform": bb_waveform} | dict(site_parameters.data_vars),
        coords={
            "latitude": ("station", lf["latitude"].values),
            "longitude": ("station", lf["longitude"].values),
        },
        attrs=attributes,
    )
    # Alignment works in seconds from the origin; stamp the axis only on output.
    bb = bb.assign_coords(
        time=waveforms.time_axis(bb["time"].values, metadata.event_time)
    )

    bb.to_netcdf(
        output_ffp,
        engine="h5netcdf",
        encoding={
            "waveform": {
                "fletcher32": True,  # Add Fletcher-32 checksums for long-term storage.
            }
        },
    )
    realisations.append_log_entry(realisation_ffp)
