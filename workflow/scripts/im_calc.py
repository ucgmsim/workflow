"""Intensity Measure Calculation.

Description
-----------
Calculate intensity measures from broadband waveform files.

Inputs
------
A realisation file containing metadata configuration.

Typically, this information comes from a stage like [NSHM To Realisation](#nshm-to-realisation).

Outputs
-------
A CSV containing intensity measure summary statistics.

Environment
-----------
Can be run in the cybershake container. Can also be run from your own computer using the `im-calc` command which is installed after running `pip install ucgmsim-workflow@git+https://github.com/ucgmsim/workflow`.

Usage
-----
`im-calc [OPTIONS] REALISATION_FFP BROADBAND_SIMULATION_FFP OUTPUT_PATH`

For More Help
-------------
See the output of `im-calc --help`.
"""

import dataclasses
import functools
import warnings
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Annotated

import dask
import dask.system
import numpy as np
import numpy.typing as npt
import pyproj
import shapely
import threadpoolctl
import typer
import xarray as xr

import gm_models
import region_geo
from IM import ims
from IM.ims import IM
from qcore import cli
from source_modelling.sources import IsSource, Point
from workflow import crs as realisation_crs
from workflow import realisations, sw4
from workflow.distances import Distances, calculate_distances, locate_hypocentre
from workflow.realisations import (
    DomainParameters,
    EmpiricalParameters,
    IntensityMeasureCalculationParameters,
    Magnitudes,
    Rakes,
    RealisationMetadata,
    RupturePropagationConfig,
    SourceConfig,
)
from workflow.sites import OBSERVATION_STATION_PATTERN
from workflow.waveforms import Component

app = typer.Typer()

OPENBLAS_BUFFER_SLOTS = 128
"""Buffer slots in numpy's bundled OpenBLAS: two for each of the 64 threads it is built for."""

COORDINATE_METADATA = {
    "station": {"description": "Station identifiers"},
    "vs30": {
        "description": "Average shear-wave velocity to 30m depth",
        "units": "m/s",
    },
    "z1pt0": {
        "description": "Depth to the 1.0 km/s shear-wave velocity horizon",
        "units": "km",
    },
    "z2pt5": {
        "description": "Depth to the 2.5 km/s shear-wave velocity horizon",
        "units": "km",
    },
    "backarc": {"description": "In the back-arc polygon of the realisation's region"},
    "epi": {"description": "Epicentral distance", "units": "km"},
    "hyp": {"description": "Hypocentral distance", "units": "km"},
    "rrup": {"description": "Rupture distance", "units": "km"},
    "rjb": {"description": "Joyner-Boore distance", "units": "km"},
    "rx": {"description": "Generalised strike-normal distance (GC2 T)", "units": "km"},
    "ry": {
        "description": "Generalised strike-parallel coordinate (GC2 U)",
        "units": "km",
    },
    "ry0": {
        "description": "Strike-parallel distance off the end of the rupture",
        "units": "km",
    },
    "supergrid_depth": {
        "description": (
            "Penetration of the station into the solver's absorbing layer. "
            "0 = interior (valid ground motion); > 0 = inside the damped, "
            "coordinate-stretched sponge, where the trace is NOT a "
            "ground-motion prediction and should be excluded (recommended "
            "threshold: supergrid_depth > 0); NaN = not reported by this "
            "solver, i.e. unknown rather than clean."
        ),
        "units": "m",
    },
    "supergrid_depth_gp": {
        "description": (
            "Penetration of the station into the solver's absorbing layer, "
            "in grid points. Same three states as supergrid_depth (0 = "
            "interior; > 0 = inside the sponge, the trace is NOT a "
            "ground-motion prediction; NaN = not reported by this solver) "
            "and the same recommended threshold of > 0."
        ),
        "units": "gridpoints",
    },
    "latitude": {"description": "Station latitude", "units": "degrees"},
    "longitude": {"description": "Station longitude", "units": "degrees"},
    "frequency": {"description": "Frequency of motion", "units": "Hz"},
    "period": {"description": "Period of motion", "units": "s"},
}

IM_METADATA = {
    IM.PGA: "Peak ground acceleration",
    IM.PGV: "Peak ground velocity",
    IM.PGD: "Peak ground displacement",
    IM.CAV: "Cumulative absolute velocity",
    IM.CAV5: "Cumulative absolute velocity (above 5 cm/s^2)",
    IM.AI: "Arias intensity",
    IM.Ds575: "Significant duration (5-75%)",
    IM.Ds595: "Significant duration (5-95%)",
    IM.pSA: "Pseudo-spectral acceleration",
    IM.FAS: "Fourier amplitude spectrum",
    IM.MMI: "Modified Mercalli intensity, from PGV (Worden et al. 2012)",
}


IM_UNITS = {
    IM.PGA: "g",
    IM.PGV: "cm/s",
    IM.PGD: "cm",
    IM.CAV: "m/s",
    IM.CAV5: "m/s",
    IM.AI: "m/s",
    IM.Ds575: "s",
    IM.Ds595: "s",
    IM.FAS: "g * s",
    IM.pSA: "g",
    IM.MMI: "1",
}


EMPIRICAL_IM_NAMES = {
    IM.PGA: "PGA",
    IM.PGV: "PGV",
    IM.CAV: "CAV",
    IM.AI: "AI",
    IM.Ds575: "Ds575",
    IM.Ds595: "Ds595",
    IM.pSA: "pSA",
}


EMPIRICAL_COMPONENTS = {
    IM.PGA: "rotd50",
    IM.PGV: "rotd50",
    IM.pSA: "rotd50",
    IM.CAV: "geom",
    IM.AI: "geom",
    IM.Ds575: "geom",
    IM.Ds595: "geom",
}
"""The component each ground motion model's estimate of an IM describes.
Amplitude models predict RotD50; duration and energy models predict the
geometric mean."""


EMPIRICAL_STATISTIC_METADATA = {
    "mean": "Mean of the natural logarithm of {description}",
    "std_Total": "Total standard deviation of the natural logarithm of {description}",
    "std_Inter": "Between-event standard deviation of the natural logarithm of {description}",
    "std_Intra": "Within-event standard deviation of the natural logarithm of {description}",
}


def _supergrid_coordinates(dataset: xr.Dataset) -> dict[str, xr.DataArray]:
    """Extract the absorbing-layer penetration coordinates from a waveform file, NaN where unreported."""

    return {
        name: (
            dataset.coords[name].astype(np.float32).compute()
            if name in dataset.coords
            else xr.full_like(dataset.station, np.nan, dtype=np.float32)
        )
        for name in sw4.SUPERGRID_DEPTH_COORDINATES.values()
    }


def _supergrid_attributes(
    dataset: xr.Dataset, supergrid: dict[str, xr.DataArray]
) -> dict[str, str | float]:
    """Describe the absorbing layer at the root of the IM file."""
    depth = supergrid.get("supergrid_depth")
    if depth is None or not bool(np.isfinite(depth).any()):
        return {}

    attributes: dict[str, str | float] = {"absorbing_layer": "sw4_supergrid"}
    for attribute_name in sw4.SUPERGRID_WIDTH_ATTRIBUTES.values():
        if attribute_name in dataset.attrs:
            attributes[attribute_name] = float(dataset.attrs[attribute_name])
    return attributes


def add_station_parameters(
    dtree: xr.DataTree, station_parameters: dict[str, xr.DataArray]
) -> xr.DataTree:
    """Attach per-station parameters as coordinates on every leaf of the tree.

    Parameters
    ----------
    dtree : xr.DataTree
        The tree of intensity measure datasets.
    station_parameters : dict
        A map from parameter name (distance and site measures) to the
        per-station values.

    Returns
    -------
    xr.DataTree
        The tree, with the parameters attached to every dataset containing
        data.
    """

    def parameterise(dataset: xr.Dataset) -> xr.Dataset:
        if not dataset.data_vars:
            return dataset

        dataset = dataset.copy(deep=False)
        dataset.coords.update(station_parameters)
        return dataset

    dtree = dtree.map_over_datasets(parameterise)

    return dtree


def add_units(dtree: xr.DataTree) -> xr.DataTree:
    """Annotate coordinates and intensity measures with units and descriptions.

    Parameters
    ----------
    dtree : xr.DataTree
        The tree of intensity measure datasets.

    Returns
    -------
    xr.DataTree
        The tree, with unit and description metadata attached.
    """

    def unitify(dataset: xr.Dataset) -> xr.Dataset:
        if not dataset.data_vars:
            return dataset

        dataset = dataset.copy(deep=False)

        for name, description in COORDINATE_METADATA.items():
            if name not in dataset.coords:
                continue
            dataset.coords[name].attrs.update(description)

        if "name" not in dataset.attrs:
            return dataset

        name = dataset.attrs["name"]

        for data_var in dataset.data_vars.values():
            data_var.attrs["units"] = IM_UNITS[name]

        description = IM_METADATA[name]
        dataset.attrs["description"] = description
        return dataset

    dtree = dtree.map_over_datasets(unitify)

    return dtree


def _to_lon_lat(geometry: shapely.Geometry, crs: pyproj.CRS) -> shapely.Geometry:
    """Move a geometry from a projected CRS to WGS84 (longitude, latitude).

    Parameters
    ----------
    geometry : shapely.Geometry
        The geometry, (easting, northing) in `crs`.
    crs : pyproj.CRS
        The projected CRS of `geometry`.

    Returns
    -------
    shapely.Geometry
        The geometry in (longitude, latitude), the axis order of WKT.
    """
    _, to_wgs84 = realisation_crs.transformers(crs)
    # The transformer is `always_xy`: (easting, northing) in, (lon, lat) out.
    return shapely.transform(
        geometry, lambda c: np.column_stack(to_wgs84.transform(c[:, 0], c[:, 1]))
    )


def _source_polygon(source_geometries: dict[str, IsSource]) -> shapely.Geometry:
    """Extract source polygon in longitude, latitude format.

    Parameters
    ----------
    source_geometries : dict[str, IsSource]
        Realisation faults.

    Returns
    -------
    Geometry
        The union of all fault geometries.
    """
    geometries = [
        _to_lon_lat(fault.geometry, fault.crs) for fault in source_geometries.values()
    ]
    return shapely.normalize(shapely.union_all(geometries))


def _trace_polygon(source_geometries: dict[str, IsSource]) -> shapely.Geometry:
    """Extract trace polygon in longitude, latitude format.

    Parameters
    ----------
    source_geometries : dict[str, IsSource]
        Realisation faults.

    Returns
    -------
    Geometry
        The union of all traces of geometries (for geometries that have traces).
    """
    geometries = [
        _to_lon_lat(fault.trace_geometry, fault.crs)
        for fault in source_geometries.values()
        if not isinstance(fault, Point)
    ]

    return shapely.normalize(shapely.union_all(geometries))


@dataclasses.dataclass
class SourceParameters:
    """Rupture parameters describing the realisation as a single source."""

    mag: float
    """The total moment magnitude of the rupture."""
    avg_rake: float
    """The moment-averaged rake angle (degrees)."""
    avg_dip: float
    """The moment-averaged dip angle (degrees)."""
    avg_ztor: float
    """The moment-averaged depth to the top of the rupture (km)."""
    avg_zbot: float
    """The moment-averaged depth to the bottom of the rupture (km)."""
    avg_width: float
    """The moment-averaged down-dip width of the rupture (km)."""
    hypo_depth: float
    """The depth of the hypocentre (km)."""


def calculate_source_parameters(
    source_config: SourceConfig,
    magnitudes: Magnitudes,
    rakes: Rakes,
    hypocentre: np.ndarray,
) -> SourceParameters:
    """Reduce a multi-fault realisation to a single set of rupture parameters.

    Ground motion models describe a rupture with a single magnitude, rake,
    dip and depth. Multi-fault realisations are collapsed into these by
    averaging each fault's contribution, weighted by its moment.

    Parameters
    ----------
    source_config : SourceConfig
        The source geometries of the realisation.
    magnitudes : Magnitudes
        The per-fault magnitudes, used for the moment weighting.
    rakes : Rakes
        The per-fault rake angles.
    hypocentre : np.ndarray
        The hypocentre, in latitude, longitude, depth (metres) format.

    Returns
    -------
    SourceParameters
        The rupture parameters of the realisation as a whole.
    """
    mag = magnitudes.total_magnitude

    avg_rake_vector = magnitudes.moment_averaged(rakes.as_vectors())
    avg_rake = np.degrees(np.arctan2(avg_rake_vector[1], avg_rake_vector[0]))

    avg_dip_vector = magnitudes.moment_averaged(
        {
            k: np.array([np.cos(np.radians(f.dip)), np.sin(np.radians(f.dip))])
            for k, f in source_config.source_geometries.items()
        }
    )
    avg_dip = np.degrees(np.arctan2(avg_dip_vector[1], avg_dip_vector[0]))

    avg_ztor = magnitudes.moment_averaged(
        {k: f.top_m / 1000.0 for k, f in source_config.source_geometries.items()}
    )
    avg_zbot = magnitudes.moment_averaged(
        {k: f.bottom_m / 1000.0 for k, f in source_config.source_geometries.items()}
    )
    avg_width = magnitudes.moment_averaged(
        {k: f.width for k, f in source_config.source_geometries.items()}
    )

    return SourceParameters(
        mag=mag,
        avg_rake=float(avg_rake),
        avg_dip=float(avg_dip),
        avg_ztor=avg_ztor,
        avg_zbot=avg_zbot,
        avg_width=avg_width,
        hypo_depth=float(hypocentre[2]) / 1000.0,
    )


@dataclasses.dataclass
class SiteParameters:
    """Per-station site parameters."""

    vs30: xr.DataArray
    """Average shear-wave velocity to 30m depth (m/s)."""
    z1pt0: xr.DataArray
    """Depth to the 1.0 km/s shear-wave velocity horizon (km)."""
    z2pt5: xr.DataArray
    """Depth to the 2.5 km/s shear-wave velocity horizon (km)."""
    backarc: xr.DataArray
    """Whether the station is in the back-arc polygon of the realisation's region
    (`region_geo.in_backarc`: for ``nz`` the 2022 NZ NSHM polygon). False for
    every station in a region without one."""

    def as_dict(self) -> dict[str, xr.DataArray]:
        """Map site parameter name to per-station values.

        Returns
        -------
        dict
            A map from site parameter name to per-station values.
        """
        return {
            field.name: getattr(self, field.name) for field in dataclasses.fields(self)
        }


def read_site_parameters(broadband: xr.Dataset, region: str) -> SiteParameters:
    """Read the site parameters `bb-sim` carries over from the site table.

    Parameters
    ----------
    broadband : xr.Dataset
        The broadband waveforms, with per-station `vs30`, `z1pt0` and
        `z2pt5` variables.
    region : str
        The realisation's region (`metadata.region`), whose back-arc polygon
        locates the back-arc stations.

    Returns
    -------
    SiteParameters
        The site parameters, with the stations located in the back-arc as
        `bb-sim` locates them.
    """
    # One float per station; load them eagerly rather than letting them
    # propagate as dask arrays into the distance/site coordinates.
    return SiteParameters(
        **{
            name: broadband[name].astype(np.float64).load()
            for name in ("vs30", "z1pt0", "z2pt5")
        },
        backarc=xr.DataArray(
            region_geo.in_backarc(
                broadband["longitude"], broadband["latitude"], region=region
            ),
            dims="station",
            coords={"station": broadband["station"].values},
        ),
    )


def empirical_inputs(
    source_parameters: SourceParameters,
    site_parameters: SiteParameters,
    distances: Distances,
) -> xr.Dataset:
    """Assemble the rupture context ground motion models are evaluated against.

    Parameters
    ----------
    source_parameters : SourceParameters
        The rupture parameters of the realisation.
    site_parameters : SiteParameters
        The per-station site parameters.
    distances : Distances
        The per-station source-to-site distances.

    Returns
    -------
    xr.Dataset
        A dataset of the rupture and site variables `gm_models` reads. Site
        and distance variables vary over the station dimension, rupture
        variables are scalars.
    """
    return xr.Dataset(
        {
            "mag": source_parameters.mag,
            "dip": source_parameters.avg_dip,
            "rake": source_parameters.avg_rake,
            "ztor": source_parameters.avg_ztor,
            "zbot": source_parameters.avg_zbot,
            "width": source_parameters.avg_width,
            "hypo_depth": source_parameters.hypo_depth,
            "vs30": site_parameters.vs30,
            "z1pt0": site_parameters.z1pt0,
            "z2pt5": site_parameters.z2pt5,
            "vs30measured": False,
            "backarc": site_parameters.backarc,
        }
        | distances.as_dict()
        # `gm_models` names the hypocentral distance `rhypo` (BCH_16 slab).
        | {"rhypo": distances.hyp}
    )


EMPIRICAL_STATISTIC_NAMES = {
    "ln_mean": "mean",
    "std_total": "std_Total",
    "std_inter": "std_Inter",
    "std_intra": "std_Intra",
}
"""The output name of each `gm_models` statistic kept in the IM file."""


def annotate_empirical(dataset: xr.Dataset, im_name: IM, model_name: str) -> xr.Dataset:
    """Attach units and descriptions to an empirical intensity measure dataset.

    Ground motion models predict the distribution of the natural logarithm
    of an intensity measure, so the values are dimensionless. The units of
    the intensity measure itself are recorded in the `log_units` attribute.

    Parameters
    ----------
    dataset : xr.Dataset
        The dataset of statistics, named as in `EMPIRICAL_STATISTIC_NAMES`.
    im_name : IM
        The intensity measure the dataset describes.
    model_name : str
        The ground motion model (or logic tree) that produced the dataset.

    Returns
    -------
    xr.Dataset
        The dataset, with metadata attached.
    """
    dataset = dataset.copy(deep=False)
    description = IM_METADATA[im_name]

    for statistic, data_var in dataset.data_vars.items():
        data_var.attrs["units"] = "dimensionless"
        data_var.attrs["log_units"] = IM_UNITS[im_name]
        if statistic in EMPIRICAL_STATISTIC_METADATA:
            data_var.attrs["description"] = EMPIRICAL_STATISTIC_METADATA[
                str(statistic)
            ].format(description=description)

    dataset.attrs["intensity_measure"] = str(im_name)
    dataset.attrs["model"] = model_name
    dataset.attrs["component"] = EMPIRICAL_COMPONENTS[im_name]
    dataset.attrs["description"] = (
        f"{description} predicted by the {model_name} ground motion model"
    )
    return dataset


def calculate_empirical(
    empirical_config: EmpiricalParameters,
    source_parameters: SourceParameters,
    site_parameters: SiteParameters,
    distances: Distances,
    intensity_measures: list[IM],
    periods: npt.NDArray[np.float64],
) -> dict[str, xr.Dataset]:
    """Calculate empirical intensity measures from ground motion models.

    Each model in the empirical configuration is evaluated for each
    intensity measure a ground motion model can predict. Combinations that
    a model does not support are skipped with a warning.

    Parameters
    ----------
    empirical_config : EmpiricalParameters
        The tectonic type and models to evaluate.
    source_parameters : SourceParameters
        The rupture parameters of the realisation.
    site_parameters : SiteParameters
        The per-station site parameters.
    distances : Distances
        The per-station source-to-site distances.
    intensity_measures : list of IM
        The intensity measures to calculate.
    periods : np.ndarray
        The periods to calculate pSA at.

    Returns
    -------
    dict
        A map from data tree path (`{im}/empirical/{model}`) to the log-mean
        and log-standard deviation of that intensity measure.
    """
    inputs = (
        empirical_inputs(source_parameters, site_parameters, distances)
        .to_dataframe()
        .rename_axis("station")
    )

    empirical_results: dict[str, xr.Dataset] = {}
    model_ims = [im for im in intensity_measures if im in EMPIRICAL_IM_NAMES]
    # HACK: gm_models rejects a whole pSA call if any period is outside the
    # model's range, and does not yet expose that range from Python. Clip to
    # the NSHM 2022 logic tree's [0.01, 10] s until it does, and pad the rest
    # with NaN so the empirical node shares its parent's period axis.
    all_periods = periods
    periods = periods[(periods >= 0.01) & (periods <= 10.0)]

    for model_name in empirical_config.models:
        for im_name in model_ims:
            try:
                run = (
                    gm_models.run_nshm2022
                    if model_name == "NSHM2022"
                    else getattr(gm_models, model_name).run
                )
                dataset = run(
                    empirical_config.tect_type,
                    inputs,
                    EMPIRICAL_IM_NAMES[im_name],
                    periods,
                )
            except ValueError as e:
                warnings.warn(
                    f"Skipping empirical {im_name} for {model_name}: {e}",
                    stacklevel=1,
                )
                continue

            statistics = {
                name: output_name
                for name, output_name in EMPIRICAL_STATISTIC_NAMES.items()
                if name in dataset
            }
            dataset = dataset[list(statistics)].rename(statistics)
            dataset.attrs = {}
            if "period" in dataset.dims:
                dataset = dataset.reindex(period=all_periods)
            empirical_results[f"{im_name}/empirical/{model_name}"] = annotate_empirical(
                dataset, im_name, model_name
            )

    return empirical_results


def _im_function_map(
    dt: float,
    psa_periods: npt.NDArray[np.float64],
    fas_frequencies: npt.NDArray[np.float64],
) -> dict[IM, Callable[[xr.DataArray], xr.Dataset]]:
    """Map intensity measures to their calculation functions."""
    return {
        IM.PGA: ims.peak_ground_acceleration,
        IM.PGV: functools.partial(ims.peak_ground_velocity, dt=dt),
        IM.PGD: functools.partial(ims.peak_ground_displacement, dt=dt),
        IM.CAV: functools.partial(ims.cumulative_absolute_velocity, dt=dt),
        IM.CAV5: functools.partial(
            ims.cumulative_absolute_velocity, dt=dt, threshold=5.0
        ),
        IM.AI: functools.partial(ims.arias_intensity, dt=dt),
        IM.Ds575: functools.partial(ims.ds575, dt=dt),
        IM.Ds595: functools.partial(ims.ds595, dt=dt),
        IM.pSA: functools.partial(
            ims.pseudo_spectral_acceleration,
            periods=psa_periods,
            dt=dt,
        ),
        IM.FAS: functools.partial(
            ims.fourier_amplitude_spectra,
            dt=dt,
            freqs=fas_frequencies,
        ),
    }


def _calculate_simulated_ims(
    waveform: xr.DataArray,
    intensity_measures: Iterable[IM],
    im_function_map: Mapping[IM, Callable[[xr.DataArray], xr.Dataset]],
) -> dict[str, xr.Dataset]:
    """Calculate the requested intensity measures from the waveforms.

    MMI is derived from PGV rather than from the waveform. PGV is computed
    once and reused for MMI. When MMI is requested without PGV, PGV is
    computed for it but not returned.

    Parameters
    ----------
    waveform : xr.DataArray
        Acceleration waveforms (g), possibly dask-backed.
    intensity_measures : iterable of IM
        The intensity measures to calculate.
    im_function_map : mapping of IM to callable
        The waveform-to-dataset function for each IM except MMI.

    Returns
    -------
    dict of str to xr.Dataset
        One dataset per requested intensity measure.
    """
    intensity_measures = list(intensity_measures)
    results: dict[str, xr.Dataset] = {
        im: im_function_map[im](waveform) for im in intensity_measures if im != IM.MMI
    }
    if IM.MMI in intensity_measures:
        pgv = results.get(IM.PGV)
        if pgv is None:
            pgv = im_function_map[IM.PGV](waveform)
        results[IM.MMI] = ims.worden_mmi_from_pgv(pgv)
    return results


def _write_intensity_measures(dtree: xr.DataTree, output_path: Path) -> None:
    """Compute the lazy intensity measures and write them to `output_path`.

    The FAS kernel calls BLAS from every dask worker. Each calling thread takes
    an OpenBLAS buffer slot, and so does each of OpenBLAS's own threads, which
    keep theirs when BLAS is limited to one thread. Running out of slots can
    corrupt memory, so limit BLAS and cap the workers at the slots left.
    """
    blas_threads = max(
        (
            pool["num_threads"]
            for pool in threadpoolctl.threadpool_info()
            if pool["user_api"] == "blas"
        ),
        default=1,
    )
    # An OpenBLAS built for more threads has at least two slots for each.
    free_slots = max(OPENBLAS_BUFFER_SLOTS - blas_threads, blas_threads)
    num_workers = min(dask.config.get("num_workers", dask.system.CPU_COUNT), free_slots)
    with (
        threadpoolctl.threadpool_limits(limits=1, user_api="blas"),
        dask.config.set(num_workers=num_workers),
    ):
        dtree.to_netcdf(output_path)


@cli.from_docstring(app)
def calculate_intensity_measures(
    realisation_ffp: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, writable=True)
    ],
    broadband_simulation_ffp: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False)
    ],
    output_path: Annotated[Path, typer.Argument(dir_okay=False, writable=True)],
    simulated_stations: Annotated[bool, typer.Option()] = True,
    override_ims: Annotated[list[IM] | None, typer.Option("-i", "--im")] = None,
    empirical: Annotated[bool, typer.Option()] = True,
) -> None:
    """Calculate intensity measures for simulation data.

    Parameters
    ----------
    realisation_ffp : Path
        Path to the realisation file.
    broadband_simulation_ffp : Path
        Path to the broadband simulation waveforms, carrying each station's
        `vs30`, `z1pt0` and `z2pt5`, as `bb-sim` writes.
    output_path : Path
        Output directory for IM calc summary statistics.
    simulated_stations : bool, default True
        If passed, calculate for simulated stations.
    override_ims : list of str
        Intensity measures to calculate. If not set, reads from the realisation file.
    empirical : bool, default True
        If passed, additionally estimate intensity measures from the ground
        motion models in the realisation file.
    """
    metadata = RealisationMetadata.read_from_realisation(realisation_ffp)
    intensity_measure_parameters = (
        IntensityMeasureCalculationParameters.read_from_realisation_or_defaults(
            realisation_ffp, metadata.defaults_version
        )
    )
    source_geometries = SourceConfig.read_from_realisation(realisation_ffp)
    domain_parameters = DomainParameters.read_from_realisation(realisation_ffp)
    rup_prop_config = RupturePropagationConfig.read_from_realisation(realisation_ffp)
    magnitudes = Magnitudes.read_from_realisation(realisation_ffp)

    # Chunk over stations only: `component` and `time` must each be a single
    # chunk because the IM kernels take them as core dimensions, and the
    # file's own on-disk chunking may split either. Dask sizes the station
    # chunks from its `array.chunk-size` config.
    broadband = xr.open_dataset(broadband_simulation_ffp).chunk(
        {"component": -1, "time": -1, "station": "auto"}
    )
    # The IM kernels read components by position, so pin the stored order.
    broadband = broadband.sel(component=list(Component))
    dt = broadband.attrs["dt"]
    if broadband.attrs["units"] == "cm/s^2":
        broadband["waveform"] = broadband["waveform"] / 981.0

    if not simulated_stations:
        broadband = broadband.isel(
            station=broadband.station.str.match(OBSERVATION_STATION_PATTERN).values
        )

    supergrid = _supergrid_coordinates(broadband)

    intensity_measures = override_ims or intensity_measure_parameters.ims

    psa_periods = np.array(intensity_measure_parameters.valid_periods, dtype=np.float64)

    nyquist_frequency = 1 / (2 * dt)

    fas_frequencies = intensity_measure_parameters.fas_frequencies
    fas_frequencies = fas_frequencies[fas_frequencies <= nyquist_frequency]

    im_function_map = _im_function_map(dt, psa_periods, fas_frequencies)

    hypocentre = locate_hypocentre(source_geometries, rup_prop_config)
    distances = calculate_distances(source_geometries, hypocentre, broadband)
    rakes = Rakes.read_from_realisation(realisation_ffp)
    source_parameters = calculate_source_parameters(
        source_geometries, magnitudes, rakes, hypocentre
    )

    im_results: dict[str, xr.Dataset] = _calculate_simulated_ims(
        broadband.waveform, intensity_measures, im_function_map
    )

    attributes = {
        "hypo_lat": hypocentre[0],
        "hypo_lon": hypocentre[1],
        "source": shapely.to_wkt(_source_polygon(source_geometries.source_geometries)),
        "trace": shapely.to_wkt(_trace_polygon(source_geometries.source_geometries)),
        "domain": shapely.to_wkt(
            _to_lon_lat(domain_parameters.domain.polygon, domain_parameters.domain.crs)
        ),
        "magnitude": magnitudes.total_magnitude,
        "event": metadata.name,
        "rake": source_parameters.avg_rake,
        "dip": source_parameters.avg_dip,
        "ztor": source_parameters.avg_ztor,
        "zbot": source_parameters.avg_zbot,
        "hypo_depth": source_parameters.hypo_depth,
    } | _supergrid_attributes(broadband, supergrid)

    site_parameters = read_site_parameters(broadband, metadata.region)
    if metadata.event_time is not None:
        attributes["event_time"] = metadata.event_time.isoformat()

    if empirical:
        empirical_parameters = EmpiricalParameters.read_from_realisation_or_defaults(
            realisation_ffp, metadata.defaults_version
        )
        im_results |= calculate_empirical(
            empirical_parameters,
            source_parameters,
            site_parameters,
            distances,
            intensity_measures,
            psa_periods,
        )
        attributes["tect_type"] = str(empirical_parameters.tect_type)

    dtree = xr.DataTree.from_dict(im_results, nested=True)

    dtree.attrs = attributes

    dtree = add_station_parameters(
        dtree,
        distances.as_dict()
        | site_parameters.as_dict()
        | {"latitude": broadband["latitude"], "longitude": broadband["longitude"]}
        | supergrid,
    )
    dtree = add_units(dtree)

    _write_intensity_measures(dtree, output_path)
    realisations.append_log_entry(realisation_ffp)
