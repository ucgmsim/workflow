"""Source-to-site distances, shared by `bb-sim` and `im-calc`."""

import dataclasses

import numpy as np
import xarray as xr

from source_modelling import crs as source_crs
from source_modelling import sources
from workflow.realisations import RupturePropagationConfig, SourceConfig


def locate_hypocentre(
    source_config: SourceConfig, rupture_propagation: RupturePropagationConfig
) -> np.ndarray:
    """Locate a realisation's hypocentre.

    Parameters
    ----------
    source_config : SourceConfig
        The source geometries of the realisation.
    rupture_propagation : RupturePropagationConfig
        The rupture propagation of the realisation, placing the hypocentre on its
        initial fault.

    Returns
    -------
    np.ndarray
        The hypocentre, in latitude, longitude, depth (metres) format.
    """
    return source_config.source_geometries[
        rupture_propagation.initial_fault
    ].fault_coordinates_to_wgs_depth_coordinates(rupture_propagation.hypocentre)


@dataclasses.dataclass
class Distances:
    """Source-to-site distance measures, in kilometres."""

    rrup: xr.DataArray
    """Shortest distance to the rupture plane."""
    rjb: xr.DataArray
    """Shortest distance to the surface projection of the rupture."""
    hyp: xr.DataArray
    """Distance to the hypocentre."""
    epi: xr.DataArray
    """Distance to the epicentre."""
    rx: xr.DataArray | None = None
    """Strike-normal distance (GC2 T). Only defined for planar sources."""
    ry: xr.DataArray | None = None
    """Strike-parallel coordinate (GC2 U). Only defined for planar sources."""
    ry0: xr.DataArray | None = None
    """Strike-parallel distance off the end of the rupture (0 within its along-strike extent). Only defined for planar sources."""

    def as_dict(self) -> dict[str, xr.DataArray]:
        """Map distance measure name to distances, omitting undefined measures.

        Returns
        -------
        dict
            A map from distance measure name to per-station distances.
        """
        return {
            field.name: value
            for field in dataclasses.fields(self)
            if (value := getattr(self, field.name)) is not None
        }


def calculate_distances(
    source_geometries: SourceConfig,
    hypocentre: np.ndarray,
    stations: xr.Dataset,
) -> Distances:
    """Calculate source-to-site distances for every station.

    Parameters
    ----------
    source_geometries : SourceConfig
        The source geometries of the realisation.
    hypocentre : np.ndarray
        The hypocentre, in latitude, longitude, depth format.
    stations : xr.Dataset
        A dataset with per-station `latitude` and `longitude`, such as a waveform
        file.

    Returns
    -------
    Distances
        The distance measures for each station, in kilometres. `rx` and `ry`
        are only calculated if every source in the realisation is planar.
    """
    latitude = stations.latitude.values
    longitude = stations.longitude.values
    station_locations = np.stack((latitude, longitude), axis=-1)
    # Distances to the hypocentre and epicentre are straight lines in the
    # sources' CRS, the realisation's, like the distances to the sources.
    crs = source_crs.check_same_crs(*source_geometries.source_geometries.values())
    projected_stations = source_crs.wgs_depth_to_projected(station_locations, crs)
    projected_hypocentre = source_crs.wgs_depth_to_projected(hypocentre, crs)

    # TODO: Cannot use the vectorised form of rjb and rrup just yet because
    # source modelling lacks the vectorised calculations on the Point class.
    rrup = xr.DataArray(
        np.array(
            [
                min(
                    source.rrup_distance(np.append(station, 0))
                    for source in source_geometries.source_geometries.values()
                )
                for station in station_locations
            ]
        )
        / 1000,
        dims=["station"],
        coords={"station": stations.station},
    )
    rjb = xr.DataArray(
        np.array(
            [
                min(
                    source.rjb_distance(np.append(station, 0))
                    for source in source_geometries.source_geometries.values()
                )
                for station in station_locations
            ]
        )
        / 1000,
        dims=["station"],
        coords={"station": stations.station},
    )

    hyp = xr.DataArray(
        np.linalg.norm(
            np.c_[projected_stations, np.zeros_like(latitude)] - projected_hypocentre,
            axis=1,
        )
        / 1000,
        dims=["station"],
        coords={"station": stations.station},
    )
    epi = xr.DataArray(
        np.linalg.norm(projected_stations - projected_hypocentre[:2], axis=1) / 1000,
        dims=["station"],
        coords={"station": stations.station},
    )

    distances = Distances(rrup=rrup, rjb=rjb, hyp=hyp, epi=epi)
    all_faults_have_rx_ry = all(
        isinstance(source, sources.Plane | sources.Fault)
        for source in source_geometries.source_geometries.values()
    )
    if all_faults_have_rx_ry:
        faults = list(source_geometries.source_geometries.values())
        rx, ry = sources.multi_fault_rx_ry_distance(
            faults,  # ty: ignore[invalid-argument-type]
            station_locations,
        )
        rx /= 1000.0
        ry /= 1000.0
        ry0 = (
            sources.ry0_distance(
                faults,  # ty: ignore[invalid-argument-type]
                station_locations,
            )
            / 1000.0
        )
        distances.rx = xr.DataArray(
            rx,
            dims="station",
            coords={"station": stations.station},
        )
        distances.ry = xr.DataArray(
            ry, dims="station", coords={"station": stations.station}
        )
        distances.ry0 = xr.DataArray(
            ry0, dims="station", coords={"station": stations.station}
        )

    return distances
