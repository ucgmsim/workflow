"""NZCVM as the medium of the high-frequency simulation.

`hf_simulation.GridMedium` traces rays through a grid. :func:`sample_medium` fills one from
the realisation's NZCVM, in files that the simulation's worker processes map with
:func:`open_medium`: the grid takes gigabytes, so there is one copy for all of them. NZCVM
itself takes gigabytes too, and only the process that samples it loads it.

The ground just under a station matters more than the rest and changes faster, so each
station also has a column of its own.

Depths are below the ground, as they are in the 1-D model, so the ground is flat here.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyproj
import shapely
import threadpoolctl
from nzcvm.config.layers.backus import BackusAveragedLayerConfig

import hf_simulation
from workflow import velocity_model
from workflow.crs import wgs_depth_to_projected
from workflow.realisations import NZCVMSettings

STEP_KM = 0.2
"""Default distance between the grid's columns."""
MARGIN_KM = 10.0
"""How far the grid reaches past the sources and stations, for rays that swing out."""
# In whole metres first, so that every level is exactly one of the samples.
_LEVELS_M = np.r_[
    0:200:50,
    200:600:100,
    600:2000:200,
    2000:4000:400,
    4000:8000:1000,
    8000:30000:2000,
    30000:303000:4000,
]
LEVELS_KM = _LEVELS_M / 1000.0
"""Depths of the grid's levels. A grid stops one level past those around its deepest source.

No ray goes below its source, so nothing deeper is read. The extra level is there because
the last one averages only the ground above it, and the ones that rays read must not."""
SAMPLES_KM = (
    np.union1d(_LEVELS_M, np.r_[0:200:10, 200:4000:50, 4000:303000:1000]) / 1000.0
)
"""Depths at which NZCVM is read, to average onto the levels. The value at a level alone is
wrong where the ground jumps between levels: at the edges of basins, it more than doubles
the median error in t*."""
COLUMN_BOTTOM_KM = 60.0
"""The least depth of a station's column. It is below the crust, so that the column's levels
are the same for every crustal rupture."""

POINTS_PER_QUERY = 500_000
"""Points read from NZCVM at once, in whole columns. A quarter as many take longer, and four
times as many do not take less."""

COLUMN_LEVELS = 64
"""Levels of a station's column. The first is 5 m down, and each step is 16% longer."""

GRID = "grid.npy"
"""File of the grid's slowness, density and Qs, (property, easting, northing, depth)."""
COLUMNS = "columns.npy"
"""File of the columns' slowness and density, (property, station, depth). In double
precision, because a `Column` in single precision would copy its values to double."""
LAYOUT = "layout.npz"
"""File of where the grid and the columns are."""


def _create(path: Path, dtype: type[np.floating], shape: tuple[int, ...]) -> np.ndarray:
    """Make an array in a new file, with all of its space reserved.

    Without that, a full disk would kill the process at some later write to the array.
    """
    array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    with path.open("r+b") as file:
        os.posix_fallocate(file.fileno(), 0, path.stat().st_size)
    return np.asarray(array)


def open_medium(directory: Path) -> hf_simulation.GridMedium:
    """Open a medium that :func:`sample_medium` wrote.

    The values are mapped and not read, so every process that opens them shares one copy.

    Parameters
    ----------
    directory : Path
        Where the medium is.

    Returns
    -------
    hf_simulation.GridMedium
        The medium. Its arrays are read-only.
    """
    slowness, density, qs = np.asarray(np.load(directory / GRID, mmap_mode="r"))
    columns = np.asarray(np.load(directory / COLUMNS, mmap_mode="r"))
    with np.load(directory / LAYOUT) as layout:
        east, north = layout["corner_km"].tolist()
        column_depth = layout["column_depth_km"]
        return hf_simulation.GridMedium(
            crs=pyproj.CRS(layout["crs"].item()),
            corner_km=(east, north),
            step_km=layout["step_km"].item(),
            depth_km=layout["depth_km"],
            slowness_s_km=slowness,
            density_g_cm3=density,
            qs=qs,
            columns={
                (longitude, latitude): hf_simulation.Column(column_depth, *column)
                for (longitude, latitude), column in zip(
                    layout["places"].tolist(), columns.swapaxes(0, 1), strict=True
                )
            },
        )


def sample_medium(
    directory: Path,
    settings: NZCVMSettings,
    crs: pyproj.CRS,
    sources: hf_simulation.Sources,
    longitude_deg: np.ndarray,
    latitude_deg: np.ndarray,
    step_km: float = STEP_KM,
    num_threads: int = 1,
) -> hf_simulation.GridMedium:
    """Sample a realisation's NZCVM around a rupture and its stations.

    NZCVM is averaged onto the levels of the grid, so that the vertical travel time and t*
    stay the same. NZCVM's own Backus averaging is left out, because it needs even levels.

    Parameters
    ----------
    directory : Path
        An existing directory to write the medium to, for :func:`open_medium`. It must stay
        for as long as the medium is used.
    settings : NZCVMSettings
        The realisation's NZCVM settings.
    crs : pyproj.CRS
        The realisation's CRS, which the grid is in.
    sources : hf_simulation.Sources
        The rupture.
    longitude_deg : np.ndarray
        WGS84 longitude of each station.
    latitude_deg : np.ndarray
        WGS84 latitude of each station.
    step_km : float
        Distance between the grid's columns. The space it takes goes as one over its
        square.
    num_threads : int
        How many threads query NZCVM.

    Returns
    -------
    hf_simulation.GridMedium
        The model, as :func:`open_medium` gives it.

    Raises
    ------
    OSError
        If the directory has too little space.
    """
    # Stations at the same place share a column.
    places = list(
        dict.fromkeys(zip(longitude_deg.tolist(), latitude_deg.tolist(), strict=True))
    )
    station_m = wgs_depth_to_projected(np.array(places)[:, ::-1], crs).T
    source_m = wgs_depth_to_projected(
        np.stack([sources.latitude_deg, sources.longitude_deg], axis=1), crs
    ).T
    outline = np.concatenate([station_m, source_m], axis=1) / 1000.0
    # Columns at whole steps, so that a station's rays depend on the others only by round-off.
    first = np.floor((outline.min(axis=1) - MARGIN_KM) / step_km)
    last = np.ceil((outline.max(axis=1) + MARGIN_KM) / step_km)
    east, north = (step_km * np.arange(low, high + 1) for low, high in zip(first, last))
    deepest = sources.depth_km.max()
    depth = LEVELS_KM[: np.searchsorted(LEVELS_KM, deepest) + 2]
    samples = SAMPLES_KM[SAMPLES_KM <= depth[-1]]
    column_bottom = max(COLUMN_BOTTOM_KM, deepest + MARGIN_KM)
    column_depth = np.append(0.0, np.geomspace(0.005, column_bottom, COLUMN_LEVELS - 1))
    query = velocity_model.column_query(
        settings,
        crs,
        shapely.box(*(1000.0 * np.array([east[0], north[0], east[-1], north[-1]]))),
        exclude=(BackusAveragedLayerConfig,),
    )

    grid = _create(directory / GRID, np.float32, (3, len(east), len(north), len(depth)))
    columns = _create(directory / COLUMNS, np.float64, (2, len(places), COLUMN_LEVELS))

    def fill(
        out: np.ndarray,
        east_m: np.ndarray,
        north_m: np.ndarray,
        samples_km: np.ndarray,
        weights: np.ndarray,
    ) -> None:
        found = query(east_m, north_m, 1000.0 * samples_km)
        # NZCVM's m/s and kg/m^3 are a thousand km/s and g/cm^3.
        slowness = 1000.0 / found["vs"]
        out[0] = level_slowness = slowness @ weights
        out[1] = (found["rho"] / 1000.0) @ weights
        if len(out) > 2:
            out[2] = level_slowness / ((slowness / found["qs"]) @ weights)

    grid_m = 1000.0 * np.stack(np.meshgrid(east, north, indexing="ij")).reshape(2, -1)
    # Straight into the files, a few columns at a time: all of them at once would
    # take many times as much.
    blocks = []
    for out, place_m, sample_km, level_km in (
        (grid.reshape(3, -1, len(depth)), grid_m, samples, depth),
        # A station's column has levels enough to be read at the levels alone.
        (columns, station_m, column_depth, column_depth),
    ):
        weights = hf_simulation.level_weights(sample_km, level_km).T
        count = max(1, POINTS_PER_QUERY // len(sample_km))
        for i in range(0, place_m.shape[1], count):
            block = slice(i, i + count)
            blocks.append((out[:, block], *place_m[:, block], sample_km, weights))
    with (
        # Or each thread would start its own BLAS threads.
        threadpoolctl.threadpool_limits(limits=1, user_api="blas"),
        ThreadPoolExecutor(num_threads) as pool,
    ):
        for _ in pool.map(fill, *zip(*blocks)):
            pass  # Raises what the thread did.
    np.savez(
        directory / LAYOUT,
        crs=crs.srs,
        corner_km=[east[0], north[0]],
        step_km=step_km,
        depth_km=depth,
        places=places,
        column_depth_km=column_depth,
    )
    return open_medium(directory)
