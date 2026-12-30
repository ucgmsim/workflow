"""NZCVM as the medium of the high-frequency simulation.

`hf_simulation.GridMedium` traces rays through a grid. :func:`sample_medium` fills one from
the realisation's NZCVM, in memory that the simulation's worker processes share: the grid
takes gigabytes, so there is one copy for all of them. NZCVM itself takes gigabytes too, and
only the process that samples it loads it.

The ground just under a station matters more than the rest and changes faster, so each
station also has a column of its own.

Depths are below the ground, as they are in the 1-D model, so the ground is flat here.
"""

import ctypes
import dataclasses
import math
import multiprocessing
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Self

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


@dataclasses.dataclass(frozen=True)
class SharedGridMedium(hf_simulation.GridMedium):
    """A `GridMedium` whose values are in memory that processes share.

    Give it to a worker process as the process starts, such as in the `initargs` of a
    `ProcessPoolExecutor`. The worker then reads the same memory. Pickling it at any other
    time is an error, so it is never copied by accident.

    The memory has no name in the filesystem, so nothing has to delete it: it goes when the
    last process that uses it ends, however it ends.

    Parameters
    ----------
    memory : ctypes.Array
        The slowness and density of the columns, in double precision, then the slowness,
        density and Qs of the grid, in single precision.
    """

    memory: ctypes.Array[ctypes.c_byte]

    @classmethod
    def from_memory(
        cls,
        memory: ctypes.Array[ctypes.c_byte],
        crs: pyproj.CRS,
        corner_km: tuple[float, float],
        step_km: float,
        depth_km: np.ndarray,
        shape: tuple[int, int, int],
        stations: Sequence[tuple[float, float]],
        column_depth_km: np.ndarray,
    ) -> Self:
        """Read the medium in some memory, without a copy.

        Parameters
        ----------
        memory : ctypes.Array
            The values.
        crs : pyproj.CRS
            The projected CRS of the grid, in metres.
        corner_km : tuple of float
            Easting and northing of the first column of the grid.
        step_km : float
            Distance between columns.
        depth_km : np.ndarray
            Depth of each level of the grid.
        shape : tuple of int
            Shape of the grid, (easting, northing, depth).
        stations : sequence of tuple
            Longitude and latitude of each column, all different.
        column_depth_km : np.ndarray
            Depth of each level of the stations' columns.

        Returns
        -------
        SharedGridMedium
            The medium. Its arrays are read-only.
        """
        grid, columns = _views(memory, shape, (len(stations), len(column_depth_km)))
        grid.flags.writeable = columns.flags.writeable = False
        slowness, density, qs = grid
        return cls(
            crs=crs,
            corner_km=corner_km,
            step_km=step_km,
            depth_km=depth_km,
            slowness_s_km=slowness,
            density_g_cm3=density,
            qs=qs,
            columns={
                station: hf_simulation.Column(column_depth_km, *column)
                for station, column in zip(
                    stations, columns.swapaxes(0, 1), strict=True
                )
            },
            memory=memory,
        )

    def __reduce__(self) -> tuple[Callable[..., Self], tuple[object, ...]]:
        """Pickle a handle on the memory, and not the values.

        Returns
        -------
        rebuild : callable
            :meth:`from_memory`.
        arguments : tuple
            Its arguments.
        """
        column = next(iter(self.columns.values()))
        return type(self).from_memory, (
            self.memory,
            self.crs,
            self.corner_km,
            self.step_km,
            self.depth_km,
            self.slowness_s_km.shape,
            list(self.columns),
            column.depth_km,
        )


def _views(
    memory: ctypes.Array[ctypes.c_byte],
    shape: tuple[int, int, int],
    columns: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Read the memory as (property, easting, northing, depth) of the grid, and
    (property, station, depth) of the columns.

    A `Column` in single precision would copy its values to double.
    """
    column = np.frombuffer(memory, np.float64, 2 * math.prod(columns))
    grid = np.frombuffer(memory, np.float32, offset=column.nbytes)
    return grid.reshape(3, *shape), column.reshape(2, *columns)


def sample_medium(
    settings: NZCVMSettings,
    crs: pyproj.CRS,
    sources: hf_simulation.Sources,
    longitude_deg: np.ndarray,
    latitude_deg: np.ndarray,
    step_km: float = STEP_KM,
    num_threads: int = 1,
) -> SharedGridMedium:
    """Sample a realisation's NZCVM around a rupture and its stations.

    NZCVM is averaged onto the levels of the grid, so that the vertical travel time and t*
    stay the same. NZCVM's own Backus averaging is left out, because it needs even levels.

    Parameters
    ----------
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
        Distance between the grid's columns. The memory it takes goes as one over its
        square.
    num_threads : int
        How many threads query NZCVM.

    Returns
    -------
    SharedGridMedium
        The model.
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

    shape = len(east), len(north), len(depth)
    columns_shape = len(places), COLUMN_LEVELS
    memory = multiprocessing.RawArray(
        ctypes.c_byte,
        2 * math.prod(columns_shape) * ctypes.sizeof(ctypes.c_double)
        + 3 * math.prod(shape) * ctypes.sizeof(ctypes.c_float),
    )
    grid, columns = _views(memory, shape, columns_shape)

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
    # Straight into the shared memory, a few columns at a time: all of them at once would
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
    return SharedGridMedium.from_memory(
        memory,
        crs,
        (float(east[0]), float(north[0])),
        step_km,
        depth,
        shape,
        places,
        column_depth,
    )
