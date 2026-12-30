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
import multiprocessing
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Self

import numpy as np
import pyproj
import shapely
from nzcvm.config.layers.backus import BackusAveragedLayerConfig

import hf_simulation
from workflow import velocity_model
from workflow.crs import transformers
from workflow.realisations import NZCVMSettings

STEP_KM = 0.2
"""Default distance between the grid's columns."""
MARGIN_KM = 10.0
"""How far the grid reaches past the sources and stations, for rays that swing out."""
LEVELS_KM = np.concatenate(
    [
        np.arange(0.0, 0.5, 0.05),
        np.arange(0.5, 1.0, 0.1),
        np.arange(1.0, 10.0, 0.2),
        np.arange(10.0, 40.0, 1.0),
        np.arange(40.0, 60.0, 5.0),
        np.arange(60.0, 301.0, 10.0),
    ]
)
"""Depths of the grid's levels. A grid stops at the first level that is deep enough."""
BOTTOM_KM = 60.0
"""The least depth of the grid: below the crust, so that rays can dive."""

COLUMNS_PER_QUERY = 5000
"""Columns read from NZCVM at once. A quarter as many take 1.4 times as long with one
thread and 2.6 times with four. Four times as many save under a fifth of the time."""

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
        The values: slowness, density and Qs of the grid, then slowness and density of
        the columns.
    """

    memory: ctypes.Array[ctypes.c_float]

    @classmethod
    def from_memory(
        cls,
        memory: ctypes.Array[ctypes.c_float],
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
            Longitude and latitude of each station with a column.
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
    memory: ctypes.Array[ctypes.c_float],
    shape: tuple[int, int, int],
    columns: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Split the memory into (property, easting, northing, depth) of the grid, and
    (property, station, depth) of the columns."""
    values = np.frombuffer(memory, np.float32)
    grid, column = np.split(values, [3 * np.prod(shape)])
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

    Backus averaging is left out, because it has no meaning at a point.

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
    to_grid, _ = transformers(crs)
    station_m = np.stack(to_grid.transform(longitude_deg, latitude_deg))
    source_m = to_grid.transform(sources.longitude_deg, sources.latitude_deg)
    outline = np.concatenate([station_m, source_m], axis=1) / 1000.0
    # Columns at whole steps, so that a station's rays do not depend on the others.
    first = np.floor((outline.min(axis=1) - MARGIN_KM) / step_km)
    last = np.ceil((outline.max(axis=1) + MARGIN_KM) / step_km)
    east, north = (step_km * np.arange(low, high + 1) for low, high in zip(first, last))
    bottom = max(BOTTOM_KM, sources.depth_km.max() + MARGIN_KM)
    depth = LEVELS_KM[: np.searchsorted(LEVELS_KM, bottom) + 1]
    column_depth = np.append(0.0, np.geomspace(0.005, bottom, COLUMN_LEVELS - 1))
    query = velocity_model.column_query(
        settings,
        crs,
        shapely.box(*(1000.0 * np.array([east[0], north[0], east[-1], north[-1]]))),
        exclude=(BackusAveragedLayerConfig,),
    )

    shape = len(east), len(north), len(depth)
    columns_shape = len(longitude_deg), COLUMN_LEVELS
    memory = multiprocessing.RawArray(
        ctypes.c_float, 3 * int(np.prod(shape)) + 2 * int(np.prod(columns_shape))
    )
    grid, columns = _views(memory, shape, columns_shape)

    def fill(
        out: np.ndarray, east_m: np.ndarray, north_m: np.ndarray, depth_km: np.ndarray
    ) -> None:
        # As many of slowness, density and Qs as `out` has room for.
        found = query(east_m, north_m, 1000.0 * depth_km)
        # NZCVM's m/s and kg/m^3 are a thousand km/s and g/cm^3.
        values = 1000.0 / found["vs"], found["rho"] / 1000.0, found["qs"]
        for row, value in zip(out, values):
            row[:] = value

    grid_m = 1000.0 * np.stack(np.meshgrid(east, north, indexing="ij")).reshape(2, -1)
    # Straight into the shared memory, a few columns at a time: all of them at once would
    # take several times as much.
    blocks = [
        (
            out[:, i : i + COLUMNS_PER_QUERY],
            *place[:, i : i + COLUMNS_PER_QUERY],
            levels,
        )
        for out, place, levels in (
            (grid.reshape(3, -1, len(depth)), grid_m, depth),
            (columns, station_m, column_depth),
        )
        for i in range(0, place.shape[1], COLUMNS_PER_QUERY)
    ]
    with ThreadPoolExecutor(num_threads) as pool:
        for _ in pool.map(fill, *zip(*blocks)):
            pass  # Raises what the thread did.
    return SharedGridMedium.from_memory(
        memory,
        crs,
        (float(east[0]), float(north[0])),
        step_km,
        depth,
        shape,
        list(zip(longitude_deg.tolist(), latitude_deg.tolist(), strict=True)),
        column_depth,
    )
