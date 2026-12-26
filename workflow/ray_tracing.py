"""Rays through NZCVM, for the high-frequency simulation.

:class:`GridMedium` is an `hf_simulation.Medium`, so it can take the place of the 1-D
`hf_simulation.Layers`. NZCVM takes at least 10 ms to answer a query however few its
points, and gigabytes of memory, so :func:`sample_medium` reads it once, onto a grid small
enough to send to every worker, and the rays run through that. The ground just under a
station matters more and changes faster, so each station also has a column of its own.

Depths are below the ground, as they are in the 1-D model, so the ground is flat here.
"""

import dataclasses

import numpy as np
import pyproj
import shapely
from nzcvm.config.layers.backus import BackusAveragedLayerConfig

import hf_simulation
from workflow import velocity_model
from workflow.crs import transformers
from workflow.realisations import NZCVMSettings

GEOD = pyproj.Geod(ellps="WGS84")

STEP_KM = 2.0
"""Distance between the grid's columns."""
MARGIN_KM = 10.0
"""How far the grid reaches past the sources and stations, for rays that swing out."""
SHALLOW_KM = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
"""Levels where the speed changes quickly with depth."""
DEEP_STEP_KM = 4.0
"""Distance between the levels below those."""
BOTTOM_KM = 60.0
"""The least depth of the grid: below the crust, so that rays can dive."""

COLUMN_LEVELS = 64
"""Levels of a station's column. The first is 5 m down, and each step is 16% longer."""

NODES = 40
"""Points along a ray, its ends included."""
SAMPLES = 4
"""Points at which the finished ray's travel time is summed between two nodes."""
BOW = 0.2
"""Sag of the arc that a ray starts from, over its range.

Bending finds the quickest ray near its start. From a straight line, a tenth of the rays
past 60 km stay in slow basins, and take over 60% longer than the quickest. From this arc,
99% are within about 1% of the best of five starts (Canterbury, NZCVM 2026.12.6)."""
MAX_ITERATIONS = 30
BLOCK = 200
"""Rays bent at once. More do not fit in a core's cache, and then the workers wait for
memory: 1,500 at once take half as long again with six workers, but no longer with one."""
TOLERANCE_S = 0.005
"""A ray has settled when a step shortens its travel time by less than this."""


@dataclasses.dataclass(frozen=True)
class Column:
    """The ground under a station.

    Parameters
    ----------
    depth_km : np.ndarray
        Depth of each level, from zero down.
    slowness_s_km : np.ndarray
        One over the shear-wave speed at each level.
    density_g_cm3 : np.ndarray
        Density at each level.
    """

    depth_km: np.ndarray
    slowness_s_km: np.ndarray
    density_g_cm3: np.ndarray

    def sums(self) -> tuple[np.ndarray, np.ndarray]:
        """Sum time, and density over time, from the surface to each level.

        Returns
        -------
        time_s : np.ndarray
            Shear-wave travel time to each level.
        mass : np.ndarray
            Integral of density over that time.
        """
        time = np.diff(self.depth_km) * _middles(self.slowness_s_km)
        mass = time * _middles(self.density_g_cm3)
        return np.append(0.0, np.cumsum(time)), np.append(0.0, np.cumsum(mass))

    @property
    def vs30(self) -> float:
        """float: Time-averaged shear-wave speed of the top 30 m, in m/s."""
        time, _ = self.sums()
        return float(30.0 / np.interp(0.03, self.depth_km, time))


@dataclasses.dataclass(frozen=True)
class GridMedium:
    """A 3-D model of the ground, linear between the points of a grid.

    Beyond its edges, the model continues with the values at the edge.

    Parameters
    ----------
    crs : pyproj.CRS
        The projected CRS of the grid, in metres.
    corner_km : tuple of float
        Easting and northing of the first column.
    step_km : float
        Distance between columns, the same both ways.
    depth_km : np.ndarray
        Depth of each level below the ground, from zero down.
    slowness_s_km : np.ndarray
        One over the shear-wave speed, (easting, northing, depth).
    density_g_cm3 : np.ndarray
        Density, shaped like the slowness.
    qs : np.ndarray
        Shear-wave quality factor, shaped like the slowness. As in the 1-D model, it is
        Q0 in Q(f) = Q0 f^x.
    columns : dict
        The `Column` under each station, by its longitude and latitude.
    """

    crs: pyproj.CRS
    corner_km: tuple[float, float]
    step_km: float
    depth_km: np.ndarray
    slowness_s_km: np.ndarray
    density_g_cm3: np.ndarray
    qs: np.ndarray
    columns: dict[tuple[float, float], Column]

    def properties_at(
        self, sources: hf_simulation.Sources
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find the shear-wave speed and density at each source.

        Parameters
        ----------
        sources : hf_simulation.Sources
            The rupture.

        Returns
        -------
        vs_km_s : np.ndarray
            Shear-wave speed at each source.
        density_g_cm3 : np.ndarray
            Density at each source.
        """
        points = self._points(
            sources.longitude_deg, sources.latitude_deg, sources.depth_km
        )
        slowness, density = self._read(points, self.slowness_s_km, self.density_g_cm3)
        return 1.0 / slowness, density

    def trace(
        self, sources: hf_simulation.Sources, station: hf_simulation.Station
    ) -> hf_simulation.Rays:
        """Find a ray of least travel time from each source to the station.

        Parameters
        ----------
        sources : hf_simulation.Sources
            The rupture.
        station : hf_simulation.Station
            The station.

        Returns
        -------
        hf_simulation.Rays
            One ray for each source.
        """
        starts = self._points(
            sources.longitude_deg, sources.latitude_deg, sources.depth_km
        )
        end = self._points(station.longitude_deg, station.latitude_deg, 0.0)
        blocks = range(0, starts.shape[1], BLOCK)
        length, time, t_star, *leaving = np.concatenate(
            [self._follow(starts[:, i : i + BLOCK], end) for i in blocks], axis=1
        )
        east, north, down = leaving
        # Grid north is not true north, so turn the geodesic by how far the ray leaves
        # the straight line, which is the same angle in both.
        chord = end[:, None] - starts
        geodesic, _, _ = GEOD.inv(
            sources.longitude_deg,
            sources.latitude_deg,
            np.full_like(sources.longitude_deg, station.longitude_deg),
            np.full_like(sources.latitude_deg, station.latitude_deg),
        )
        swing = np.arctan2(east, north) - np.arctan2(chord[0], chord[1])
        return hf_simulation.Rays(
            length_km=length,
            time_s=time,
            t_star_s=t_star,
            azimuth_rad=np.radians(geodesic) + swing,
            takeoff_rad=np.arctan2(np.hypot(east, north), down),
        )

    def site_gain(
        self,
        sources: hf_simulation.Sources,
        station: hf_simulation.Station,
        frequency_hz: np.ndarray,
    ) -> np.ndarray:
        """Calculate the quarter-wavelength gain of the ground beneath the station.

        As in `hf_simulation.Layers`, the material at the source has no lower limit.

        Parameters
        ----------
        sources : hf_simulation.Sources
            The rupture.
        station : hf_simulation.Station
            The station, one of those with a column.
        frequency_hz : np.ndarray
            Frequencies, more than zero.

        Returns
        -------
        np.ndarray
            Gain in amplitude, (source, frequency).
        """
        speed, density = (value[:, None] for value in self.properties_at(sources))
        column = self.columns[station.longitude_deg, station.latitude_deg]
        time, mass = column.sums()
        quarter = 0.25 / frequency_hz
        # The depth reached in a quarter period, and the integral of density over time,
        # down the column to the source's depth and then on at the source's values.
        bottom = np.interp(sources.depth_km, column.depth_km, time)[:, None]
        beyond = np.maximum(quarter - bottom, 0.0)
        inside = beyond == 0.0
        depth = np.where(
            inside,
            np.interp(quarter, time, column.depth_km),
            sources.depth_km[:, None] + speed * beyond,
        )
        weight = np.where(
            inside,
            np.interp(quarter, time, mass),
            np.interp(bottom, time, mass) + density * beyond,
        )
        return quarter * np.sqrt(speed * density / (depth * weight))

    def _points(
        self,
        longitude_deg: np.ndarray | float,
        latitude_deg: np.ndarray | float,
        depth_km: np.ndarray | float,
    ) -> np.ndarray:
        """Project to (easting, northing, depth) in km, along the first axis."""
        to_grid, _ = transformers(self.crs)
        east, north = to_grid.transform(longitude_deg, latitude_deg)
        return np.stack([np.divide(east, 1000.0), np.divide(north, 1000.0), depth_km])

    def _cells(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Find each point's cell: its corners' indices, the place in it, its size.

        The place is from 0 to 1. The first axis of the points, the place and the size
        is easting, northing, depth.
        """
        nx, ny, nz = self.slowness_s_km.shape
        east, north, depth = points
        x = np.clip((east - self.corner_km[0]) / self.step_km, 0.0, nx - 1.0)
        y = np.clip((north - self.corner_km[1]) / self.step_km, 0.0, ny - 1.0)
        i = np.minimum(x.astype(np.intp), nx - 2)
        j = np.minimum(y.astype(np.intp), ny - 2)
        k = np.searchsorted(self.depth_km, depth, side="right") - 1
        k = np.clip(k, 0, nz - 2)
        height = np.diff(self.depth_km)[k]
        z = np.clip((depth - self.depth_km[k]) / height, 0.0, 1.0)
        corner = np.arange(2)
        steps = (corner[:, None, None] * ny + corner[:, None]) * nz + corner
        across = np.full(np.shape(x), self.step_km)
        return (
            np.add.outer(steps, (i * ny + j) * nz + k),
            np.stack([x - i, y - j, z]),
            np.stack([across, across, height]),
        )

    def _read(self, points: np.ndarray, *grids: np.ndarray) -> list[np.ndarray]:
        """Interpolate each grid at the points."""
        corners, place, _ = self._cells(points)
        read = []
        for grid in grids:
            values = grid.ravel().take(corners)
            for along in place:
                values = values[0] + along * (values[1] - values[0])
            read.append(values)
        return read

    def _slowness_and_gradient(
        self, points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate the slowness at the points, with its gradient there."""
        corners, (x, y, z), size = self._cells(points)
        values = self.slowness_s_km.ravel().take(corners)
        east = values[1] - values[0]
        values = values[0] + x * east
        east = east[0] + y * (east[1] - east[0])
        north = values[1] - values[0]
        values = values[0] + y * north
        down = values[1] - values[0]
        gradient = [
            east[0] + z * (east[1] - east[0]),
            north[0] + z * (north[1] - north[0]),
            down,
        ]
        return values[0] + z * down, np.stack(gradient) / size

    def _follow(self, starts: np.ndarray, end: np.ndarray) -> np.ndarray:
        """Bend rays, and sum along them.

        The rows are length, travel time, t*, and the ray's direction at the source as
        easting, northing, depth.
        """
        rays = self._bend(starts, end[:, None])
        steps = np.diff(rays)
        length = _norm(steps)
        # The nodes are too far apart to sum over, so sample evenly between them.
        within = (np.arange(SAMPLES) + 0.5) / SAMPLES
        samples = rays[..., :-1, None] + steps[..., None] * within
        slowness, qs = self._read(samples, self.slowness_s_km, self.qs)
        # A step's direction is the ray's at its middle, so continue the turn from the
        # second step to the first back to the source.
        first, second = np.moveaxis(steps[..., :2] / length[:, :2], -1, 0)
        back = length[:, 0] / (length[:, 0] + length[:, 1])
        return np.stack(
            [
                length.sum(1),
                (length * slowness.mean(-1)).sum(1),
                (length * (slowness / qs).mean(-1)).sum(1),
                *(first + back * (first - second)),
            ]
        )

    def _bend(self, starts: np.ndarray, end: np.ndarray) -> np.ndarray:
        """Bend arcs into rays, (axis, source, node), by Fermat's principle.

        The travel time of a chain of nodes acts like the energy of a stretched string,
        whose tension is the slowness. Each step goes to where the string would rest if
        the tension and the pull of the slowness gradient stayed as they are. That can
        overshoot, so a ray keeps a step only if it is quicker, and else tries half of it.
        """
        # Close together near the station, where the speed changes most.
        left = np.linspace(1.0, 0.0, NODES) ** 2
        rays = end[..., None] + (starts - end)[..., None] * left
        range_km = np.hypot(*(starts - end)[:2])
        rays[2] += BOW * range_km[:, None] * 4.0 * left * (1.0 - left)
        time, move = self._time_and_move(rays)
        share = np.ones(len(time))
        bending = np.arange(len(time))
        for _ in range(MAX_ITERATIONS):
            trial = rays[:, bending]
            trial[..., 1:-1] += share[bending, None] * move[:, bending]
            np.maximum(trial[2], 0.0, out=trial[2])
            trial_time, trial_move = self._time_and_move(trial)
            saved = time[bending] - trial_time
            quicker = saved > 0.0
            better = bending[quicker]
            rays[:, better] = trial[:, quicker]
            move[:, better] = trial_move[:, quicker]
            time[better] = trial_time[quicker]
            share[better] = np.minimum(2.0 * share[better], 1.0)
            share[bending[~quicker]] /= 2.0
            # Settled if the last step saved little, or if only tiny ones would.
            settled = np.where(quicker, saved < TOLERANCE_S, share[bending] < 0.05)
            bending = bending[~settled]
            if bending.size == 0:
                break
        return rays

    def _time_and_move(self, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Calculate each ray's travel time, and the step that should shorten it."""
        slowness, gradient = self._slowness_and_gradient(rays)
        steps = np.diff(rays)
        length = _norm(steps)
        middle = _middles(slowness)
        tension = middle / length
        force = np.diff(steps * tension)
        force -= gradient[..., 1:-1] * _middles(length)
        # Only across the ray, or the nodes would slide along it and bunch up.
        along = rays[..., 2:] - rays[..., :-2]
        along /= _norm(along)
        force -= _dot(force, along) * along
        move = _rest(tension, force)
        move -= _dot(move, along) * along
        return (length * middle).sum(-1), move


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply vectors whose components are along the first axis."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(vectors: np.ndarray) -> np.ndarray:
    """Calculate the lengths of vectors whose components are along the first axis."""
    return np.sqrt(_dot(vectors, vectors))


def _middles(values: np.ndarray) -> np.ndarray:
    """Average each pair of neighbours along the last axis."""
    return 0.5 * (values[..., 1:] + values[..., :-1])


def _rest(tension: np.ndarray, force: np.ndarray) -> np.ndarray:
    """Find where strings, held at both ends, come to rest under a force on their nodes.

    The pull in a string, tension times stretch, drops by the force at each node. That
    leaves one unknown, the pull at the start, and the stretches must sum to zero.
    """
    dropped = np.zeros((*force.shape[:-1], tension.shape[-1]))
    np.cumsum(force, axis=-1, out=dropped[..., 1:])
    slack = 1.0 / tension
    start = (dropped * slack).sum(-1) / slack.sum(-1)
    return np.cumsum((start[..., None] - dropped) * slack, axis=-1)[..., :-1]


def sample_medium(
    settings: NZCVMSettings,
    crs: pyproj.CRS,
    sources: hf_simulation.Sources,
    longitude_deg: np.ndarray,
    latitude_deg: np.ndarray,
) -> GridMedium:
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

    Returns
    -------
    GridMedium
        The model.
    """
    to_grid, _ = transformers(crs)
    station_m = np.stack(to_grid.transform(longitude_deg, latitude_deg))
    source_m = to_grid.transform(sources.longitude_deg, sources.latitude_deg)
    outline = np.concatenate([station_m, source_m], axis=1) / 1000.0
    # Columns at whole steps, so that a station's record does not depend on the others.
    first = np.floor((outline.min(axis=1) - MARGIN_KM) / STEP_KM)
    last = np.ceil((outline.max(axis=1) + MARGIN_KM) / STEP_KM)
    east, north = (STEP_KM * np.arange(low, high + 1) for low, high in zip(first, last))
    bottom = max(BOTTOM_KM, sources.depth_km.max() + MARGIN_KM)
    deep = np.arange(SHALLOW_KM[-1] + DEEP_STEP_KM, bottom + DEEP_STEP_KM, DEEP_STEP_KM)
    depth = np.concatenate([SHALLOW_KM, deep])
    query = velocity_model.point_query(
        settings,
        crs,
        shapely.box(*(1000.0 * np.array([east[0], north[0], east[-1], north[-1]]))),
        exclude=(BackusAveragedLayerConfig,),
        below_ground=True,
    )
    # NZCVM's m/s and kg/m^3 are a thousand km/s and g/cm^3.
    found = query(*(1000.0 * np.stack(np.meshgrid(east, north, depth, indexing="ij"))))
    level = np.append(0.0, np.geomspace(0.005, bottom, COLUMN_LEVELS - 1))
    under = query(*station_m[..., None], 1000.0 * level)
    return GridMedium(
        crs=crs,
        corner_km=(float(east[0]), float(north[0])),
        step_km=STEP_KM,
        depth_km=depth,
        slowness_s_km=(1000.0 / found["vs"]).astype(np.float32),
        density_g_cm3=(found["rho"] / 1000.0).astype(np.float32),
        qs=found["qs"].astype(np.float32),
        columns={
            place: Column(level, 1000.0 / vs, rho / 1000.0)
            for place, vs, rho in zip(
                zip(longitude_deg, latitude_deg), under["vs"], under["rho"]
            )
        },
    )
