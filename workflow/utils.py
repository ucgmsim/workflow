"""Miscellaneous workflow utilities that couldn't go anywhere else."""

import hashlib
import os
from collections.abc import Mapping
from typing import Any, overload

import psutil
import pyproj
import shapely
from shapely import Geometry

import region_geo

# (min lon, min lat, max lon, max lat) around the North, South and Stewart
# Islands and their nearshore islands. Excludes the subantarctic islands
# (Snares, Auckland, Campbell, Antipodes, Bounty), which region_geo does not
# treat as outlying.
NZ_MAINLAND_BBOX = (166.0, -47.5, 179.0, -34.0)

NZ_OUTLINE_CRS = pyproj.CRS.from_epsg(2193)
"""The CRS of `get_nz_outline_polygon`, EPSG:2193 (NZTM2000)."""


def get_nz_outline_polygon() -> Geometry:
    """Get the outline polygon of New Zealand.

    The land comes from region_geo (LINZ 1:50k coastline) clipped to
    ``NZ_MAINLAND_BBOX``, with each island simplified with a 100 m
    tolerance.

    Returns
    -------
    Geometry
        The land area of New Zealand in `NZ_OUTLINE_CRS` (EPSG:2193), with
        coordinates ordered (easting, northing), the order of
        `source_modelling.crs` and `workflow.bounding_box.BoundingBox`.
    """
    islands = region_geo.get_coastline(
        bbox=NZ_MAINLAND_BBOX, crs=NZ_OUTLINE_CRS.to_string()
    ).geometry.to_numpy()
    # Simplifying before the union is several times faster than after it.
    return shapely.union_all(shapely.simplify(islands, 100))


def get_available_cores() -> int:
    """Get the available number of cores for a job.

    Returns
    -------
    int
        Either the reported number of cores from the multiprocessing
        module, or the number of allocated cores if running in a slurm
        environment.

    Raises
    ------
    RuntimeError
        If the number of CPUs cannot be determined on the system.
    """
    if "SLURM_CPUS_ON_NODE" in os.environ:
        return int(os.environ["SLURM_CPUS_ON_NODE"])

    if "SLURM_NPROCS" in os.environ:
        return int(os.environ["SLURM_NPROCS"])

    # A process's CPU affinity is the set of CPU cores that the
    # current process is allowed to use. On a typical setup, the CPU
    # affinity contains every core on the system so that
    #
    # len(psutil.Process().cpu_affinity()) == multiprocessing.cpu_count().
    #
    # On HPC clusters, slurm and PBS set the CPU affinity to schedule
    # processes onto certain cores. This allows the scheduler to share
    # nodes between jobs. Hence
    #
    # len(psutil.Process().cpu_affinity()) == cores allocated for job on node.
    #
    # CPU affinity is a kernel-level feature, and exposed to the
    # process. This is the most reliable way to set CPU cores. It also
    # means that using `taskset(1)` on any other system will be
    # respected by workflow jobs.
    process = psutil.Process()
    if hasattr(process, "cpu_affinity"):
        return len(process.cpu_affinity())
    elif cpu_count := psutil.cpu_count():
        return cpu_count
    else:
        raise RuntimeError("Cannot determine CPU count.")


# These overloads provide better type inference in the common case
@overload
def dict_zip[K, V1](
    d1: Mapping[K, V1], /, *, strict: bool = ...
) -> dict[K, tuple[V1]]: ...


@overload
def dict_zip[K, V1, V2](
    d1: Mapping[K, V1], d2: Mapping[K, V2], /, *, strict: bool = ...
) -> dict[K, tuple[V1, V2]]: ...


@overload
def dict_zip[K, V1, V2, V3](
    d1: Mapping[K, V1],
    d2: Mapping[K, V2],
    d3: Mapping[K, V3],
    /,
    *,
    strict: bool = ...,
) -> dict[K, tuple[V1, V2, V3]]: ...


@overload
def dict_zip[K](
    *dicts: Mapping[K, Any], strict: bool = ...
) -> dict[K, tuple[Any, ...]]: ...


def dict_zip[K](
    *dicts: Mapping[K, Any], strict: bool = True
) -> dict[K, tuple[Any, ...]]:
    """
    Takes the product of one or more dictionaries.

    Parameters
    ----------
    *dicts : list of dict
        Variable number of dictionaries.
    strict : bool, default True
        If True, raise an error if the keys in `dicts` are not all the same.

    Returns
    -------
    dict
        A dictionary where each value is a tuple of the corresponding values from the input dictionaries.

    Raises
    ------
    ValueError
        If strict is True and the keys in the dictionaries are not all the same.
    """
    if not dicts:
        return {}

    keys: set[K] = set(dicts[0].keys())

    if strict and any(set(d) != keys for d in dicts[1:]):
        raise ValueError("Keys in dictionaries are not all the same.")
    elif not strict:
        for d in dicts[1:]:
            keys = keys.intersection(d.keys())

    result = {key: tuple(d[key] for d in dicts) for key in list(keys)}
    return result


def merge_dictionaries(dict_a: dict[str, Any], dict_b: dict[str, Any]) -> None:
    """Deep-merge dictionaries in place, updating the first with values from the second.

    Parameters
    ----------
    dict_a : dict[str, Any]
        Base dictionary to be updated. This dictionary is modified in place with
        merged values.
    dict_b : dict[str, Any]
        Dictionary providing overriding values. Keys in this dictionary are
        preferred when keys conflict. This dictionary is not modified.
    """

    for key, value in dict_b.items():
        if key in dict_a and isinstance(dict_a[key], dict) and isinstance(value, dict):
            merge_dictionaries(dict_a[key], value)
        else:
            dict_a[key] = value


def stable_hash(value: str, size: int = 4) -> int:
    """Compute stable hashes for strings.

    Parameters
    ----------
    value : str
        String to hash.
    size : int, optional
        Digest size in bytes. This is passed as ``digest_size`` to
        `hashlib.blake2b` and must be within the valid range for
        BLAKE2b (1 to 64 bytes).

    Returns
    -------
    int
        A hash of the value derived from a ``size``-byte BLAKE2b digest.
        The result is within the range of a signed integer representable
        with ``size`` bytes.
    """
    return int.from_bytes(
        hashlib.blake2b(value.encode("utf-8"), digest_size=size).digest(), signed=True
    )
