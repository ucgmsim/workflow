import hashlib
import os
from unittest.mock import Mock, patch

import geopandas as gpd
import numpy as np
import pytest
import shapely
from hypothesis import assume, given
from hypothesis import strategies as st

from qcore import coordinates
from workflow import utils


def test_get_available_cores_slurm_cpus_on_node() -> None:
    with patch.dict(os.environ, {"SLURM_CPUS_ON_NODE": "4"}):
        assert utils.get_available_cores() == 4


def test_get_available_cores_slurm_nprocs() -> None:
    with patch.dict(os.environ, {"SLURM_NPROCS": "8"}):
        assert utils.get_available_cores() == 8


def test_uses_cpu_affinity() -> None:
    with patch("psutil.Process.cpu_affinity", return_value=[1, 2]):
        assert utils.get_available_cores() == 2


def test_uses_cpu_count() -> None:
    mock_process = Mock()
    del mock_process.cpu_affinity
    with (
        patch("psutil.Process", return_value=mock_process),
        patch("psutil.cpu_count", return_value=12),
    ):
        result = utils.get_available_cores()
    assert result == 12


def test_raises_when_no_cpu_info() -> None:
    mock_process = Mock()
    del mock_process.cpu_affinity
    with (
        patch("psutil.Process", return_value=mock_process),
        patch("psutil.cpu_count", return_value=None),
        pytest.raises(RuntimeError, match="Cannot determine CPU count"),
    ):
        utils.get_available_cores()


@pytest.mark.parametrize(
    ("lat", "lon", "on_land"),
    [
        (-43.53, 172.63, True),  # Christchurch
        (-41.29, 174.78, True),  # Wellington
        (-46.90, 168.13, True),  # Oban, Stewart Island
        (-42.00, 168.00, False),  # Tasman Sea
        (-50.70, 166.10, False),  # Auckland Islands (subantarctic, clipped out)
    ],
)
def test_get_nz_outline_polygon_real_coastline(
    lat: float, lon: float, on_land: bool
) -> None:
    """The outline is in qcore's NZTM (northing, easting) frame and covers NZ."""
    point = shapely.Point(coordinates.wgs_depth_to_nztm(np.array([lat, lon])))
    assert shapely.contains(utils.get_nz_outline_polygon(), point) == on_land


def make_square(x: float, y: float, size: float) -> shapely.Polygon:
    """Helper to create a square polygon with bottom-left corner at (x,y)."""
    return shapely.Polygon(
        [(x, y), (x + size, y), (x + size, y + size), (x, y + size), (x, y)]
    )


def test_get_nz_outline_polygon_swaps_to_northing_easting() -> None:
    """region_geo returns (easting, northing); the outline is (northing, easting)."""
    easting, northing = 1567688, 5180826
    island = make_square(easting, northing, 1000)
    other = make_square(easting + 5000, northing, 2000)
    coast = gpd.GeoDataFrame(geometry=[island, other], crs="EPSG:2193")
    with patch("region_geo.get_coastline", return_value=coast) as get_coastline:
        result = utils.get_nz_outline_polygon()
    get_coastline.assert_called_once_with(bbox=utils.NZ_MAINLAND_BBOX, crs="EPSG:2193")
    expected = shapely.transform(shapely.union(island, other), lambda c: c[:, ::-1])
    assert shapely.area(shapely.symmetric_difference(result, expected)) < 1e-6


def test_dict_zip_basic_two_dicts() -> None:
    """Test standard zipping of two dictionaries with matching keys."""
    d1 = {"a": 1, "b": 2}
    d2 = {"a": "apple", "b": "banana"}

    expected = {"a": (1, "apple"), "b": (2, "banana")}
    assert utils.dict_zip(d1, d2) == expected


def test_dict_zip_three_dicts() -> None:
    """Test standard zipping of three dictionaries."""
    d1 = {"a": 1}
    d2 = {"a": 2}
    d3 = {"a": 3}

    assert utils.dict_zip(d1, d2, d3) == {"a": (1, 2, 3)}


def test_dict_zip_strict_mismatch_raises_error() -> None:
    """Test that strict=True raises ValueError when keys don't match exactly."""
    d1 = {"a": 1, "b": 2}
    d2 = {"a": 1}  # Missing 'b'

    with pytest.raises(ValueError, match="Keys in dictionaries are not all the same"):
        utils.dict_zip(d1, d2, strict=True)


def test_dict_zip_non_strict_intersection() -> None:
    """Test that strict=False returns the intersection of keys."""
    d1 = {"a": 1, "b": 2, "c": 3}
    d2 = {"a": 10, "b": 20, "d": 40}

    # Only 'a' and 'b' are in both
    result = utils.dict_zip(d1, d2, strict=False)
    assert set(result.keys()) == {"a", "b"}
    assert result["a"] == (1, 10)
    assert result["b"] == (2, 20)


def test_dict_zip_empty_input() -> None:
    """Test behaviour with no dictionaries provided."""
    assert utils.dict_zip() == {}


def test_dict_zip_single_dict() -> None:
    """Test behaviour with a single dictionary."""
    d1 = {"a": 1, "b": 2}
    assert utils.dict_zip(d1) == {"a": (1,), "b": (2,)}


def test_dict_zip_identical_keys_different_order() -> None:
    """Test that key order in input doesn't cause strict mode to fail."""
    d1 = {"a": 1, "b": 2}
    d2 = {"b": 20, "a": 10}

    # Should not raise ValueError even though insertion order differs
    result = utils.dict_zip(d1, d2, strict=True)
    assert result["a"] == (1, 10)
    assert result["b"] == (2, 20)


@given(
    value=st.text(min_size=0, max_size=64, alphabet=st.characters(codec="ascii")),
    size=st.sampled_from([16, 32, 64]),
)
def test_stable_hash_bounds(value: str, size: int) -> None:
    """Check that stable_hash output is always a valid ``size``-byte integer"""
    assert (
        -(1 << (size - 1))
        <= utils.stable_hash(value, size=size // 8)
        <= (1 << (size - 1)) - 1
    )


@given(
    value=st.text(min_size=0, max_size=64, alphabet=st.characters(codec="ascii")),
    size=st.sampled_from([16, 32, 64]),
)
def test_stable_hash_determinism(value: str, size: int) -> None:
    """Check that stable_hash output is deterministic"""
    hash_a = utils.stable_hash(value, size=size // 8)
    hash_b = utils.stable_hash(value, size=size // 8)
    assert hash_a == hash_b


@given(
    value_a=st.text(min_size=0, max_size=64, alphabet=st.characters(codec="ascii")),
    value_b=st.text(min_size=1, max_size=64, alphabet=st.characters(codec="ascii")),
    size=st.sampled_from([16, 32, 64]),
)
def test_stable_hash_collision(value_a: str, value_b: str, size: int) -> None:
    """Check that stable_hash output lacks collision"""
    # Combine value with
    assume(value_a != value_b)
    hash_a = utils.stable_hash(value_a, size=size // 8)
    hash_b = utils.stable_hash(value_b, size=size // 8)
    assert hash_a != hash_b


def _bumped_rectangle(
    x: float, y: float, width: float, height: float, bump: float
) -> shapely.LinearRing:
    """A rectangle whose top edge has a vertex pushed out by ``bump`` metres."""
    return shapely.LinearRing(
        [
            (x, y),
            (x + width, y),
            (x + width, y + height),
            (x + width / 2, y + height + bump),
            (x, y + height),
        ]
    )


@pytest.mark.parametrize("bumped_island", ["south", "north"])
def test_get_nz_outline_polygon_simplify_tolerance_is_100m(bumped_island: str) -> None:
    """Each island is simplified with a 100 m tolerance: a 100.5 m feature survives.

    A tolerance of even 101 m would remove the bump and shrink the outline by
    at least half a square kilometre.
    """
    x = 1567688
    y = 5180826
    south = _bumped_rectangle(
        x, y, 20000, 10000, 100.5 if bumped_island == "south" else 0
    )
    north = _bumped_rectangle(
        x + 50000, y, 10000, 10000, 100.5 if bumped_island == "north" else 0
    )
    coast = gpd.GeoDataFrame(
        geometry=[shapely.Polygon(south), shapely.Polygon(north)], crs="EPSG:2193"
    )
    with patch("region_geo.get_coastline", return_value=coast):
        result = utils.get_nz_outline_polygon()

    expected = shapely.union(
        shapely.Polygon(south.coords).simplify(100),
        shapely.Polygon(north.coords).simplify(100),
    )
    expected = shapely.transform(expected, lambda c: c[:, ::-1])
    # The bump alone covers 0.5 * width * 100.5 m^2 (>= 500,000 m^2).
    assert shapely.area(shapely.symmetric_difference(result, expected)) < 10
    assert shapely.area(result) == pytest.approx(shapely.area(expected), abs=10)


def test_get_available_cores_slurm_cpus_on_node_takes_priority() -> None:
    """SLURM_CPUS_ON_NODE wins over SLURM_NPROCS and the CPU affinity."""
    with (
        patch.dict(os.environ, {"SLURM_CPUS_ON_NODE": "3", "SLURM_NPROCS": "17"}),
        patch("psutil.Process.cpu_affinity", return_value=list(range(5))),
    ):
        assert utils.get_available_cores() == 3


def test_get_available_cores_slurm_nprocs_over_affinity() -> None:
    """SLURM_NPROCS is used ahead of the CPU affinity when present alone."""
    env = {k: v for k, v in os.environ.items() if k != "SLURM_CPUS_ON_NODE"}
    env["SLURM_NPROCS"] = "17"
    with (
        patch.dict(os.environ, env, clear=True),
        patch("psutil.Process.cpu_affinity", return_value=list(range(5))),
    ):
        assert utils.get_available_cores() == 17


def test_raises_exact_message_when_no_cpu_info() -> None:
    mock_process = Mock()
    del mock_process.cpu_affinity
    slurm_vars = ("SLURM_CPUS_ON_NODE", "SLURM_NPROCS")
    env = {k: v for k, v in os.environ.items() if k not in slurm_vars}
    with (
        patch.dict(os.environ, env, clear=True),
        patch("psutil.Process", return_value=mock_process),
        patch("psutil.cpu_count", return_value=None),
        pytest.raises(RuntimeError, match=r"^Cannot determine CPU count\.$"),
    ):
        utils.get_available_cores()


def test_dict_zip_is_strict_by_default() -> None:
    """Without an explicit ``strict`` argument mismatched keys are an error."""
    with pytest.raises(
        ValueError, match=r"^Keys in dictionaries are not all the same\.$"
    ):
        utils.dict_zip({"a": 1, "b": 2}, {"a": 3})


def test_dict_zip_non_strict_disjoint_keys_is_empty() -> None:
    assert utils.dict_zip({"a": 1}, {"b": 2}, {"a": 3}, strict=False) == {}


def test_merge_dictionaries_deep_merges_in_place() -> None:
    dict_a = {"x": 1, "nested": {"keep": 1, "override": 2}, "replaced": {"a": 1}}
    dict_b = {"nested": {"override": 20, "new": 30}, "replaced": 5, "y": 2}
    original_b = {"nested": {"override": 20, "new": 30}, "replaced": 5, "y": 2}

    assert utils.merge_dictionaries(dict_a, dict_b) is None
    assert dict_a == {
        "x": 1,
        "nested": {"keep": 1, "override": 20, "new": 30},
        "replaced": 5,
        "y": 2,
    }
    assert dict_b == original_b


@given(value=st.text(max_size=64))
def test_stable_hash_default_size_is_four_bytes(value: str) -> None:
    """The default digest size is 4 bytes (a signed 32-bit integer)."""
    result = utils.stable_hash(value)
    assert result == utils.stable_hash(value, size=4)
    assert -(1 << 31) <= result < (1 << 31)


@pytest.mark.parametrize("value", ["", "realisation", "Ōtautahi"])
@pytest.mark.parametrize("size", [1, 4, 8])
def test_stable_hash_matches_signed_blake2b_of_utf8(value: str, size: int) -> None:
    """The hash is the signed big-endian integer of the UTF-8 BLAKE2b digest."""
    expected = int.from_bytes(
        hashlib.blake2b(value.encode("utf-8"), digest_size=size).digest(),
        byteorder="big",
        signed=True,
    )
    assert utils.stable_hash(value, size=size) == expected


def test_stable_hash_known_values() -> None:
    """Pin exact outputs so hashes stay stable across releases."""
    assert utils.stable_hash("") == 309448485
    assert utils.stable_hash("realisation") == 1579675602
