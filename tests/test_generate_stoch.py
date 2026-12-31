import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import xarray as xr
from schema import SchemaError
from typer.testing import CliRunner

from source_modelling import sources, srf
from source_modelling.srf import SrfFile
from workflow import defaults, realisations
from workflow.realisations import HFVelocityModel1D
from workflow.scripts.generate_stoch import (
    _box_average_matrix,
    app,
    convert_srf_to_stoch,
    point_moments,
    stoch_resolution,
)
from workflow.scripts.hf_sim import read_stoch

# (nstk, ndip, len, wid) for each plane of the synthetic SRF. The first
# plane divides evenly into the 2km stoch grid used below (dstk = ddip =
# 0.5), the second does not (dstk = ddip = 0.3).
PLANE_SHAPES = [(13, 7, 6.5, 3.5), (9, 5, 2.7, 1.5)]

DT = 0.1

STRESS_DROP = 50.0

HF_MODEL = HFVelocityModel1D.read_from_defaults(defaults.DefaultsVersion.v26_7_1Hz)


def convert(
    srf_file: SrfFile,
    dx: float,
    dy: float,
    stress_drop_bars: float | dict = STRESS_DROP,
) -> xr.DataTree:
    """Convert an SRF whose planes share one stress parameter."""
    return convert_srf_to_stoch(
        srf_file.header,
        with_moment(srf_file),
        dx,
        dy,
        [stress_drop_bars] * len(srf_file.header),
        None,
    )


def with_moment(srf_file: SrfFile) -> pd.DataFrame:
    """The points of an SRF, with the moment `generate-stoch` gives each."""
    return srf_file.points.assign(moment=point_moments(srf_file.points, HF_MODEL))


def planes(stoch: xr.DataTree) -> list[xr.Dataset]:
    """The planes of a slip model, in SRF order."""
    return [stoch[f"plane_{i}"].to_dataset() for i in range(len(stoch.children))]


@pytest.fixture
def synthetic_srf() -> SrfFile:
    """Build a small synthetic (version 1.0) SRF with random slip."""
    seed = 1
    rng = np.random.default_rng(seed)
    header = pd.DataFrame(
        [
            {
                "elon": 172.0 + i,
                "elat": -43.5 - i,
                "nstk": nstk,
                "ndip": ndip,
                "len": length,
                "wid": width,
                "stk": 45.0 + 90 * i,
                "dip": 60.0,
                "dtop": 1.0,
                "shyp": 0.5,
                "dhyp": 1.0,
            }
            for i, (nstk, ndip, length, width) in enumerate(PLANE_SHAPES)
        ]
    )
    points_per_plane = (header["nstk"] * header["ndip"]).to_numpy()
    n_points = int(points_per_plane.sum())
    # The rise time of each point is a whole number of timesteps so that
    # the SRF round-trips through disk exactly (on reading, rise = nt * dt).
    nt = rng.integers(1, 6, n_points)
    points = pd.DataFrame(
        {
            "lon": rng.uniform(171, 173, n_points),
            "lat": rng.uniform(-44, -43, n_points),
            "dep": rng.uniform(1, 10, n_points),
            "stk": np.repeat(header["stk"].to_numpy(), points_per_plane),
            "dip": 60.0,
            "area": 1e6,
            "tinit": rng.uniform(0, 10, n_points),
            "dt": DT,
            "rake": rng.uniform(0, 360, n_points),
            "slip": rng.uniform(0, 100, n_points),
            "rise": nt * DT,
        }
    )
    # Slip velocity time series: nt samples per point, integrating to the
    # total slip of that point.
    indptr = np.concatenate([[0], np.cumsum(nt)])
    indices = np.concatenate([np.arange(n) for n in nt])
    data = np.repeat(points["slip"].to_numpy() / (nt * DT), nt)
    slipt1 = sp.csr_array(
        (data, indices, indptr), shape=(n_points, int(nt.max())), dtype=np.float32
    )
    return SrfFile("1.0", header, points, slipt1)


@pytest.fixture
def two_patch_srf(synthetic_srf: SrfFile) -> SrfFile:
    """One 1km x 0.5km plane of two patches, which fits in a single 2km cell."""
    synthetic_srf.header = synthetic_srf.header.iloc[:1].copy()
    synthetic_srf.header.loc[0, ["nstk", "ndip", "len", "wid"]] = [2, 1, 1.0, 0.5]
    synthetic_srf.points = synthetic_srf.points.iloc[:2].copy()
    return synthetic_srf


def covered_fraction(
    n_coarse: int, coarse_dx: float, extent: float, *, centred: bool
) -> np.ndarray:
    """Fraction of each coarse cell that lies over a plane of length `extent`.

    A centred coarse grid splits the overhang evenly between the first and
    last cells, otherwise it all falls in the last cell.
    """
    overhang = (n_coarse * coarse_dx - extent) / 2 if centred else 0.0
    edges = np.arange(n_coarse + 1) * coarse_dx - overhang
    return (np.minimum(edges[1:], extent) - np.maximum(edges[:-1], 0)) / coarse_dx


def fine_moment(srf_file: SrfFile, i: int) -> float:
    """Sum of slip * patch area (in km^2) for plane `i` of an SRF."""
    plane = srf_file.header.iloc[i]
    patch_area = (plane["len"] / plane["nstk"]) * (plane["wid"] / plane["ndip"])
    return float(srf_file.segments[i]["slip"].sum() * patch_area)


def assert_moment_preserved(
    srf_file: SrfFile, stoch: xr.DataTree, rel: float = 1e-5
) -> None:
    """Each stoch plane has the same moment, and slip x area, as its SRF plane."""
    cell_area = stoch.attrs["dx"] * stoch.attrs["dy"]
    moments = with_moment(srf_file)["moment"].to_numpy()
    ends = (srf_file.header["nstk"] * srf_file.header["ndip"]).cumsum()[:-1]
    assert [float(plane.moment.sum()) for plane in planes(stoch)] == pytest.approx(
        [moment.sum() for moment in np.split(moments, ends.to_numpy())], rel=rel
    )
    assert len(planes(stoch)) == len(srf_file.header)
    for i, plane in enumerate(planes(stoch)):
        coarse_moment = float(plane.slip.values.sum()) * cell_area
        assert coarse_moment == pytest.approx(fine_moment(srf_file, i), rel=rel)


# --- _box_average_matrix -----------------------------------------------------


def test_box_average_matrix_matches_docstring_example() -> None:
    """Five fine cells of width 3 pooled into three coarse cells of width 5."""
    matrix = _box_average_matrix(5, 3, 3.0, 5.0, centred=True).toarray()
    assert matrix == pytest.approx(
        np.array(
            [
                [3 / 5, 2 / 5, 0, 0, 0],
                [0, 1 / 5, 3 / 5, 1 / 5, 0],
                [0, 0, 0, 2 / 5, 3 / 5],
            ]
        )
    )


@pytest.mark.parametrize("centred", [True, False])
def test_box_average_matrix_is_identity_when_grids_agree(centred: bool) -> None:
    matrix = _box_average_matrix(7, 7, 0.5, 0.5, centred=centred).toarray()
    assert matrix == pytest.approx(np.eye(7))


# (n_fine, fine_dx, coarse_dx), covered by the smallest coarse grid that fits.
GRID_CASES = [
    (100, 0.1, 2.0),
    (13, 0.5, 2.0),
    (9, 0.3, 2.0),
    (37, 0.2, 1.7),
    (5, 3.0, 5.0),
]


def n_coarse_for(n_fine: int, fine_dx: float, coarse_dx: float) -> int:
    return int(np.ceil(n_fine * fine_dx / coarse_dx))


@pytest.mark.parametrize("centred", [True, False])
@pytest.mark.parametrize(("n_fine", "fine_dx", "coarse_dx"), GRID_CASES)
def test_box_average_matrix_rows_are_weighted_averages(
    n_fine: int, fine_dx: float, coarse_dx: float, centred: bool
) -> None:
    """Every coarse bin is an average of the fine cells it covers.

    The weights of a bin sum to one, except for bins that hang off the end of
    the fine grid, which sum to the covered fraction of the bin.
    """
    n_coarse = n_coarse_for(n_fine, fine_dx, coarse_dx)
    matrix = _box_average_matrix(
        n_fine, n_coarse, fine_dx, coarse_dx, centred=centred
    ).toarray()
    assert matrix.shape == (n_coarse, n_fine)
    assert (matrix >= 0).all()
    assert matrix.sum(axis=1) == pytest.approx(
        covered_fraction(n_coarse, coarse_dx, n_fine * fine_dx, centred=centred)
    )


@pytest.mark.parametrize(("n_fine", "fine_dx", "coarse_dx"), GRID_CASES)
def test_box_average_matrix_is_centred(
    n_fine: int, fine_dx: float, coarse_dx: float
) -> None:
    """A centred coarse grid overhangs both ends of the fine grid equally."""
    n_coarse = n_coarse_for(n_fine, fine_dx, coarse_dx)
    matrix = _box_average_matrix(
        n_fine, n_coarse, fine_dx, coarse_dx, centred=True
    ).toarray()
    # Reversing both the bins and the cells they cover is the same grid.
    assert matrix == pytest.approx(matrix[::-1, ::-1])


def test_box_average_matrix_uncentred_starts_with_the_fine_grid() -> None:
    """An uncentred coarse grid starts where the fine grid does.

    This is the down-dip case: the HF code hangs the stoch grid from the top
    edge of the plane, so for a 3.5km wide plane on a 2km grid the first row
    must cover [0, 2]km and the second [2, 3.5]km, with the 0.5km of padding
    below the bottom of the plane.
    """
    matrix = _box_average_matrix(7, 2, 0.5, 2.0, centred=False).toarray()
    assert matrix == pytest.approx(
        np.array(
            [
                [1 / 4, 1 / 4, 1 / 4, 1 / 4, 0, 0, 0],
                [0, 0, 0, 0, 1 / 4, 1 / 4, 1 / 4],
            ]
        )
    )


@pytest.mark.parametrize("centred", [True, False])
@pytest.mark.parametrize(("n_fine", "fine_dx", "coarse_dx"), GRID_CASES)
def test_box_average_matrix_conserves_mass(
    n_fine: int, fine_dx: float, coarse_dx: float, centred: bool
) -> None:
    """Averaging then re-integrating over the coarse cells preserves the integral."""
    n_coarse = n_coarse_for(n_fine, fine_dx, coarse_dx)
    matrix = _box_average_matrix(n_fine, n_coarse, fine_dx, coarse_dx, centred=centred)
    values = np.random.default_rng(2).uniform(0, 10, n_fine)
    coarse = matrix @ values
    assert (coarse.sum() * coarse_dx) == pytest.approx(values.sum() * fine_dx)


# --- Moment preservation -----------------------------------------------------

STOCH_RESOLUTIONS = [(2.0, 2.0), (1.0, 1.0), (0.7, 1.3), (0.5, 0.5)]


@pytest.mark.parametrize(("dx", "dy"), STOCH_RESOLUTIONS)
def test_convert_srf_to_stoch_preserves_moment(
    synthetic_srf: SrfFile, dx: float, dy: float
) -> None:
    """Total moment (slip x area) of each plane survives the down-sampling.

    The stoch cells are physically larger than the SRF patches, so the
    box average must be weighted by the overlap between the two grids for
    the sum of slip x area to be unchanged.
    """
    assert_moment_preserved(synthetic_srf, convert(synthetic_srf, dx, dy))


def test_point_moments_use_the_ruptures_own_rock(synthetic_srf: SrfFile) -> None:
    """A version 2.0 SRF's shear speed and density give the moment, not the 1D model's."""
    points = synthetic_srf.points.assign(vs=3e5, den=2.7)  # 24.3 GPa
    # slip in cm, over 1e6 cm^2 (100 m^2)
    np.testing.assert_allclose(
        point_moments(points, HF_MODEL), 24.3e9 * points["slip"] / 100 * 100
    )


def test_point_moments_take_the_hf_codes_layer_without_rock(
    synthetic_srf: SrfFile,
) -> None:
    """A point on an interface is in the layer above it, and one below the Moho is in the
    first layer at the Moho speed."""
    model = dataclasses.replace(
        HF_MODEL,
        model=pd.DataFrame(
            {
                "thickness": [1.0, 2.0, 5.0, 0.0],
                "Vs": [1.0, 2.0, 4.0, 5.0],
                "rho": [2.0, 2.5, 3.0, 3.5],
            }
        ),
        vs_moho=4.0,
    )
    points = synthetic_srf.points.iloc[:5].assign(
        dep=[0.5, 1.0, 1.001, 3.5, 50.0], slip=100.0, area=1e4
    )
    # 1 m of slip over 1 m^2, so the moment is the rigidity.
    np.testing.assert_allclose(
        point_moments(points, model), [2e9, 2e9, 10e9, 48e9, 48e9]
    )


def test_convert_srf_to_stoch_moment_follows_rigidity(synthetic_srf: SrfFile) -> None:
    """Stiffer rock raises a cell's moment and leaves its slip, rake and rise alone."""
    soft = convert(synthetic_srf, 2.0, 2.0)
    synthetic_srf.points = synthetic_srf.points.assign(vs=3e5, den=2.7)
    rock = convert(synthetic_srf, 2.0, 2.0)
    synthetic_srf.points["den"] *= 2
    dense = convert(synthetic_srf, 2.0, 2.0)
    for a, b, c in zip(planes(soft), planes(rock), planes(dense), strict=True):
        np.testing.assert_allclose(c.moment, 2 * b.moment, rtol=1e-6)
        for other in (a, c):
            assert other.attrs == b.attrs
            xr.testing.assert_identical(
                other.drop_vars("moment"), b.drop_vars("moment")
            )


def test_convert_srf_to_stoch_checks_the_total_moment(synthetic_srf: SrfFile) -> None:
    """Points the planes do not cover would lose their moment, so they are an error."""
    points = with_moment(synthetic_srf)
    extra = pd.concat([points, points.iloc[-1:]])
    with pytest.raises(ValueError, match="total moment"):
        convert_srf_to_stoch(
            synthetic_srf.header, extra, 2.0, 2.0, [STRESS_DROP] * 2, None
        )


def test_convert_srf_to_stoch_checks_each_planes_moment(
    synthetic_srf: SrfFile, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Moment moved from one plane to another is an error, though the total is right."""
    first, second = (
        float(p.moment.sum()) for p in planes(convert(synthetic_srf, 2.0, 2.0))
    )
    # One kernel along strike then one down dip for each plane.
    scales = iter([1.1, 1.0, 1.0 - 0.1 * first / second, 1.0])
    monkeypatch.setattr(
        "workflow.scripts.generate_stoch._box_average_matrix",
        lambda *args, **kwargs: _box_average_matrix(*args, **kwargs) * next(scales),
    )
    with pytest.raises(ValueError, match="plane 0's moment"):
        convert(synthetic_srf, 2.0, 2.0)


def test_convert_srf_to_stoch_stress_drop_follows_subfault_depth(
    synthetic_srf: SrfFile,
) -> None:
    """A stress parameter profile is interpolated at each subfault's own depth."""
    dx = dy = 0.5
    profile = {"depth_km": [1.0, 3.0], "values": [10.0, 90.0]}
    stoch_file = convert(synthetic_srf, dx, dy, profile)
    for i, plane in enumerate(planes(stoch_file)):
        header = synthetic_srf.header.iloc[i]
        depth = header["dtop"] + plane["dip"].values * np.sin(np.radians(header["dip"]))
        expected = np.clip(10.0 + 40.0 * (depth - 1.0), 10.0, 90.0)
        assert plane.stress_drop.values == pytest.approx(
            np.tile(expected[:, np.newaxis], (1, plane.sizes["strike"])), rel=1e-6
        )
    # The profile must vary across some plane for this to test anything.
    assert any(np.ptp(plane.stress_drop.values) > 0 for plane in planes(stoch_file))


def test_convert_srf_to_stoch_gives_each_plane_its_source(
    synthetic_srf: SrfFile,
) -> None:
    """Each plane takes its own source's stress parameter, and is labelled with it."""
    profile = {"depth_km": [0.0, 10.0], "values": [10.0, 110.0]}
    stoch_file = convert_srf_to_stoch(
        synthetic_srf.header,
        with_moment(synthetic_srf),
        0.5,
        0.5,
        [profile, 50.0],
        ["slab", "crustal"],
    )
    slab, crustal = planes(stoch_file)
    assert (slab.attrs["source"], crustal.attrs["source"]) == ("slab", "crustal")
    assert (crustal.stress_drop.values == 50.0).all()
    depth = 1.0 + slab["dip"].values * np.sin(np.radians(60.0))
    assert slab.stress_drop.values[:, 0] == pytest.approx(10.0 + 10.0 * depth)


def test_convert_srf_to_stoch_preserves_uniform_slip(synthetic_srf: SrfFile) -> None:
    """A uniform slip distribution down-samples to the same uniform slip."""
    dx = dy = 2.0
    synthetic_srf.points["slip"] = 42.0
    stoch_file = convert(synthetic_srf, dx, dy)
    for i, plane in enumerate(planes(stoch_file)):
        header = synthetic_srf.header.iloc[i]
        # Cells the plane only partially covers are scaled down by the
        # covered fraction of the cell, which is what keeps the moment
        # (rather than the slip value) constant. Along strike the grid is
        # centred on the plane, so the partial cells are at both ends.
        # Down-dip it hangs from the top edge, so they are the bottom row.
        covered_x = covered_fraction(
            plane.sizes["strike"], dx, header["len"], centred=True
        )
        covered_y = covered_fraction(
            plane.sizes["dip"], dy, header["wid"], centred=False
        )
        assert plane.slip.values == pytest.approx(
            42.0 * np.outer(covered_y, covered_x), rel=1e-5
        )


def test_convert_srf_to_stoch_grid_covers_the_plane(synthetic_srf: SrfFile) -> None:
    """The stoch grid is the smallest dx by dy grid covering the SRF plane."""
    dx, dy = 2.0, 2.0
    stoch_file = convert(synthetic_srf, dx, dy)
    for i, plane in enumerate(planes(stoch_file)):
        header = synthetic_srf.header.iloc[i]
        assert plane.sizes["strike"] == int(np.ceil(header["len"] / dx))
        assert plane.sizes["dip"] == int(np.ceil(header["wid"] / dy))
        assert plane.slip.values.shape == (plane.sizes["dip"], plane.sizes["strike"])
        assert plane.rise_time.values.shape == plane.slip.values.shape
        assert plane.rupture_time.values.shape == plane.slip.values.shape


def test_convert_srf_to_stoch_rise_is_slip_weighted(two_patch_srf: SrfFile) -> None:
    """Rise time is averaged in proportion to slip, not by area."""
    # All of the slip is on the patch with a rise time of 3s, so the cell
    # rise time must be 3s.
    two_patch_srf.points["slip"] = [0.0, 10.0]
    two_patch_srf.points["rise"] = [7.0, 3.0]

    (plane,) = planes(convert(two_patch_srf, 2.0, 2.0))
    assert plane.slip.values.shape == (1, 1)
    assert plane.rise_time.values.item() == pytest.approx(3.0)


@pytest.mark.parametrize(("dx", "dy"), STOCH_RESOLUTIONS)
def test_convert_srf_to_stoch_trup_is_not_scaled_by_coverage(
    synthetic_srf: SrfFile, dx: float, dy: float
) -> None:
    """Rupture time is a time, so partially covered cells must not dilute it.

    Slip is deliberately scaled down in the cells at the edge of the plane
    to conserve the moment. Applying the same scaling to the rupture time
    would make the rupture arrive early at the edges of every plane.
    """
    synthetic_srf.points["tinit"] = 5.0
    stoch_file = convert(synthetic_srf, dx, dy)
    for plane in planes(stoch_file):
        assert plane.rupture_time.values == pytest.approx(5.0, rel=1e-5)


def test_convert_srf_to_stoch_trup_matches_a_uniform_average(
    two_patch_srf: SrfFile,
) -> None:
    """A cell covering the whole plane gets the mean rupture time of the plane."""
    two_patch_srf.points["tinit"] = [4.0, 6.0]

    (plane,) = planes(convert(two_patch_srf, 2.0, 2.0))
    assert plane.rupture_time.values.item() == pytest.approx(5.0)


def test_convert_srf_to_stoch_zero_slip_rise(synthetic_srf: SrfFile) -> None:
    """Cells with no slip get a nominal (non-zero) rise time."""
    synthetic_srf.points["slip"] = 0.0
    stoch_file = convert(synthetic_srf, 2.0, 2.0)
    for plane in planes(stoch_file):
        assert (plane.slip.values == 0).all()
        assert plane.rise_time.values == pytest.approx(1e-5)


def test_average_rake_is_in_degrees(synthetic_srf: SrfFile) -> None:
    """The stoch header rake is a bearing in degrees, not radians."""
    synthetic_srf.points["rake"] = 185.0
    stoch_file = convert(synthetic_srf, 2.0, 2.0)
    for plane in planes(stoch_file):
        assert plane.attrs["rake"] == pytest.approx(185.0, abs=1e-3)


# --- stoch_resolution --------------------------------------------------------


def cost(
    extents: np.ndarray, resolution: float, target: float, padding_weight: float
) -> float:
    """The drift + weighted padding that stoch_resolution minimises, in cells."""
    cells = extents / resolution
    padding = (np.maximum(1, np.ceil(cells - 1e-9)) - cells).sum()
    drift = np.abs(cells - extents / target).sum()
    return float(drift + padding_weight * padding)


def srf2stoch_resolution(extent: float, target: float) -> float:
    """srf2stoch's target_dx: the whole number of cells closest to the target."""
    return extent / int(extent / target + 0.5)


@pytest.mark.parametrize("extent", [23.7, 6.5, 15.3, 41.05])
@pytest.mark.parametrize("target", [1.0, 2.0, 2.2, 3.0])
def test_stoch_resolution_zero_weight_is_the_target(
    extent: float, target: float
) -> None:
    """A padding weight of 0 gives the target, however much it pads."""
    assert stoch_resolution(
        np.array([extent, extent / 3]), np.array([0.1, 0.1]), target, 0.0, 0.0, None
    ) == pytest.approx(target)


@pytest.mark.parametrize("extent", [23.7, 6.5, 15.3, 41.05])
@pytest.mark.parametrize("target", [1.0, 2.0, 2.2, 3.0])
@pytest.mark.parametrize("padding_weight", [1.01, 2.0, 100.0])
def test_stoch_resolution_single_plane_matches_srf2stoch(
    extent: float, target: float, padding_weight: float
) -> None:
    """For a single plane, a padding weight above 1 is srf2stoch's target_dx."""
    assert stoch_resolution(
        np.array([extent]), np.array([0.1]), target, padding_weight, 0.0, None
    ) == pytest.approx(srf2stoch_resolution(extent, target))


def test_stoch_resolution_trades_padding_for_drift() -> None:
    """A large enough weight moves off the target to a resolution that pads less."""
    extents = np.array([3.4, 1.9, 5.1, 5.6])
    srf_resolutions = np.full(4, 0.1)
    exact = stoch_resolution(extents, srf_resolutions, 2.0, 0.0, 0.0, None)
    traded = stoch_resolution(extents, srf_resolutions, 2.0, 2.0, 0.0, None)
    assert exact == pytest.approx(2.0)
    assert traded != pytest.approx(2.0)
    assert cost(extents, traded, 2.0, 2.0) < cost(extents, exact, 2.0, 2.0)


def test_stoch_resolution_ties_go_to_the_target() -> None:
    """When padding exactly pays for the drift, the target wins."""
    # At weight 1, 1.9 km saves exactly as much padding as it drifts.
    extents = np.array([3.4, 1.9, 5.1, 5.6])
    srf_resolutions = np.full(4, 0.1)
    assert cost(extents, 1.9, 2.0, 1.0) == pytest.approx(cost(extents, 2.0, 2.0, 1.0))
    assert stoch_resolution(
        extents, srf_resolutions, 2.0, 1.0, 0.0, None
    ) == pytest.approx(2.0)


def test_stoch_resolution_equal_bounds_force_the_resolution() -> None:
    """Setting the minimum equal to the maximum forces that resolution."""
    assert stoch_resolution(
        np.array([6.5, 2.7]), np.array([0.5, 0.3]), 2.0, 10.0, 2.0, 2.0
    ) == pytest.approx(2.0)


def test_stoch_resolution_forces_finer_than_the_srf() -> None:
    """An upper bound below the SRF resolution is respected."""
    assert stoch_resolution(
        np.array([6.5]), np.array([0.5]), 0.25, 0.0, 0.0, 0.25
    ) == pytest.approx(0.25)


def test_stoch_resolution_is_no_finer_than_the_srf() -> None:
    """The planes are never up-sampled past the coarsest SRF resolution."""
    assert stoch_resolution(
        np.array([6.0, 4.0]), np.array([0.5, 0.25]), 0.1, 0.0, 0.0, None
    ) == pytest.approx(0.5)


def test_stoch_resolution_finds_a_common_factor() -> None:
    """Planes are fit exactly by a common factor of their extents near the target."""
    assert stoch_resolution(
        np.array([6.0, 4.0]), np.array([0.5, 0.5]), 1.8, 10.0, 0.0, None
    ) == pytest.approx(2.0)


@pytest.mark.parametrize("seed", range(10))
def test_stoch_resolution_beats_a_grid_search(seed: int) -> None:
    """No resolution in the bounds costs less than the chosen one."""
    rng = np.random.default_rng(seed)
    extents = np.round(rng.uniform(1, 30, rng.integers(1, 5)), 1)
    srf_resolutions = extents / rng.integers(5, 50, len(extents))
    min_resolution, max_resolution = np.sort(rng.uniform(0.5, 5, 2))
    target = rng.uniform(min_resolution, max_resolution)
    padding_weight = rng.uniform(0, 3)
    resolution = stoch_resolution(
        extents,
        srf_resolutions,
        target,
        padding_weight,
        min_resolution,
        max_resolution,
    )
    lower = min(max(min_resolution, srf_resolutions.max()), max_resolution)
    assert lower - 1e-9 <= resolution <= max_resolution + 1e-9
    best = cost(extents, resolution, target, padding_weight)
    for trial in np.linspace(lower, max_resolution, 2000):
        assert best <= cost(extents, trial, target, padding_weight) + 1e-9


def test_convert_srf_to_stoch_exact_resolution_has_no_sliver_cell(
    synthetic_srf: SrfFile,
) -> None:
    """A resolution dividing the plane exactly gives exactly that many cells.

    Without a tolerance, float error in length / dx can round up to an extra,
    almost entirely empty, cell.
    """
    # 2.7 / (2.7 / 31) is 31.000000000000004 in floating point.
    (_, plane) = planes(convert(synthetic_srf, 2.7 / 31, 1.5 / 3))
    assert plane.sizes["strike"] == 31
    assert plane.sizes["dip"] == 3


STOCH_CONFIG = {
    "stoch_target_dx": 2.0,
    "stoch_min_dx": 0.0,
    "stoch_max_dx": None,
    "stoch_target_dy": 2.0,
    "stoch_min_dy": 0.0,
    "stoch_max_dy": None,
    "stoch_padding_weight": 0.0,
}


def test_stoch_config_accepts_no_maximum() -> None:
    """A maximum of None means the resolution has no upper limit."""
    config = realisations.StochConfig.from_dict(
        STOCH_CONFIG | {"stoch_min_dx": 1.0, "stoch_max_dy": 2.0}
    )
    assert config.stoch_max_dx is None


@pytest.mark.parametrize(
    "bad",
    [
        {"stoch_min_dx": 3.0, "stoch_max_dx": 2.5},
        {"stoch_target_dx": 2.5, "stoch_max_dx": 2.0},
        {"stoch_target_dy": 1.0, "stoch_min_dy": 1.5},
        {"stoch_max_dx": float("inf")},
        {"stoch_target_dx": 0.0},
        {"stoch_padding_weight": -1.0},
    ],
)
def test_stoch_config_rejects_bad_values(bad: dict[str, float]) -> None:
    """The bounds must contain the target, and no limit is spelled None."""
    with pytest.raises(SchemaError):
        realisations.StochConfig.from_dict(STOCH_CONFIG | bad)


# --- Integration -------------------------------------------------------------


POINT = sources.Point.from_lat_lon_depth(
    np.array([-43.5, 172.0, 5000.0]),
    length_m=1000.0,
    width_m=1000.0,
    strike=45.0,
    dip=60.0,
    dip_dir=135.0,
)


def write_sources(
    realisation_ffp: Path, names: list[str], segments: dict[str, dict] | None = None
) -> None:
    """Give a realisation these sources, and their own `hf` tables."""
    realisations.SourceConfig(
        source_geometries=dict.fromkeys(names, POINT)
    ).write_to_realisation(realisation_ffp)
    dataclasses.replace(
        realisations.HFConfig.read_from_defaults(defaults.DefaultsVersion.v24_2_2_1),
        segments=segments or {},
    ).write_to_realisation(realisation_ffp)


@pytest.fixture
def realisation_ffp(tmp_path: Path) -> Path:
    """A realisation of one source using the default stoch configuration."""
    realisation_ffp = tmp_path / "realisation.json"
    realisations.RealisationMetadata(
        name="generate stoch test",
        version="1",
        defaults_version=defaults.DefaultsVersion.v24_2_2_1,
    ).write_to_realisation(realisation_ffp)
    write_sources(realisation_ffp, ["a"])
    return realisation_ffp


def test_generate_stoch_smoke(
    tmp_path: Path, realisation_ffp: Path, synthetic_srf: SrfFile
) -> None:
    """An SRF file on disk converts into a readable stoch slip model."""
    srf_ffp = tmp_path / "realisation.srf"
    stoch_ffp = tmp_path / "stoch.h5"
    srf.write_srf(srf_ffp, synthetic_srf)

    result = CliRunner().invoke(
        app, [str(realisation_ffp), str(srf_ffp), str(stoch_ffp)]
    )
    assert result.exit_code == 0, result.output

    stoch_dx, stoch_dy, stoch_planes = read_stoch(stoch_ffp)
    assert len(stoch_planes) == len(PLANE_SHAPES)

    srf_file = srf.read_srf(srf_ffp)
    config = realisations.StochConfig.read_from_realisation_or_defaults(
        realisation_ffp, defaults.DefaultsVersion.v24_2_2_1
    )
    stress_drop = realisations.HFConfig.read_from_realisation_or_defaults(
        realisation_ffp, defaults.DefaultsVersion.v24_2_2_1
    ).source["stress_drop_bars"]
    lengths = srf_file.header["len"].to_numpy(dtype=np.float64)
    widths = srf_file.header["wid"].to_numpy(dtype=np.float64)
    dx = stoch_resolution(
        lengths,
        lengths / srf_file.header["nstk"].to_numpy(),
        config.stoch_target_dx,
        config.stoch_padding_weight,
        config.stoch_min_dx,
        config.stoch_max_dx,
    )
    dy = stoch_resolution(
        widths,
        widths / srf_file.header["ndip"].to_numpy(),
        config.stoch_target_dy,
        config.stoch_padding_weight,
        config.stoch_min_dy,
        config.stoch_max_dy,
    )
    # Every plane shares the configured stoch dx/dy, as the HF code requires.
    assert stoch_dx == pytest.approx(dx)
    assert stoch_dy == pytest.approx(dy)
    for i, plane in enumerate(stoch_planes):
        header = srf_file.header.iloc[i]
        # Planes smaller than a cell round up to a single cell rather than
        # down-sampling to an empty grid.
        assert plane.slip.values.shape == (plane.sizes["dip"], plane.sizes["strike"])
        assert plane.attrs["dtop"] == pytest.approx(header["dtop"])
        assert plane.attrs["dip"] == pytest.approx(header["dip"])
        assert plane.attrs["strike"] == pytest.approx(header["stk"] % 360)
        assert (plane.slip.values >= 0).all()
        assert (plane.rise_time.values > 0).all()
        # The realisation's single stress parameter fills every subfault.
        assert (plane.stress_drop.values == stress_drop).all()
        # An SRF does not say which source a plane is.
        assert "source" not in plane.attrs
    # The written file stores the slip model at full precision, so the moment
    # survives the round trip.
    assert_moment_preserved(srf_file, xr.open_datatree(stoch_ffp, engine="h5netcdf"))


INTERFACE_HF = {"source": {"stress_drop_bars": {"depth_km": [0.0], "values": [85.0]}}}


def test_generate_stoch_takes_the_stress_parameter_sources_of_an_srf_share(
    tmp_path: Path, realisation_ffp: Path, synthetic_srf: SrfFile
) -> None:
    """An SRF's planes take the one stress parameter its sources share."""
    write_sources(realisation_ffp, ["a", "b"])
    srf_ffp = tmp_path / "realisation.srf"
    stoch_ffp = tmp_path / "stoch.h5"
    srf.write_srf(srf_ffp, synthetic_srf)

    result = CliRunner().invoke(
        app, [str(realisation_ffp), str(srf_ffp), str(stoch_ffp)]
    )
    assert result.exit_code == 0, result.output

    for plane in read_stoch(stoch_ffp)[2]:
        assert "source" not in plane.attrs
        assert (plane.stress_drop.values == 50.0).all()


def test_generate_stoch_refuses_unnamed_planes_of_differing_sources(
    tmp_path: Path, realisation_ffp: Path, synthetic_srf: SrfFile
) -> None:
    """An SRF does not name its planes' sources, so they must share `hf`."""
    write_sources(
        realisation_ffp, ["crustal", "interface"], {"interface": INTERFACE_HF}
    )
    srf_ffp = tmp_path / "realisation.srf"
    srf.write_srf(srf_ffp, synthetic_srf)

    result = CliRunner().invoke(
        app, [str(realisation_ffp), str(srf_ffp), str(tmp_path / "stoch.h5")]
    )

    assert isinstance(result.exception, ValueError)
    message = str(result.exception)
    assert "crustal" in message and "interface" in message and "85.0" in message


def test_read_stoch_keeps_plane_order(tmp_path: Path, synthetic_srf: SrfFile) -> None:
    """Planes come back in SRF order, even past ten planes.

    HDF5 lists groups by name, which would put plane_10 before plane_2.
    """
    plane = synthetic_srf.header.iloc[:1]
    synthetic_srf.header = pd.concat([plane] * 12, ignore_index=True)
    synthetic_srf.header["elon"] = 170.0 + np.arange(12)
    n_points = int(plane["nstk"].iloc[0] * plane["ndip"].iloc[0])
    synthetic_srf.points = pd.concat(
        [synthetic_srf.points.iloc[:n_points]] * 12, ignore_index=True
    )
    stoch_ffp = tmp_path / "stoch.h5"
    convert(synthetic_srf, 2.0, 2.0).to_netcdf(stoch_ffp, engine="h5netcdf")
    _, _, stoch_planes = read_stoch(stoch_ffp)
    assert [p.attrs["longitude"] for p in stoch_planes] == pytest.approx(
        170.0 + np.arange(12)
    )
