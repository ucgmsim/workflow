"""Tests for `workflow.sw4`."""

import numpy as np
import pyproj
import pytest

from workflow import defaults, sw4
from workflow.bounding_box import BoundingBox
from workflow.realisations import (
    BroadbandParameters,
    DomainParameters,
    Refinement,
    Refinements,
    SW4Command,
    SW4Parameters,
    VelocityModelParameters,
    find_command,
)

DEEPEST_SUPPORTED_DOMAIN_KM = 350.0
"""The deepest domain any realisation can ask for."""

SW4_VERSIONS = [
    defaults.DefaultsVersion.v26_7_0_25Hz,
    defaults.DefaultsVersion.v26_7_0_5Hz,
    defaults.DefaultsVersion.v26_7_1Hz,
]
"""The defaults versions configured for SW4."""


def sw4_parameters(**supergrid_parameters: float) -> SW4Parameters:
    """Build minimal SW4 parameters, with a `supergrid` command if given parameters."""
    commands = [SW4Command("grid", {"proj": "tmerc"})]
    if supergrid_parameters:
        commands.append(SW4Command("supergrid", dict(supergrid_parameters)))
    return SW4Parameters(verbose=2, printcycle=10, nz_min=12, commands=commands)


@pytest.mark.parametrize(
    "supergrid, resolution, expected",
    [
        pytest.param({"gp": 30}, 400.0, 12000.0, id="gp-scales-with-resolution"),
        pytest.param({"gp": 30}, 200.0, 6000.0, id="gp-scales-with-resolution-fine"),
        pytest.param({"width": 12000.0}, 400.0, 12000.0, id="width-is-fixed"),
        pytest.param({"width": 12000.0}, 200.0, 12000.0, id="width-is-fixed-fine"),
        pytest.param({"gp": 30, "width": 6000.0}, 400.0, 6000.0, id="width-over-gp"),
        pytest.param({}, 400.0, 12000.0, id="no-supergrid-command"),
        pytest.param({"dc": 0.02}, 400.0, 12000.0, id="sw4-default-gp"),
    ],
)
def test_supergrid_width(
    supergrid: dict[str, float], resolution: float, expected: float
) -> None:
    assert sw4.supergrid_width(sw4_parameters(**supergrid), resolution) == expected


@pytest.mark.parametrize(
    "resolution, expected", [(100.0, 3500.0), (200.0, 7000.0), (400.0, 14000.0)]
)
def test_minimum_fault_buffer_is_additive(resolution: float, expected: float) -> None:
    """The minimum buffer is `sponge + 5h`."""
    assert sw4.minimum_fault_buffer_m(sw4_parameters(gp=30), resolution) == expected


def test_check_fault_buffer_boundary() -> None:
    parameters = sw4_parameters(gp=30)
    sw4.check_fault_buffer(14.0, parameters, 400.0)
    with pytest.raises(ValueError, match=r"fault_buffer.*14\.000 km"):
        sw4.check_fault_buffer(13.9, parameters, 400.0)


def test_coarsest_resolution_is_the_bottom_refinement() -> None:
    refinements = Refinements.read_from_defaults(defaults.DefaultsVersion.v26_7_1Hz)
    assert sw4.coarsest_resolution(refinements, 3.0) == 100.0
    assert sw4.coarsest_resolution(refinements, 20.0) == 200.0
    assert sw4.coarsest_resolution(refinements, 60.0) == 400.0
    assert sw4.coarsest_resolution(refinements, DEEPEST_SUPPORTED_DOMAIN_KM) == 400.0


def test_lower_frequency_coarsest_resolution() -> None:
    """The lower-frequency versions coarsen to 800 m, twice 26.7.1Hz's 400 m,
    so they need a wider `fault_buffer` to clear the same sponge."""
    full = Refinements.read_from_defaults(defaults.DefaultsVersion.v26_7_1Hz)
    assert sw4.coarsest_resolution(full, DEEPEST_SUPPORTED_DOMAIN_KM) == 400.0
    half = Refinements.read_from_defaults(defaults.DefaultsVersion.v26_7_0_5Hz)
    assert sw4.coarsest_resolution(half, 3.0) == 200.0
    assert sw4.coarsest_resolution(half, 20.0) == 400.0
    assert sw4.coarsest_resolution(half, DEEPEST_SUPPORTED_DOMAIN_KM) == 800.0
    quarter = Refinements.read_from_defaults(defaults.DefaultsVersion.v26_7_0_25Hz)
    assert sw4.coarsest_resolution(quarter, 3.0) == 400.0
    assert sw4.coarsest_resolution(quarter, DEEPEST_SUPPORTED_DOMAIN_KM) == 800.0


MINIMUM_SPONGE_GRIDPOINTS = 12
"""The thinnest sponge, in cells of the coarsest grid, SW4's grid-interface
solve stays stable with at CFL 1.3. With 10 it fails to converge, and with 7.5
the solution is NaN within a few steps."""


@pytest.mark.parametrize("version", SW4_VERSIONS)
def test_sponge_is_resolved_on_the_coarsest_grid(
    version: defaults.DefaultsVersion,
) -> None:
    refinements = Refinements.read_from_defaults(version)
    parameters = SW4Parameters.read_from_defaults(version)
    coarsest = sw4.coarsest_resolution(refinements, DEEPEST_SUPPORTED_DOMAIN_KM)
    assert (
        sw4.supergrid_width(parameters, coarsest) / coarsest
        >= MINIMUM_SPONGE_GRIDPOINTS
    )


TARGET_POINTS_PER_WAVELENGTH = 8.0
"""The points per wavelength SW4 keeps below the nzcvm Vs floor."""

SURFACE_GRID_FREQUENCY_PRODUCT = 100.0
"""Grid spacing times frequency (m Hz) above the Vs floor: 26.7.1Hz's 100 m
surface grid, scaled by 1 / f for the lower-frequency versions."""


def vs_floor(version: defaults.DefaultsVersion) -> tuple[float, float]:
    """Read the nzcvm Vs floor the refinements are built around.

    Parameters
    ----------
    version : DefaultsVersion
        The defaults version.

    Returns
    -------
    elevation : float
        Depth at and below which the floor applies, in metres (positive down).
    vs_min : float
        The floor's minimum Vs, in m/s.
    """
    (clamp,) = (
        layer
        for layer in defaults.load_defaults(version)["nzcvm"]["layers"]
        if layer["type"] == "clamp"
    )
    (floor,) = clamp["clamps"]["vs"]["floors"]
    return floor["elevation"], floor["min"]


def spacing_at(refinements: Refinements, depth_m: float) -> float:
    """Find the grid spacing at a depth in the deepest supported domain.

    Parameters
    ----------
    refinements : Refinements
        The mesh refinements.
    depth_m : float
        The depth, in metres.

    Returns
    -------
    float
        The grid spacing of the layer containing `depth_m`, in metres.
    """
    return next(
        refinement.resolution
        for refinement in refinements.refinements_for_depth(DEEPEST_SUPPORTED_DOMAIN_KM)
        if refinement.bottom > depth_m
    )


@pytest.mark.parametrize("version", SW4_VERSIONS)
def test_refinements_coarsen_at_the_vs_floor(
    version: defaults.DefaultsVersion,
) -> None:
    """Every version coarsens at the nzcvm Vs floor, by one rule.

    With n points per wavelength a grid of spacing h resolves f where
    Vs >= n h f. Below the floor Vs is at least the floor's minimum, so the
    grid there is the coarsest that keeps 8 points per wavelength. Above it
    the grid is 26.7.1Hz's 100 m scaled by 1 / f. SW4 needs `nz_min` cells in
    the surface grid, so the transition sits at the floor or at that depth,
    whichever is deeper. A version that refines deeper than that pays for
    grid points it does not need.
    """
    refinements = Refinements.read_from_defaults(version)
    flo = BroadbandParameters.read_from_defaults(version).flo
    nz_min = SW4Parameters.read_from_defaults(version).nz_min
    elevation, vs_min = vs_floor(version)

    surface = SURFACE_GRID_FREQUENCY_PRODUCT / flo
    transition = max(elevation, nz_min * surface)

    above = spacing_at(refinements, transition - 1.0)
    below = spacing_at(refinements, transition)

    assert above == surface
    assert below == vs_min / (TARGET_POINTS_PER_WAVELENGTH * flo)
    assert vs_min / (below * flo) >= TARGET_POINTS_PER_WAVELENGTH


@pytest.mark.parametrize("version", SW4_VERSIONS)
def test_default_fault_buffer_is_the_derived_minimum(
    version: defaults.DefaultsVersion,
) -> None:
    """The default `fault_buffer` matches the minimum for the deepest domain."""
    sw4_params = SW4Parameters.read_from_defaults(version)
    refinements = Refinements.read_from_defaults(version)
    velocity_model = VelocityModelParameters.read_from_defaults(version)

    coarsest = sw4.coarsest_resolution(refinements, DEEPEST_SUPPORTED_DOMAIN_KM)
    assert velocity_model.fault_buffer * 1000.0 == sw4.minimum_fault_buffer_m(
        sw4_params, coarsest
    )


@pytest.mark.parametrize(
    "version",
    [version for version in defaults.DefaultsVersion if version not in SW4_VERSIONS],
)
def test_root_fault_buffer_is_left_alone(version: defaults.DefaultsVersion) -> None:
    assert VelocityModelParameters.read_from_defaults(version).fault_buffer == 2.0


@pytest.mark.parametrize("version", SW4_VERSIONS)
def test_default_prefilter_matches_hf_highpass(
    version: defaults.DefaultsVersion,
) -> None:
    """The LF prefilter and the HF highpass are a matched pair at `flo`."""
    prefilter = find_command(
        SW4Parameters.read_from_defaults(version).commands, "prefilter"
    )
    assert prefilter is not None
    flo = BroadbandParameters.read_from_defaults(version).flo

    assert prefilter.parameters["order"] == 4
    assert prefilter.parameters["passes"] == 2
    assert prefilter.parameters["fc2"] == pytest.approx(
        flo / (np.sqrt(2) - 1) ** (1 / 8), rel=1e-5
    )


@pytest.mark.parametrize("version", SW4_VERSIONS)
def test_default_topography_mapping_is_fourth_order(
    version: defaults.DefaultsVersion,
) -> None:
    """The curvilinear mapping keeps SW4's 4th-order accuracy at the zeta break.

    SW4's mapping is only C^(order-1) at the break, so convergence is about
    min(order, 4): order 3 loses an order of accuracy wherever topography
    is non-flat.
    """
    topography = find_command(
        SW4Parameters.read_from_defaults(version).commands, "topography"
    )
    assert topography is not None
    assert topography.parameters["order"] >= 4


@pytest.mark.parametrize("version", SW4_VERSIONS)
def test_default_movie_images_are_zfp_compressed(
    version: defaults.DefaultsVersion,
) -> None:
    """Every time-series image carries an integer ZFP precision."""
    movies = [
        command
        for command in SW4Parameters.read_from_defaults(version).commands
        if command.name == "imagehdf5" and "timeInterval" in command.parameters
    ]
    assert movies
    for command in movies:
        precision = command.parameters["zfp-precision"]
        assert isinstance(precision, int)
        assert 0 < precision <= 32


def test_check_lateral_gridpoints() -> None:
    parameters = sw4_parameters(width=12000.0)
    # 100 km domain padded to 124 km: 100 km of interior.
    sw4.check_lateral_gridpoints(124000.0, 124000.0, parameters, 400.0)
    # Boundary case: exactly 2 * 5 gridpoints of interior.
    sw4.check_lateral_gridpoints(28000.0, 28000.0, parameters, 400.0)
    with pytest.raises(ValueError, match="supergrid sponges"):
        sw4.check_lateral_gridpoints(27999.0, 28000.0, parameters, 400.0)
    with pytest.raises(ValueError, match="supergrid sponges"):
        sw4.check_lateral_gridpoints(28000.0, 27999.0, parameters, 400.0)


def test_absorbed_period() -> None:
    parameters = sw4_parameters(width=12000.0)
    assert sw4.absorbed_period(parameters, 400.0, 3.5) == pytest.approx(7.96, abs=5e-3)
    assert sw4.absorbed_period(parameters, 400.0, 3.5, 60.0) == pytest.approx(
        3.98, abs=5e-3
    )
    assert sw4.absorbed_period(parameters, 400.0, 3.5, 85.0) == pytest.approx(
        0.69, abs=5e-3
    )
    assert sw4.absorbed_period(parameters, 400.0, 3.5, 90.0) == pytest.approx(0.0)


@pytest.mark.parametrize(
    "gridpoints, resolution, expected",
    [(20, 400.0, 8000.0), (45, 200.0, 9000.0), (1, 100.0, 100.0)],
)
def test_supergrid_width_reads_gp(
    gridpoints: int, resolution: float, expected: float
) -> None:
    """A non-default `gp=` is used instead of SW4's default thickness."""
    parameters = sw4_parameters(gp=gridpoints)
    assert sw4.supergrid_width(parameters, resolution) == expected
    assert sw4.minimum_fault_buffer_m(parameters, resolution) == expected + (
        sw4.STENCIL_MARGIN_GRIDPOINTS * resolution
    )


def test_check_fault_buffer_just_below_minimum() -> None:
    """A buffer a few metres short of the minimum is rejected, with every
    quantity in the message converted to kilometres."""
    parameters = sw4_parameters(gp=20)
    # Sponge 20 * 400 m = 8 km, plus 5 * 400 m = 2 km of stencil margin.
    sw4.check_fault_buffer(10.0, parameters, 400.0)
    with pytest.raises(ValueError) as error:
        sw4.check_fault_buffer(9.995, parameters, 400.0)
    assert str(error.value) == (
        "The fault buffer of 9.995 km is smaller than the 10.000 km needed to "
        "keep sources out of the SW4 supergrid absorbing layer. On a 400 m "
        "coarsest grid the sponge is 8.000 km wide, and a source needs a further "
        "5 grid points (2.000 km) of clearance for its own stencil and the "
        "dissipation operator. Inside the layer SW4 solves a damped, "
        "coordinate-stretched equation, so the result is not a ground motion. "
        "Raise velocity_model.fault_buffer to at least 10.000 km, or narrow the "
        "supergrid."
    )


@pytest.mark.parametrize("axis", ["x", "y"])
def test_check_lateral_gridpoints_names_the_narrow_axis(axis: str) -> None:
    """With `gp=` the sponge scales with the grid, and the error names the
    axis that is too narrow."""
    parameters = sw4_parameters(gp=20)
    # Two 8 km sponges plus 10 * 400 m of interior.
    sw4.check_lateral_gridpoints(20000.0, 20000.0, parameters, 400.0)
    extents = {"x": 20000.0, "y": 20000.0}
    extents[axis] = 19600.0
    with pytest.raises(ValueError) as error:
        sw4.check_lateral_gridpoints(extents["x"], extents["y"], parameters, 400.0)
    assert str(error.value) == (
        f"The SW4 grid's {axis} extent of 19.600 km leaves only 3.600 km between "
        "its two 8.000 km supergrid sponges, but at least 4.000 km (10 grid points "
        "on a 400 m grid) is needed for a usable interior. Widen the domain or "
        "narrow the supergrid."
    )


def domain_parameters(depth: float) -> DomainParameters:
    """Build a 10 km by 20 km (200 km^2) domain of the given depth."""
    return DomainParameters(
        domain=BoundingBox.from_centroid_bearing_extents(
            centroid=np.array([-43.53092, 172.63701]),
            bearing=0.0,
            extent_x=10.0,
            extent_y=20.0,
        ),
        depth=depth,
        duration=60.0,
    )


@pytest.mark.parametrize(
    "depth, expected",
    [
        # 1 km at 100 m, 2 km at 200 m, then 2 km at the unbounded 400 m:
        # 2e11 / 1e6 + 4e11 / 8e6 + 4e11 / 6.4e7.
        pytest.param(5.0, 200000 + 50000 + 6250, id="extends-below-refinements"),
        # The 200 m layer is truncated to the 2 km domain depth.
        pytest.param(2.0, 200000 + 25000, id="truncated-to-depth"),
        # The only layer is truncated to 150 m.
        pytest.param(0.15, 30000, id="single-layer"),
    ],
)
def test_gridpoints_from_domain(depth: float, expected: int) -> None:
    refinements = Refinements(
        refinements=[Refinement(100.0, 1000.0), Refinement(200.0, 3000.0)],
        unbounded_refinement_resolution=400.0,
    )
    gridpoints = sw4.gridpoints_from_domain(domain_parameters(depth), refinements)
    assert isinstance(gridpoints, int)
    assert gridpoints == expected


def test_gridpoints_from_domain_floors_each_layer() -> None:
    """Each layer's count is floored on its own before summing."""
    refinements = Refinements(
        refinements=[Refinement(300.0, 1000.0), Refinement(600.0, 3000.0)],
        unbounded_refinement_resolution=600.0,
    )
    # 2e11 / 2.7e7 = 7407.4 and 4e11 / 2.16e8 = 1851.9: floored separately
    # that is 9258, not the 9259 of flooring the sum.
    assert sw4.gridpoints_from_domain(domain_parameters(3.0), refinements) == 9258


# The grid's map projection


@pytest.mark.parametrize(
    ("epsg", "expected"),
    [
        # EPSG:2193 gives back exactly the grid projection the defaults files
        # held before the CRS was stored.
        (
            2193,
            {
                "proj": "tmerc",
                "ellps": "GRS80",
                "lon_p": 173.0,
                "lat_p": 0.0,
                "scale": 0.9996,
            },
        ),
        # UTM zone 19S (Chile): central meridian -69, WGS84, k 0.9996. Its
        # false northing of 10,000 km is dropped, since SW4 measures from the
        # origin.
        (
            32719,
            {
                "proj": "tmerc",
                "ellps": "WGS84",
                "lon_p": -69.0,
                "lat_p": 0.0,
                "scale": 0.9996,
            },
        ),
    ],
)
def test_grid_projection_of_a_crs(epsg: int, expected: dict[str, object]) -> None:
    assert sw4.grid_projection(pyproj.CRS.from_epsg(epsg)) == expected


def test_projection_starts_with_proj() -> None:
    """PROJ needs `+proj` first, and SW4 writes the options in the order given."""
    projection = sw4.grid_projection(pyproj.CRS.from_epsg(2193))
    assert next(iter(projection)) == "proj"
    assert set(projection) <= sw4.GRID_PROJECTION_KEYS


@pytest.mark.parametrize(
    ("crs", "match"),
    [
        ("EPSG:3857", "Pseudo Mercator"),
        (
            "+proj=lcc +lat_1=-30 +lat_2=-40 +lon_0=170 +ellps=GRS80 +units=m",
            "Lambert Conic Conformal",
        ),
        ("+proj=tmerc +lon_0=170 +a=6378000 +rf=300 +units=m", "no named ellipsoid"),
        ("+proj=tmerc +lon_0=2 +pm=paris +ellps=GRS80 +units=m", "prime meridian"),
    ],
)
def test_projection_sw4_cannot_use_is_refused(crs: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        sw4.grid_projection(pyproj.CRS(crs))


@pytest.mark.parametrize(
    ("epsg", "centroid"),
    [
        (2193, (-43.5, 172.6)),
        (2193, (-38.0, 177.8)),
        (2193, (-46.0, 167.0)),
        (32719, (-33.45, -70.67)),
        (32611, (34.05, -118.24)),
    ],
)
def test_sw4_places_the_domain_where_the_crs_does(
    epsg: int, centroid: tuple[float, float]
) -> None:
    """Measured from the origin, SW4's projection (from NAD83 latitude and
    longitude) and the CRS (from WGS84) agree to well under a millimetre over a
    300 x 200 km domain."""
    crs = pyproj.CRS.from_epsg(epsg)
    projection = sw4.grid_projection(crs)
    domain = BoundingBox.from_centroid_bearing_extents(
        centroid, 30.0, 300.0, 200.0, crs
    )
    sw4.check_grid_projection(crs, projection, domain.corners)

    definition = (
        f"+proj=tmerc +ellps={projection['ellps']} +lon_0={projection['lon_p']}"
        f" +lat_0={projection['lat_p']} +k_0={projection['scale']} +units=m"
    )
    lat, lon = domain.corners.T
    sw4_xy = np.column_stack(
        pyproj.Transformer.from_crs(
            sw4.SW4_GEOGRAPHIC_CRS, definition, always_xy=True
        ).transform(lon, lat)
    )
    np.testing.assert_allclose(
        sw4_xy - sw4_xy[0], domain.bounds - domain.bounds[0], atol=1e-6
    )


def test_a_wrong_projection_is_caught() -> None:
    """A projection SW4 would place the domain with elsewhere fails the check."""
    crs = pyproj.CRS.from_epsg(2193)
    domain = BoundingBox.from_centroid_bearing_extents((-43.5, 172.6), 30.0, 100, 100)
    wrong = sw4.grid_projection(crs) | {"lon_p": 172.0}
    with pytest.raises(ValueError, match="places the domain up to"):
        sw4.check_grid_projection(crs, wrong, domain.corners)
