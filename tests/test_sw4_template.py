"""Tests for `workflow.scripts.sw4_template`.

The interesting behaviour here is geometric: the requested domain has to end up
as the *interior* of the SW4 grid, and the bottom refinement has to stay thick
enough to hold the bottom sponge. Both are invariants rather than values, so
they are tested as invariants.
"""

import dataclasses
from pathlib import Path

import h5py
import numpy as np
import pyproj
import pytest
from nzcvm.config.grids.terrain import Decay, SleveDecay
from nzcvm.formats import sfile

from source_modelling import sources
from workflow import crs as realisation_crs
from workflow import defaults, sw4
from workflow.bounding_box import BoundingBox
from workflow.realisations import (
    DomainParameters,
    NZCVMSettings,
    RealisationMetadata,
    Refinements,
    SourceConfig,
    SW4Command,
    SW4Parameters,
)
from workflow.scripts import sw4_template

SPONGE_KM = 12.0
"""The v26_7_1Hz sponge width, in kilometres."""

SW4_VERSIONS = [
    defaults.DefaultsVersion.v26_7_0_25Hz,
    defaults.DefaultsVersion.v26_7_0_5Hz,
    defaults.DefaultsVersion.v26_7_1Hz,
]
"""The defaults versions configured for SW4."""


@pytest.fixture
def domain() -> BoundingBox:
    """A rotated 20 x 20 km domain, small enough to keep the test sfile cheap.

    Returns
    -------
    BoundingBox
        The domain.
    """
    return BoundingBox.from_centroid_bearing_extents(
        centroid=np.array([-43.5, 172.5]),
        bearing=35.0,
        extent_x=20.0,
        extent_y=20.0,
    )


def sfile_origin_azimuth(
    domain: BoundingBox, shape: tuple[int, int], resolution: float
) -> np.ndarray:
    """The origin and azimuth of an sfile centred on a domain, along its axes.

    As `create-nzvm-input` grids it: in the domain's CRS, at the domain's grid
    bearing.

    Parameters
    ----------
    domain : BoundingBox
        The domain the sfile is centred on.
    shape : tuple[int, int]
        The (north, east) gridpoint counts of the coarsest grid.
    resolution : float
        The coarsest grid's horizontal spacing, in metres.

    Returns
    -------
    np.ndarray
        The sfile's ``[lon, lat, azimuth]`` of its bottom-left corner.
    """
    north_m, east_m = (np.array(shape) - 1) * resolution
    bearing = np.radians(domain.bearing)
    north_axis = np.array([np.sin(bearing), np.cos(bearing)])
    east_axis = np.array([np.cos(bearing), -np.sin(bearing)])
    origin = (
        domain.bounds.mean(axis=0) - north_m / 2 * north_axis - east_m / 2 * east_axis
    )
    lat, lon = realisation_crs.projected_to_wgs_depth(origin, domain.crs)
    return np.array([lon, lat, domain.bearing])


def write_sfile(
    path: Path,
    shape: tuple[int, int],
    resolution: float,
    origin_azimuth: np.ndarray,
    topography_height: float = 500.0,
    zmax: float = 1_000_000.0,
) -> None:
    """Write a minimal sfile carrying only what `generate_sw4_input` reads.

    Parameters
    ----------
    path : Path
        Where to write the file.
    shape : tuple[int, int]
        The (north, east) gridpoint counts of the coarsest grid.
    resolution : float
        The coarsest grid's horizontal spacing, in metres.
    origin_azimuth : np.ndarray
        The ``[lon, lat, azimuth]`` of the grid's bottom-left corner.
    topography_height : float
        The highest topography in the model, in metres above sea level.
    zmax : float
        The depth of the bottom of the model, in metres.
    """
    with h5py.File(path, "w") as f:
        f.attrs[sfile.ORIGIN_AZIM_ATTR] = origin_azimuth
        f.attrs[sfile.MIN_MAX_DEPTH_ATTR] = np.array([-topography_height, zmax])
        material = f.create_group(sfile.MATERIAL_GROUP)
        # A finer grid over the same footprint, to check the reader picks the
        # coarsest and still gets the same answer.
        for index, factor in enumerate((2, 1)):
            grid = material.create_group(f"grid_{index}")
            grid.attrs[sfile.HORIZONTAL_ATTR] = resolution / factor
            grid.attrs[sfile.NUMBER_OF_COMPONENTS_ATTR] = np.int32(1)
            grid.create_dataset(
                "Cs",
                data=np.zeros(
                    (
                        (shape[0] - 1) * factor + 1,
                        (shape[1] - 1) * factor + 1,
                        3,
                    ),
                    dtype=np.float32,
                ),
            )


def render(
    tmp_path: Path,
    domain: BoundingBox,
    depth_km: float,
    sfile_shape: tuple[int, int] = (121, 121),
    topography_height: float = 500.0,
    defaults_version: defaults.DefaultsVersion = defaults.DefaultsVersion.v26_7_1Hz,
    decay: Decay | None = None,
    topography_command: bool = True,
    origin_azimuth: np.ndarray | None = None,
    grid_parameters: dict[str, str | float] | None = None,
    sources_crs: pyproj.CRS | None = None,
) -> dict[str, list[dict[str, str]]]:
    """Run `generate_sw4_input` and parse the SW4 file it writes.

    Parameters
    ----------
    tmp_path : Path
        Scratch directory for the realisation, sfile and output.
    domain : BoundingBox
        The requested simulation domain.
    depth_km : float
        The requested simulation depth, in kilometres.
    sfile_shape : tuple[int, int]
        The (north, east) gridpoint counts of the velocity model at 400 m.
    topography_height : float
        The highest topography in the velocity model, in metres.
    defaults_version : DefaultsVersion
        The defaults the realisation takes its SW4 configuration from.
    decay : Decay | None
        The realisation's NZCVM terrain decay.
    topography_command : bool
        If False, drop the `topography` command from the SW4 commands.
    origin_azimuth : np.ndarray | None
        The sfile's ``[lon, lat, azimuth]``. Defaults to an sfile centred on
        the domain, along its axes.
    grid_parameters : dict[str, str | float] | None
        Parameters to set on the realisation's `grid` command.
    sources_crs : pyproj.CRS | None
        The CRS of the realisation's source, a point at the domain's centre.
        Defaults to the domain's CRS.

    Returns
    -------
    dict[str, list[dict[str, str]]]
        Each command's parameters, keyed by command name in file order.
    """
    realisation = tmp_path / "realisation.json"
    RealisationMetadata(
        name="test", version="1", defaults_version=defaults_version
    ).write_to_realisation(realisation)
    DomainParameters(domain=domain, depth=depth_km, duration=10.0).write_to_realisation(
        realisation
    )
    sources_crs = domain.crs if sources_crs is None else sources_crs
    point = sources.Point.from_lat_lon_depth(
        np.array([*np.mean(domain.corners, axis=0), 10_000.0]),
        length_m=1000.0,
        width_m=1000.0,
        strike=0.0,
        dip=90.0,
        dip_dir=90.0,
        crs=sources_crs,
    )
    SourceConfig(
        source_geometries={"point": point}, crs=sources_crs
    ).write_to_realisation(realisation)
    nzcvm_settings = NZCVMSettings.read_from_defaults(defaults_version)
    dataclasses.replace(nzcvm_settings, decay=decay).write_to_realisation(realisation)
    if not topography_command or grid_parameters:
        sw4_params = SW4Parameters.read_from_defaults(defaults_version)
        if not topography_command:
            sw4_params.commands = [
                command
                for command in sw4_params.commands
                if command.name != "topography"
            ]
        for command in sw4_params.commands:
            if command.name == "grid":
                command.parameters |= grid_parameters or {}
        sw4_params.write_to_realisation(realisation)
    velocity_model = tmp_path / "model.sfile"
    write_sfile(
        velocity_model,
        sfile_shape,
        400.0,
        sfile_origin_azimuth(domain, sfile_shape, 400.0)
        if origin_azimuth is None
        else origin_azimuth,
        topography_height=topography_height,
    )
    output = tmp_path / "sw4.in"
    sw4_template.generate_sw4_input(
        realisation,
        tmp_path / "stations.h5",
        tmp_path / "source.srf",
        velocity_model,
        tmp_path,
        output,
    )

    commands: dict[str, list[dict[str, str]]] = {}
    for line in output.read_text().splitlines():
        if not line.strip():
            continue
        name, *parameters = line.split()
        commands.setdefault(name, []).append(
            dict(parameter.split("=", 1) for parameter in parameters)
        )
    return commands


@pytest.mark.parametrize("depth_km", [10.0, 30.0, 60.0, 120.0, 350.0])
def test_bottom_refinement_holds_the_sponge(
    tmp_path: Path, domain: BoundingBox, depth_km: float
) -> None:
    """SW4's `check_supergrid_thickness` requires `nz[0]` to exceed the sponge.

    Only grid 0 carries a bottom taper, so the requirement is on the bottom
    refinement alone: the layer between the last `refinement zmax` and the
    grid's `z` must be strictly thicker than the sponge, so that at least one
    cell of it is not sponge.
    """
    commands = render(tmp_path, domain, depth_km)
    (grid,) = commands["grid"]
    bottom_top = float(commands["refinement"][-1]["zmax"])

    assert float(grid["z"]) - bottom_top > SPONGE_KM * 1000.0
    # The requested depth is interior and the sponge sits directly below it.
    assert float(grid["z"]) == pytest.approx((depth_km + SPONGE_KM) * 1000.0)


@pytest.mark.parametrize("defaults_version", SW4_VERSIONS)
@pytest.mark.parametrize("depth_km", [10.0, 30.0, 60.0, 120.0, 350.0])
def test_grid_spacing_is_the_theoretical_coarsest(
    tmp_path: Path,
    domain: BoundingBox,
    depth_km: float,
    defaults_version: defaults.DefaultsVersion,
) -> None:
    """The grid spacing can be read from the theoretical refinements.

    `generate_sw4_input` reads the sponge width from the adjusted refinements
    while `create-nzvm-input` reads it from the theoretical ones. That only
    agrees because topography adjustment moves bottoms, never resolutions.
    """
    theoretical = Refinements.read_from_defaults(defaults_version)

    (grid,) = render(tmp_path, domain, depth_km, defaults_version=defaults_version)[
        "grid"
    ]

    assert float(grid["h"]) == sw4.coarsest_resolution(theoretical, depth_km)


def test_topography_deepens_a_thin_implicit_layer(
    tmp_path: Path, domain: BoundingBox
) -> None:
    """The worked example in `_adjust_for_topography`.

    1200 m of topography puts the curvilinear bottom at 3600 m, 600 m (three
    200 m cells) below the 3000 m refinement. That bottom is pushed down to
    5400 m to give the implicit layer 12 cells, while the input refinements stay
    where they are.
    """
    commands = render(tmp_path, domain, 30.0, topography_height=1200.0)

    (topography,) = commands["topography"]
    assert float(topography["zmax"]) == pytest.approx(5400.0)
    assert [float(r["zmax"]) for r in commands["refinement"]] == [3000.0, 25000.0]


def test_velocity_model_must_cover_the_padded_grid(
    tmp_path: Path, domain: BoundingBox
) -> None:
    """The footprint is `(n - 1) * h` of the coarsest grid.

    The 20 km domain pads to 44 km, so a 48 km (121 points at 400 m) model
    covers it and a 40 km (101 points) model does not.
    """
    render(tmp_path, domain, 30.0, sfile_shape=(121, 121))

    with pytest.raises(ValueError, match="not contained in the velocity model"):
        render(tmp_path, domain, 30.0, sfile_shape=(101, 121))


def test_grid_pads_the_domain_by_one_sponge_per_side(
    tmp_path: Path, domain: BoundingBox
) -> None:
    """The requested domain is the grid's interior, not a slice of the sponge."""
    (grid,) = render(tmp_path, domain, 30.0)["grid"]

    # NOTE: In SW4 x = north, but in the workflow y = north.
    assert float(grid["x"]) == pytest.approx((domain.extent_y + 2 * SPONGE_KM) * 1000)
    assert float(grid["y"]) == pytest.approx((domain.extent_x + 2 * SPONGE_KM) * 1000)


def test_without_topography_keeps_the_refinements(
    tmp_path: Path, domain: BoundingBox
) -> None:
    """SW4 without topography is Cartesian, so no refinement moves for it."""
    depth_km = 60.0
    commands = render(
        tmp_path,
        domain,
        depth_km,
        topography_height=0.0,
        decay=SleveDecay(scale=1000.0),
        topography_command=False,
    )
    theoretical = Refinements.read_from_defaults(
        defaults.DefaultsVersion.v26_7_1Hz
    ).refinements_for_depth(depth_km)

    assert "topography" not in commands
    assert [float(refinement["zmax"]) for refinement in commands["refinement"]] == [
        refinement.bottom for refinement in theoretical[:-1]
    ]


def test_topography_command_with_a_decay_is_rejected(
    tmp_path: Path, domain: BoundingBox
) -> None:
    """A decay flattens the model, so SW4 must not also expect topography."""
    with pytest.raises(ValueError, match="include `topography`"):
        render(
            tmp_path,
            domain,
            30.0,
            topography_height=0.0,
            decay=SleveDecay(scale=1000.0),
        )


def test_no_topography_command_without_a_decay_is_rejected(
    tmp_path: Path, domain: BoundingBox
) -> None:
    """Without a decay the model keeps its topography, so SW4 needs it too."""
    with pytest.raises(ValueError, match="no `topography` command"):
        render(tmp_path, domain, 30.0, topography_command=False)


def test_without_topography_rejects_an_sfile_with_topography(
    tmp_path: Path, domain: BoundingBox
) -> None:
    """A nominal run needs the nominal sfile, whose free surface is at 0 m."""
    with pytest.raises(ValueError, match="above sea level"):
        render(
            tmp_path,
            domain,
            30.0,
            topography_height=500.0,
            decay=SleveDecay(scale=1000.0),
            topography_command=False,
        )


@pytest.mark.parametrize("defaults_version", SW4_VERSIONS)
def test_movie_images_render_with_zfp(
    tmp_path: Path, domain: BoundingBox, defaults_version: defaults.DefaultsVersion
) -> None:
    """The movie frames reach the input file compressed; one-frame images do not.

    A `zfp-*` option is not a timing key, so the peak-motion maps, which have
    none, still get the simulation end time.
    """
    images = render(tmp_path, domain, 30.0, defaults_version=defaults_version)[
        "imagehdf5"
    ]

    movies = [image for image in images if "timeInterval" in image]
    assert {image["mode"] for image in movies} == {"mag", "velmag", "uz"}
    for image in movies:
        assert int(image["zfp-precision"]) > 0

    stills = [image for image in images if "timeInterval" not in image]
    assert not any(key.startswith("zfp-") for image in stills for key in image)
    peaks = [image for image in stills if image["mode"] in {"hmax", "vmax"}]
    assert len(peaks) == 2
    # `render` writes a 10 s realisation.
    assert all(float(image["time"]) == 10.0 for image in peaks)


def test_zfp_key_is_not_an_image_timing_key() -> None:
    """A compressed image with no timing key still defaults to the end time."""
    sw4_params = SW4Parameters(
        verbose=2,
        printcycle=10,
        nz_min=12,
        commands=[
            SW4Command("grid"),
            SW4Command("imagehdf5", {"mode": "hmax", "zfp-accuracy": 1.0e-4}),
            SW4Command(
                "imagehdf5",
                {"mode": "velmag", "timeInterval": 0.1, "zfp-accuracy": 1.0e-4},
            ),
        ],
    )

    _, commands = sw4_template._build_sw4_commands(
        sw4_params,
        sw4.grid_projection(realisation_crs.DEFAULT_CRS),
        x=1.0,
        y=1.0,
        z=1.0,
        dx=1.0,
        azimuth=0.0,
        lon=172.5,
        lat=-43.5,
        velocity_model_name="model.sfile",
        velocity_model_directory=Path("velocity_model"),
        topography_zmax=None,
        simulation_time=42.0,
    )

    assert [command.render() for command in commands] == [
        "imagehdf5 mode=hmax zfp-accuracy=0.0001 time=42.0",
        "imagehdf5 mode=velmag timeInterval=0.1 zfp-accuracy=0.0001",
    ]


# The grid's map projection and the sfile's frame


def test_grid_projection_comes_from_the_crs(
    tmp_path: Path, domain: BoundingBox
) -> None:
    """The grid line starts with the NZTM projection the defaults used to hold."""
    output = tmp_path / "sw4.in"
    render(tmp_path, domain, 30.0)
    (grid_line,) = [
        line for line in output.read_text().splitlines() if line.startswith("grid ")
    ]
    assert grid_line.split()[1:6] == [
        "proj=tmerc",
        "ellps=GRS80",
        "lon_p=173.0",
        "lat_p=0.0",
        "scale=0.9996",
    ]


def test_utm_realisation_gets_its_zone(tmp_path: Path) -> None:
    """A realisation in UTM 19S grids SW4 in UTM 19S."""
    utm = BoundingBox.from_centroid_bearing_extents(
        np.array([-33.45, -70.67]),
        35.0,
        20.0,
        20.0,
        crs=realisation_crs.validate_crs("EPSG:32719"),
    )
    (grid,) = render(tmp_path, utm, 30.0)["grid"]
    assert grid["proj"] == "tmerc"
    assert grid["ellps"] == "WGS84"
    assert float(grid["lon_p"]) == -69.0
    assert float(grid["az"]) == pytest.approx(utm.bearing)


def test_grid_projection_in_the_realisation_is_refused(
    tmp_path: Path, domain: BoundingBox
) -> None:
    """A `grid` command that still sets its own projection is refused, rather
    than one of the two silently winning."""
    with pytest.raises(ValueError, match=r"\['lon_p', 'proj'\].*migrate"):
        render(
            tmp_path, domain, 30.0, grid_parameters={"proj": "tmerc", "lon_p": 170.0}
        )


def test_sfile_at_another_azimuth_is_refused(
    tmp_path: Path, domain: BoundingBox
) -> None:
    """An sfile made at another grid bearing (as one made in another CRS, or
    rotated by the great-circle bearing as before the CRS was stored, is) is
    refused."""
    origin_azimuth = sfile_origin_azimuth(domain, (121, 121), 400.0)
    origin_azimuth[2] += 0.09
    with pytest.raises(ValueError, match="grid azimuth"):
        render(tmp_path, domain, 30.0, origin_azimuth=origin_azimuth)


def test_sfile_placed_elsewhere_is_refused(tmp_path: Path, domain: BoundingBox) -> None:
    """An sfile big enough but placed away from the domain is refused."""
    origin_azimuth = sfile_origin_azimuth(domain, (121, 121), 400.0)
    origin_azimuth[1] += 0.05  # about 5.6 km north
    with pytest.raises(ValueError, match="outside the velocity model"):
        render(tmp_path, domain, 30.0, origin_azimuth=origin_azimuth)


def test_sources_in_another_crs_are_refused(tmp_path: Path) -> None:
    """SW4 grids the domain and places the rupture in one CRS, the domain's."""
    domain = BoundingBox.from_centroid_bearing_extents(
        np.array([-43.5, 172.5]), 30.0, 40.0, 40.0
    )
    with pytest.raises(ValueError, match="must be in one CRS"):
        render(
            tmp_path,
            domain,
            20.0,
            sources_crs=realisation_crs.validate_crs("EPSG:32759"),
        )
