"""A point source outside New Zealand, in UTM, through the pure-Python stages.

The stages after these need NZCVM's New Zealand data (the velocity model, and
the shear speeds the rupture is drawn in) and SW4 itself, so this stops at the
SW4 grid's projection and the rupture generator's input. The realisation's
region is registered with region_geo at run time: its land is a square around
the event, standing in for Chile's coast, and it has no back-arc polygon. A
second realisation uses region_geo's coarse `global` coastline.
"""

import json
import tomllib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import pytest
import shapely
import typer
import xarray as xr
from typer.testing import CliRunner

from rupture_generator.geometry import geometry_from_geojson
from source_modelling import focal_mechanism, sources
from workflow import crs as realisation_crs
from workflow import distances, sw4
from workflow.defaults import DefaultsVersion
from workflow.realisation_gen import gcmt
from workflow.realisations import (
    DomainParameters,
    RupturePropagationConfig,
    SourceConfig,
)
from workflow.scripts import (
    generate_domain,
    generate_rupture,
    im_calc,
    realisation_gen,
)

UTM_19S = pyproj.CRS.from_epsg(32719)
"""UTM zone 19S, for central Chile."""

EVENT = "chile"
LATITUDE, LONGITUDE = -33.2, -70.4
"""A shallow crustal event in the Andes east of Santiago."""

SOLUTIONS = pd.DataFrame(
    {
        "PublicID": [EVENT],
        "Latitude": [LATITUDE],
        "Longitude": [LONGITUDE],
        "CD": [10.0],
        "Mo": [3.5e24],  # Mw 5.6
        "strike1": [10.0],
        "dip1": [60.0],
        "rake1": [90.0],
        "strike2": [190.0],
        "dip2": [30.0],
        "rake2": [90.0],
    }
)


def make_realisation(tmp_path: Path, crs: str, region: str = "nz") -> Path:
    """Write the event's realisation, a point source, in a CRS and a region."""
    solutions = tmp_path / "solutions.csv"
    SOLUTIONS.to_csv(solutions, index=False)
    realisation = tmp_path / "realisation.json"
    gcmt.write_gcmt_realisation(
        EVENT,
        DefaultsVersion.v26_7_1Hz,
        realisation,
        gcmt.SourceType.POINT_SOURCE,
        nodal_plane=gcmt.NodalPlaneChoice.PLANE_1,
        tectonic_type=focal_mechanism.TectonicType.CRUSTAL,
        solution_origin=solutions,
        crs=realisation_crs.parse_crs(crs),
        region=region,
    )
    return realisation


def test_nztm_is_refused_for_chile(tmp_path: Path) -> None:
    """The default CRS, NZTM, is refused for an event in Chile, naming its zone."""
    with pytest.raises(ValueError, match="EPSG:32719"):
        make_realisation(tmp_path, "EPSG:2193")


def test_unreadable_crs_is_a_bad_parameter(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        realisation_gen.app,
        [
            "gcmt",
            EVENT,
            "26.7.1Hz",
            str(tmp_path / "realisation.json"),
            "--crs",
            "EPSG:4326",
        ],
        standalone_mode=False,
    )
    assert isinstance(result.exception, typer.BadParameter)
    assert result.exception.param is not None
    assert result.exception.param.name == "crs"


def test_unknown_region_is_a_bad_parameter(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        realisation_gen.app,
        [
            "gcmt",
            EVENT,
            "26.7.1Hz",
            str(tmp_path / "realisation.json"),
            "--region",
            "mars",
        ],
        standalone_mode=False,
    )
    assert isinstance(result.exception, typer.BadParameter)
    assert result.exception.param is not None
    assert result.exception.param.name == "region"


def square_around_event(half_width_m: float) -> shapely.Polygon:
    """A square in UTM 19S around the event, in longitude and latitude."""
    centre = realisation_crs.wgs_depth_to_projected(
        np.array([LATITUDE, LONGITUDE]), UTM_19S
    )
    square = shapely.segmentize(
        shapely.box(*(centre - half_width_m), *(centre + half_width_m)), 1000.0
    )
    to_lon_lat = pyproj.Transformer.from_crs(UTM_19S, "EPSG:4326", always_xy=True)
    return shapely.transform(
        square, lambda xy: np.column_stack(to_lon_lat.transform(xy[:, 0], xy[:, 1]))
    )


def test_point_source_in_utm(
    tmp_path: Path, register_region: Callable[[str, shapely.Geometry], str]
) -> None:
    region = register_region("chile_square", square_around_event(400_000.0))
    realisation = make_realisation(tmp_path, "EPSG:32719", region)

    # The sources are in UTM 19S and the realisation in its region, stored as keys.
    data = json.loads(realisation.read_text())
    assert data["sources"]["crs"] == "EPSG:32719"
    assert data["metadata"]["region"] == region
    source_config = SourceConfig.read_from_realisation(realisation)
    assert source_config.crs == UTM_19S
    (point,) = source_config.source_geometries.values()
    assert isinstance(point, sources.Point)
    assert point.crs == UTM_19S
    np.testing.assert_allclose(point.coordinates[:2], [LATITUDE, LONGITUDE], atol=1e-9)

    # Domain generation, over the region's land: the square, back in UTM.
    centre = realisation_crs.wgs_depth_to_projected(
        np.array([LATITUDE, LONGITUDE]), UTM_19S
    )
    land = shapely.box(*(centre - 400_000.0), *(centre + 400_000.0))
    generate_domain.generate_domain_from_realisation(
        realisation, generate_domain.Solver.SW4
    )
    domain = DomainParameters.read_from_realisation(realisation).domain
    assert domain.crs == UTM_19S
    assert domain.polygon.contains(shapely.Point(centre))
    # Not over the ocean as well: the mask trims the box from reaching every way.
    assert domain.polygon.intersection(land).area > 0.9 * domain.polygon.area
    # It is a rectangle on the map in UTM, as it was made.
    sides = np.linalg.norm(np.roll(domain.bounds, -1, axis=0) - domain.bounds, axis=1)
    np.testing.assert_allclose(sides[:2], sides[2:], rtol=1e-9)

    # SW4 grids it in UTM 19S, and places it where the CRS does.
    projection = sw4.grid_projection(domain.crs)
    assert projection["lon_p"] == -69.0
    sw4.check_grid_projection(
        domain.crs, projection, domain.pad((12, 12), (12, 12)).corners
    )

    # Distances are measured in UTM, which here is within 0.04% of the ellipsoid.
    hypocentre = distances.locate_hypocentre(
        SourceConfig.read_from_realisation(realisation),
        RupturePropagationConfig.read_from_realisation(realisation),
    )
    station_lat = np.array([-33.45, -32.9])
    station_lon = np.array([-70.67, -70.1])
    stations = xr.Dataset(
        coords={
            "station": ["SANT", "NE"],
            "latitude": ("station", station_lat),
            "longitude": ("station", station_lon),
        }
    )
    measured = distances.calculate_distances(
        SourceConfig.read_from_realisation(realisation), hypocentre, stations
    )
    _, _, geodesic = pyproj.Geod(ellps="WGS84").inv(
        np.full(2, hypocentre[1]), np.full(2, hypocentre[0]), station_lon, station_lat
    )
    np.testing.assert_allclose(measured.epi.values, geodesic / 1000.0, rtol=1e-3)

    # The region has no back-arc polygon, so no station is in the back-arc.
    site_parameters = im_calc.read_site_parameters(
        stations.assign(
            {name: ("station", [400.0, 400.0]) for name in ("vs30", "z1pt0", "z2pt5")}
        ),
        region,
    )
    np.testing.assert_array_equal(site_parameters.backarc.values, [False, False])

    # The domain is reported in longitude and latitude.
    lon_lat_domain = im_calc._to_lon_lat(domain.polygon, domain.crs)
    assert isinstance(lon_lat_domain, shapely.Polygon)
    assert lon_lat_domain.contains(shapely.Point(LONGITUDE, LATITUDE))
    np.testing.assert_allclose(
        np.asarray(lon_lat_domain.exterior.coords)[:4, ::-1], domain.corners, atol=1e-9
    )

    # The rupture generator is given the patch in UTM 19S, and reads it there.
    geometry_path = tmp_path / "geometry.geojson"
    rupture_path = tmp_path / "rupture.toml"
    generate_rupture.write_rupture_input(realisation, geometry_path, rupture_path)
    rupture = tomllib.loads(rupture_path.read_text())
    assert rupture["geometry"]["crs"] == "EPSG:32719"
    with open(geometry_path) as handle:
        (chart,) = geometry_from_geojson(handle, rupture["geometry"]["crs"]).values()
    patch_centre_m = chart.nodes.reshape(-1, 3).mean(axis=0) * 1000.0
    np.testing.assert_allclose(patch_centre_m[:2], centre, atol=2000.0)


def test_domain_over_the_global_coastline(tmp_path: Path) -> None:
    """region_geo's coarse world coastline, for a place without a region.

    An Mw 6.4 near Valparaiso: the domain reaches inland over Chile and
    Argentina, and not as far over the Pacific.
    """
    solutions = SOLUTIONS.assign(
        Latitude=-33.0, Longitude=-71.7, Mo=4.0e26, CD=20.0, dip1=25.0
    )
    solutions_ffp = tmp_path / "solutions.csv"
    solutions.to_csv(solutions_ffp, index=False)
    realisation = tmp_path / "realisation.json"
    gcmt.write_gcmt_realisation(
        EVENT,
        DefaultsVersion.v26_7_1Hz,
        realisation,
        gcmt.SourceType.POINT_SOURCE,
        nodal_plane=gcmt.NodalPlaneChoice.PLANE_1,
        tectonic_type=focal_mechanism.TectonicType.CRUSTAL,
        solution_origin=solutions_ffp,
        crs=UTM_19S,
        region="global",
    )
    generate_domain.generate_domain_from_realisation(realisation)

    domain = DomainParameters.read_from_realisation(realisation).domain
    assert domain.crs == UTM_19S
    centre = realisation_crs.wgs_depth_to_projected(np.array([-33.0, -71.7]), UTM_19S)
    assert domain.polygon.contains(shapely.Point(centre))
    lon_lat_domain = im_calc._to_lon_lat(domain.polygon, domain.crs)
    west, _, east, _ = shapely.bounds(lon_lat_domain)
    # Further inland (east) than out to sea (west) of the event.
    assert east - (-71.7) > 1.5 * ((-71.7) - west)
    # Santiago, inland, is in the domain.
    assert shapely.contains(lon_lat_domain, shapely.Point(-70.67, -33.45))
