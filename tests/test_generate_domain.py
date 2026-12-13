import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import shapely
from hypothesis import given
from hypothesis import strategies as st

from source_modelling import magnitude_scaling, sources
from workflow import defaults
from workflow.bounding_box import BoundingBox
from workflow.crs import DEFAULT_CRS
from workflow.realisations import (
    Magnitudes,
    Rakes,
    RealisationMetadata,
    RealisationParseError,
    SourceConfig,
    VelocityModelParameters,
)
from workflow.scripts import generate_domain
from workflow.scripts.generate_domain import Solver


@pytest.mark.parametrize(
    ("vs30", "expected_z1pt0_km"),
    [
        (200.0, 0.3365530072),
        (400.0, 0.2158956537),
        (760.0, 0.02354497053),
        (1500.0, 0.001756793443),
    ],
)
def test_chiou_youngs_08_z1pt0(vs30: float, expected_z1pt0_km: float) -> None:
    """Z1.0 matches Chiou & Youngs (2008), ln Z1.0[m] = 28.5 - 3.82/8 ln(Vs30^8 + 378.7^8).

    Reference values were computed from the published formula independently of
    the implementation, and match oq_wrapper's `chiou_young_08_calc_z1p0`, which
    this replaces. They are in km, so a dropped metre-to-km conversion fails.
    """
    assert generate_domain.chiou_youngs_08_z1pt0(vs30) == pytest.approx(
        expected_z1pt0_km, rel=1e-8
    )


def test_significant_duration_calculation() -> None:
    """Basic integration test for gm_models, tests that the interface works as we expect still."""
    ds595 = generate_domain.get_significant_duration(
        magnitude=6.5, distance=100.0, vs30=500.0, rake=180.0, z1pt0=5.0
    )
    assert isinstance(ds595, float)  # Should not be lying about the type
    assert np.isfinite(ds595), "Ds595 is invalid"
    # Check that ds595 is not in log-space or similar
    assert ds595 > 0, "Ds595 should be positive"
    assert ds595 < 1000, "Ds595 unrealistically high"
    # Combined with type checking this should be enough to catch most of these problems.


def test_simulation_max_depth_increases_with_mw() -> None:
    depth_mw5p0 = generate_domain.simulation_max_depth(magnitude=5.0, bottom_depth=10.0)
    depth_mw7p0 = generate_domain.simulation_max_depth(magnitude=6.0, bottom_depth=10.0)
    depth_mw9p0 = generate_domain.simulation_max_depth(magnitude=9.0, bottom_depth=10.0)
    assert depth_mw5p0 < depth_mw7p0 < depth_mw9p0, (
        "Depths do not increase with magnitude"
    )


@given(
    magnitude=st.floats(min_value=3.5, max_value=9.0),
    depth=st.floats(min_value=1.0, max_value=250),
)
def test_simulation_max_depth_more_than_bottom_depth(
    magnitude: float, depth: float
) -> None:
    simulation_depth = generate_domain.simulation_max_depth(magnitude, depth)
    assert np.isfinite(simulation_depth), "Invalid simulation depth"
    assert depth <= simulation_depth <= 350, "Sensible simulation depths are applied"


def test_estimate_domain_contains_fault_geometry() -> None:
    fault_coords = [(100000, 100000), (110000, 100000)]
    fault_geom = shapely.LineString(fault_coords)

    mock_fault = SimpleNamespace(geometry=fault_geom, crs=DEFAULT_CRS)
    source_config = SimpleNamespace(
        source_geometries={"fault_a": mock_fault}, crs=DEFAULT_CRS
    )

    rrups = {"fault_a": 5000.0}

    nz_outline = shapely.box(0, 0, 500000, 500000)

    result_domain = generate_domain.estimate_domain(
        source_config=source_config,  # ty: ignore[invalid-argument-type]
        rrups=rrups,
        nz_outline=nz_outline,
        fault_buffer=14.0,
    )

    assert result_domain.polygon.contains(fault_geom), (
        f"Domain polygon should contain the original fault geometry.\n"
        f"Fault bounds: {fault_geom.bounds}\n"
        f"Domain bounds: {result_domain.polygon.bounds}"
    )


def test_boundary_distance_is_farthest_corner_distance() -> None:
    """boundary_distance is the distance from the fault to the farthest domain corner."""
    fault = sources.Plane.from_centroid_strike_dip(
        np.array([-43.5, 172.6, 10.0]), 60.0, 20.0, 10.0, strike=45.0
    )
    domain = BoundingBox.from_centroid_bearing_extents(
        np.array([-43.5, 172.6]), 45.0, 100.0, 60.0
    )

    value = generate_domain.boundary_distance(domain, [fault])

    fault_polygon = cast(shapely.Polygon, fault.geometry)
    farthest_corner = max(
        fault_polygon.distance(shapely.Point(corner)) for corner in domain.bounds
    )
    nearest_boundary = max(
        domain.polygon.exterior.distance(shapely.Point(coord))
        for coord in fault_polygon.exterior.coords
    )
    assert value == pytest.approx(farthest_corner, rel=1e-6)
    assert value > nearest_boundary


def test_estimate_r_surface_rejects_rupture_deeper_than_rrup() -> None:
    """A rupture top deeper than the interpolated rrup raises a readable error."""
    rrup_interpolants = np.array([[5.0, 8.0], [50.0, 50.0]])
    with pytest.raises(ValueError) as excinfo:
        generate_domain.estimate_r_surface(
            rrup_interpolants, magnitude=5.4, ztor=np.float64(51.82468269271652)
        )
    message = str(excinfo.value)
    assert "51.8 km" in message
    assert "50.0 km" in message
    assert "magnitude 5.40" in message
    assert "np.float64" not in message


def test_generate_domain() -> None:
    """Basic E2E test to check that domain generation works without crashing or producing a silly domain."""
    # Inland Canterbury. This was `sources.Point(np.array([-43.0, -172.0, ...]))`,
    # projected coordinates 172 m west of NZTM's false origin, far outside New
    # Zealand, which the CRS's coverage check now refuses.
    source = sources.Point.from_lat_lon_depth(
        np.array([-43.0, 172.0, 10000.0]),
        length_m=1000,
        width_m=1000,
        strike=90.0,
        dip=45.0,
        dip_dir=180.0,
    )
    source_config = SourceConfig({"source": source})
    magnitudes = Magnitudes({"source": magnitude_scaling.BoldM(6.0)})
    rakes = Rakes({"source": 180.0})

    velocity_model_parameters = VelocityModelParameters(
        min_vs=500.0,
        version="2.09",
        topo_type="BULLDOZED",
        ds_multiplier=1.2,
        vs30=500.0,
        fault_buffer=14.0,
        s_wave_velocity=3500,
        rrup_interpolants=np.array([[5.0, 8.0], [50.0, 50.0]]),
    )
    domain_parameters = generate_domain.generate_domain(
        source_config,
        magnitudes,
        rakes,
        velocity_model_parameters,
    )
    assert shapely.contains(domain_parameters.domain.polygon, source.geometry)


@pytest.mark.parametrize(
    ("solver", "defaults_version", "fault_buffer", "error"),
    [
        # The fault buffer boundary itself is tested in `test_sw4.py`.
        (Solver.SW4, defaults.DefaultsVersion.v26_7_1Hz, 2.0, ValueError),
        (Solver.SW4, defaults.DefaultsVersion.v26_7_1Hz, 14.0, None),
        # EMOD3D has no supergrid sponge, so any buffer is accepted.
        (Solver.EMOD3D, defaults.DefaultsVersion.v26_7_1Hz, 2.0, None),
        # An EMOD3D-only defaults version has no SW4 configuration to check.
        (Solver.SW4, defaults.DefaultsVersion.v24_2_2_4, 14.0, RealisationParseError),
    ],
)
def test_sw4_domains_keep_sources_out_of_the_sponge(
    tmp_path: Path,
    solver: Solver,
    defaults_version: defaults.DefaultsVersion,
    fault_buffer: float,
    error: type[Exception] | None,
) -> None:
    """A domain with sources inside the SW4 supergrid sponge is never written."""
    realisation = tmp_path / "realisation.json"
    RealisationMetadata(
        name="test", version="1", defaults_version=defaults_version
    ).write_to_realisation(realisation)
    # Inland Canterbury. This was `sources.Point(np.array([-43.0, -172.0, ...]))`,
    # projected coordinates 172 m west of NZTM's false origin, far outside New
    # Zealand, which the CRS's coverage check now refuses.
    source = sources.Point.from_lat_lon_depth(
        np.array([-43.0, 172.0, 10000.0]),
        length_m=1000,
        width_m=1000,
        strike=90.0,
        dip=45.0,
        dip_dir=180.0,
    )
    SourceConfig({"source": source}).write_to_realisation(realisation)
    Magnitudes({"source": magnitude_scaling.BoldM(6.0)}).write_to_realisation(
        realisation
    )
    Rakes({"source": 180.0}).write_to_realisation(realisation)
    VelocityModelParameters(
        min_vs=500.0,
        version="2.09",
        topo_type="BULLDOZED",
        ds_multiplier=1.2,
        vs30=500.0,
        fault_buffer=fault_buffer,
        s_wave_velocity=3500,
        rrup_interpolants=np.array([[5.0, 8.0], [50.0, 50.0]]),
    ).write_to_realisation(realisation)

    with pytest.raises(error) if error else contextlib.nullcontext():
        generate_domain.generate_domain_from_realisation(realisation, solver)

    assert ("domain" in json.loads(realisation.read_text())) is (error is None)


@pytest.mark.parametrize("rake", [-135.0, -90.0, -60.0, -1.0, 0.0, 45.0, 90.0, 179.0])
def test_average_rake_single_fault_returns_input_rake(rake: float) -> None:
    """Averaging a single rake gives back that rake, in the range (-180, 180]."""
    avg = generate_domain.average_rake(
        Rakes(rakes={"A": rake}),
        Magnitudes(magnitudes={"A": magnitude_scaling.BoldM(7.0)}),
    )
    assert avg == pytest.approx(rake)


def test_average_rake_is_moment_weighted() -> None:
    """Rakes are averaged on the circle, weighted by seismic moment."""
    avg = generate_domain.average_rake(
        Rakes(rakes={"A": -80.0, "B": -100.0}),
        Magnitudes(
            magnitudes={
                "A": magnitude_scaling.BoldM(7.0),
                "B": magnitude_scaling.BoldM(7.0),
            }
        ),
    )
    assert avg == pytest.approx(-90.0)
    avg = generate_domain.average_rake(
        Rakes(rakes={"A": -80.0, "B": -100.0}),
        Magnitudes(
            magnitudes={
                "A": magnitude_scaling.BoldM(7.0),
                "B": magnitude_scaling.BoldM(5.0),
            }
        ),
    )
    assert -90.0 < avg < -80.0


def test_normal_fault_uses_normal_faulting_duration() -> None:
    """A normal fault's averaged rake selects the normal-faulting Ds595."""
    rake = generate_domain.average_rake(
        Rakes(rakes={"A": -90.0}),
        Magnitudes(magnitudes={"A": magnitude_scaling.BoldM(7.0)}),
    )
    ds_avg = generate_domain.get_significant_duration(7.0, 50.0, 500.0, rake, 0.3)
    ds_normal = generate_domain.get_significant_duration(7.0, 50.0, 500.0, -90.0, 0.3)
    assert ds_avg == pytest.approx(ds_normal)
