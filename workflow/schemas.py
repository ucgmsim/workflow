"""Module containing schema definitions for the realisation specification.

See the `realisations` module, or repository wiki pages (specifically
the [Realisations page](https://github.com/ucgmsim/workflow/wiki/Realisations), and the
[Realisations Proposal page](https://github.com/ucgmsim/workflow/wiki/Realisation-Proposal))
for a description of realisations and the schemas.
"""

import dataclasses
import datetime
import functools
import itertools
import math
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from nzcvm.coordinates import Coordinate
from schema import And, Literal, Optional, Or, Schema, Use

import gm_models
from gm_models.constants import TectType
from IM import im_calculation
from site_calculation.backarc import BackarcModel
from source_modelling import rupture_propagation, sources
from workflow import crs as realisation_crs
from workflow import region as realisation_region
from workflow.bounding_box import BoundingBox
from workflow.defaults import DefaultsVersion

if TYPE_CHECKING:
    from nzcvm.config.grids.terrain import Decay
    from nzcvm.config.layers import LayerConfig


class Stype(StrEnum):
    """Options for slip time function (stype) in generic_slip2srf."""

    esg2006 = "esg2006"
    urs = "urs"
    ucsb = "ucsb"
    ucsb2 = "ucsb2"
    ucsb_T = "ucsb-T"  # noqa: N815
    ucsb_varT1 = "ucsb-varT1"  # noqa: N815
    cos = "cos"
    seki = "seki"


class SiteAmpModel(StrEnum):
    """Site amplification models for broadband simulation."""

    CB2014 = "cb2014"
    BA2018 = "ba2018"


class KModel(IntEnum):
    """Correlation length models for genslip."""

    SOMERVILLE = 1
    MAI = 2
    FRANKEL = 3
    MAI_SOMERVILLE = 4
    SUZUKI = 5
    INPUT_CORNERS = -1


@dataclasses.dataclass
class PointSourceParams:
    """Parameters for point source approximation."""

    stype: Stype
    """Slip type for generic_slip2srf"""

    risetime: float
    """Rise time for generic_slip2srf"""

    risetimefac: float
    """Rise time factor for generic_slip2srf"""

    risetimedep: float
    """Rise time depth dependency for generic_slip2srf"""

    inittime: float
    """Initial time for generic_slip2srf"""

    @classmethod
    def from_dict(cls, params_dict: dict) -> "PointSourceParams":
        """Create PointSourceParams from a dictionary.

        This class method is necessary because the schema library passes validated
        dictionaries to the Use() constructor, but dataclasses require keyword arguments
        to be unpacked with **kwargs. This method handles the unpacking automatically.

        Parameters
        ----------
        params_dict : dict
            The dictionary containing parameters for PointSourceParams.

        Returns
        -------
        PointSourceParams
            A new instance created from the dictionary.
        """
        return cls(**params_dict)


# NOTE: These functions seem silly and short, however there is a good
# reason for the choice to create functions like this. The reason is
# because when the schema library reports an error (such as the input
# file having a negative depth value) it prints the name of the
# function. So
#
# And(float, lambda x: x > 0).validate(-12)
#
# Would report the error
#
# schema.SchemaError: <lambda>(-12) should evaluate to True
#
# But using the function `is_positive` we instead have
#
# And(float, is_positive).validate(-12)
# schema.SchemaError: is_positive(-12) should evaluate to True
#
# So using short functions with names improves the error reporting
# from the library.
#
# Accordingly, the most trivial of these functions lack docstrings.


def _is_positive(x: float) -> bool:
    return x > 0


def _is_non_negative(x: float) -> bool:
    return x >= 0


def _is_valid_latitude(latitude: float) -> bool:
    return -90 <= latitude <= 90


def _is_valid_longitude(longitude: float) -> bool:
    return -180 <= longitude <= 180


def _is_plausible_magnitude(
    magnitude: float,
) -> bool:
    return magnitude < 11


def _is_valid_degrees(degrees: float) -> bool:
    return -360 <= degrees <= 360


def _is_valid_local_coordinate(
    coordinate: float,
) -> bool:
    return 0 <= coordinate <= 1


def _is_valid_bearing(bearing: float) -> bool:
    return 0 <= bearing <= 360


def _is_valid_dip(dip: float) -> bool:
    return 0 <= dip <= 90


def _is_proportion(x: float) -> bool:
    return 0 <= x <= 1


def _is_depth_profile(profile: dict) -> bool:
    """Check that a depth profile can be interpolated.

    Parameters
    ----------
    profile : dict
        The profile, with `depth_km` and `values` lists.

    Returns
    -------
    bool
        True if `depth_km` is non-empty and strictly increasing, with one
        value for each depth.
    """
    depths = profile["depth_km"]
    return (
        len(depths) > 0
        and len(depths) == len(profile["values"])
        and all(a < b for a, b in itertools.pairwise(depths))
    )


def _is_correct_corner_shape(corners: np.ndarray) -> bool:
    """Check if the corner shape matches the corner shape for plane sources.

    Parameters
    ----------
    corners : np.ndarray
        The corners to validate

    Returns
    -------
    bool
        True if the corners has the shape (4, 3) (one for each point
        and three components lat, lon and depth).
    """
    return corners.shape == (4, 3)


def _is_correct_fault_corner_shape(corners: np.ndarray) -> bool:
    """Check if the corner shape matches the definition of corners for a fault (multi-plane; type-4).

    Parameters
    ----------
    corners : np.ndarray
        The corners to validate

    Returns
    -------
    bool
        True if the corners have shape (n x 4 x 3).
    """
    if len(corners.shape) != 3:
        return False
    return corners.shape[1:] == (4, 3)


def _has_non_negative_depth(corners: np.ndarray) -> bool:
    """Check the depth component of corners array is non-negative.

    Parameters
    ----------
    corners : np.ndarray
        The corners to validate.

    Returns
    -------
    bool
        Returns true if the last column of the corners is
        non-negative.
    """
    return bool(np.all(corners[:, -1] >= 0))


def _corners_to_array(corners_spec: list[dict[str, float]]) -> np.ndarray:
    """Convert a list of coordinates to a numpy array in the corner format.

    Parameters
    ----------
    corners_spec : list[dict[str, float]]
        The corners to convert.

    Returns
    -------
    np.ndarray
        An array of shape (n x 3) where columns 0, 1, and 2 correspond
        to latitude, longitude, and depth respectively.
    """
    corners_array = []
    for corner in corners_spec:
        if "depth" in corner:
            corners_array.append(
                [corner["latitude"], corner["longitude"], corner["depth"]]
            )
        else:
            corners_array.append([corner["latitude"], corner["longitude"]])
    return np.array(corners_array)


NUMBER = And(Or(float, int), Use(float))

FAULT_LOCAL_COORDINATES_SCHEMA = Schema(
    And(
        {
            Literal(
                "s",
                description="The `s` coordinate (fraction of length, in range [0, 1])",
            ): And(NUMBER, _is_valid_local_coordinate),
            Literal(
                "d",
                description="The `d` coordinate (fraction of width, in range [0, 1])",
            ): And(NUMBER, _is_valid_local_coordinate),
        },
        Use(lambda local_coords: np.array([local_coords["s"], local_coords["d"]])),
    )
)


LAT_LON_SCHEMA = And(
    [
        {
            Literal("latitude", description="Latitude (in decimal degrees)"): And(
                NUMBER, _is_valid_latitude
            ),
            Literal("longitude", description="Longitude (in decimal degrees)"): And(
                NUMBER, _is_valid_longitude
            ),
        }
    ],
    Use(
        lambda latlon: np.array([[row["latitude"], row["longitude"]] for row in latlon])
    ),
)

POINT_COORD_SCHEMA = And(
    {
        Literal("latitude", description="Latitude (in decimal degrees)"): And(
            NUMBER, _is_valid_latitude
        ),
        Literal("longitude", description="Longitude (in decimal degrees)"): And(
            NUMBER, _is_valid_longitude
        ),
        Literal("depth", description="Depth (in metres)"): And(
            NUMBER, _is_non_negative
        ),
    },
    Use(
        lambda latlon: np.array(
            [latlon["latitude"], latlon["longitude"], latlon["depth"]]
        )
    ),
)

POINT_SCHEMA = Schema(
    And(
        {
            Literal(
                "type",
                description="The type of the source geometry (Point, Plane or Fault)",
            ): "point",
            Literal(
                "coordinates", description="The coordinates of the point source"
            ): POINT_COORD_SCHEMA,
            Literal("length", description="The pseudo-length of the point source"): And(
                NUMBER, _is_positive
            ),
            Literal("width", description="The pseudo-width of the point source"): And(
                NUMBER, _is_positive
            ),
            Literal(
                "strike", description="The strike bearing of the point source"
            ): And(NUMBER, _is_valid_bearing),
            Literal("dip", description="The dip angle of the point source"): And(
                NUMBER, _is_valid_dip
            ),
            Literal(
                "dip_dir", description="The dip direction bearing of the point source"
            ): And(NUMBER, _is_valid_bearing),
        },
        # The section's CRS is a sibling of its sources, so each source
        # validates to a function that builds it in that CRS (see
        # `SOURCE_SCHEMA`).
        Use(
            lambda schema: functools.partial(
                sources.Point.from_lat_lon_depth,
                schema["coordinates"],
                length_m=schema["length"],
                width_m=schema["width"],
                strike=schema["strike"],
                dip=schema["dip"],
                dip_dir=schema["dip_dir"],
            )
        ),
    )
)

PLANE_SCHEMA = Schema(
    And(
        {
            Literal(
                "type",
                description="The type of the source geometry (Point, Plane or Fault)",
            ): "plane",
            Literal(
                "corners",
                description="The corners of the plane (shape 4 x 3: lat, lon, depth)",
            ): And(
                Use(_corners_to_array),
                _is_correct_corner_shape,
                _has_non_negative_depth,
            ),
        },
        Use(
            lambda schema: functools.partial(
                sources.Plane.from_corners, schema["corners"]
            )
        ),
    )
)

FAULT_SCHEMA = Schema(
    And(
        {
            Literal(
                "type",
                description="The type of the source geometry (Point, Plane, or Fault)",
            ): "fault",
            Literal(
                "corners",
                description="The corners of the plane (shape 4 x n x 3: lat, lon, depth)",
            ): And(
                Use(_corners_to_array),
                _has_non_negative_depth,
                Use(
                    (lambda corners: corners.reshape((-1, 4, 3))),
                    error="Corners cannot be reshaped to (n x 4 x 3).",
                ),
            ),
        },
        Use(
            lambda schema: functools.partial(
                sources.Fault.from_corners, schema["corners"]
            )
        ),
    )
)


def _crs_key(section: str) -> Optional:
    """The optional `crs` key of a section with projected geometry."""
    return Optional(
        Literal(
            "crs",
            description=f"The projected CRS, in metres, the {section} are projected"
            " into: an authority code such as EPSG:2193 (NZTM2000, the default), or"
            " WKT. Positions in the section stay in latitude and longitude.",
        ),
        # Defaults are not validated, so this is the parsed CRS.
        default=realisation_crs.DEFAULT_CRS,
    )


CRS_SCHEMA = And(str, Use(realisation_crs.parse_crs))
"""A CRS as a section stores it, read with `workflow.crs.parse_crs`."""

SOURCE_SCHEMA = Schema(
    And(
        {
            _crs_key("sources"): CRS_SCHEMA,
            "source_geometries": {str: Or(POINT_SCHEMA, PLANE_SCHEMA, FAULT_SCHEMA)},
        },
        # Each source validated to a builder; build it in the section's CRS.
        Use(
            lambda section: {
                "crs": section["crs"],
                "source_geometries": {
                    name: build(crs=section["crs"])
                    for name, build in section["source_geometries"].items()
                },
            }
        ),
    )
)


def _with_segments(section: Schema, table: dict | None = None) -> Schema:
    """A section's schema with optional `segments`: each source's own `table` by name.

    The table is the section's with every key optional when not given.
    """
    return Schema(
        section.schema
        | {
            Optional(
                Literal(
                    "segments",
                    description="Each source's own values, by source name, over the section's",
                )
            ): {str: _partial(section.schema) if table is None else table}
        }
    )


def _partial(table: dict) -> dict:
    """A section's table with every key optional, its nested tables' too."""
    return {
        Optional(key): _partial(value) if isinstance(value, dict) else value
        for key, value in table.items()
    }


POINT_SOURCE_PARAMS_SCHEMA = Schema(
    And(
        {
            Literal(
                "stype", description="Slip time function for generic_slip2srf"
            ): Use(Stype),
            Literal("risetime", description="Rise time for generic_slip2srf"): And(
                NUMBER, _is_positive
            ),
            Literal(
                "risetimefac", description="Rise time factor for generic_slip2srf"
            ): And(NUMBER, _is_positive),
            Literal(
                "risetimedep",
                description="Rise time depth dependency for generic_slip2srf",
            ): And(NUMBER, _is_non_negative),
            Literal("inittime", description="Initial time for generic_slip2srf"): And(
                NUMBER, _is_non_negative
            ),
        },
        Use(PointSourceParams.from_dict),
    )
)

RUPTURE_VELOCITY_SCHEMA = _with_segments(
    Schema(
        {
            Literal(
                "rvfrac", description="Rupture velocity factor (rupture : Vs)"
            ): And(NUMBER, _is_positive),
            Literal(
                "rvfrac_shal", description="Rupture velocity at shallow depths"
            ): And(NUMBER, _is_positive),
            Literal("rvfrac_deep", description="Rupture velocity at depth"): And(
                NUMBER, _is_positive
            ),
            Literal(
                "rvfrac_slip_sig",
                description="Rupture velocity fraction slip sigma (null = disabled).",
            ): Or(And(NUMBER, _is_non_negative), None),
            Literal(
                "shallow_depth",
                description="Shallow transition depth.",
            ): And(NUMBER, _is_positive),
            Literal(
                "shallow_transition_range",
                description="Shallow transition depth transition range.",
            ): And(NUMBER, _is_positive),
            Literal(
                "deep_depth",
                description="Deep transition depth.",
            ): And(NUMBER, _is_positive),
            Literal(
                "deep_transition_range",
                description="Deep transition depth transition range.",
            ): And(NUMBER, _is_positive),
        }
    )
)

SRF_SCHEMA = Schema(
    {
        Literal(
            "resolution", description="The resolution of the SRF discretisation."
        ): And(NUMBER, _is_positive),
        Literal("dt", description="SRF temporal resolution (timestep)."): And(
            NUMBER, _is_positive
        ),
        Optional(
            Literal(
                "point_source_params",
                description="Parameters for point source approximation, if applicable",
            ),
            default=None,
        ): Or(None, POINT_SOURCE_PARAMS_SCHEMA),
        Literal(
            "side_taper",
            description="Fraction of along-strike length used to taper slip to zero at the lateral fault edges",
        ): And(NUMBER, _is_proportion),
        Literal(
            "bot_taper",
            description="Fraction of down-dip width used to taper slip to zero at the bottom edge.",
        ): And(NUMBER, _is_proportion),
        Literal(
            "top_taper",
            description="Fraction of down-dip width used to taper slip to zero at the top (shallow)",
        ): And(NUMBER, _is_proportion),
        Literal(
            "alpha_rough",
            description="Scalar indicating fault roughness (0 = disabled)",
        ): And(NUMBER, _is_proportion),
        Literal(
            "gwid",
            description="Width of per-segment delay zone, see rvfac_seg",
        ): [And(NUMBER, _is_positive)],
        Literal(
            "rvfac_seg",
            description="Per-segment delays for boundaries of segments",
        ): [And(NUMBER, _is_proportion)],
        Literal(
            "seg_delay",
            description="If true, enable per segment delays",
        ): bool,
        Literal(
            "ymag_exponent",
            description="Sets correlation widths according to custom relation: clen_d = exp(bigM*(ymag_exponent*mag - ky_corner));",
        ): Or(NUMBER, None),
        Literal(
            "xmag_exponent",
            description="Sets correlation lengths according to custom relation: clen_s = exp(bigM*(xmag_exponent*mag - kx_corner))",
        ): Or(NUMBER, None),
        Literal(
            "kx_corner",
            description="Note: variable depends on kmodel. Corner wavenumber for along-strike correlation lengths.",
        ): Or(NUMBER, None),
        Literal(
            "ky_corner",
            description="Note: variable depends on kmodel. Corner wavenumber for down-dip correlation lengths.",
        ): Or(NUMBER, None),
        Literal(
            "slip_sigma",
            description="Target SRF slip CoV",
        ): And(NUMBER, _is_non_negative),
        Literal(
            "risetime_coef",
            description="Constant used to scale the average slip rise time with seismic moment.",
        ): And(NUMBER, _is_positive),
        # Rise time and source time function values
        Literal(
            "beta_asp",
            description="Minimum value of $\\beta$ applied to asperity patches. This functionality is not used (as asp_mask = 0).",
        ): And(NUMBER, _is_positive),
        Literal(
            "beta_deep",
            description="Fraction of the rise time used in the computation of the slip-rate function used for deep subfaults. Default value according to Eq. 5 in Graves and Pitarka (2022).",
        ): And(NUMBER, _is_positive),
        Literal(
            "beta_mid",
            description="Fraction of the rise time used in the computation of the slip-rate function for mid-crust depths. Default value according to Eq. 5 in Graves and Pitarka (2022).",
        ): And(NUMBER, _is_positive),
        Literal(
            "beta_mid_depth",
            description="Center depth of the mid-to-deep transition zone (km). Default value according to Eq. 5 in Graves and Pitarka (2022).",
        ): And(NUMBER, _is_positive),
        Literal(
            "beta_mid_depth_range",
            description="Half-width of the mid-to-deep transition zone (km).",
        ): And(NUMBER, _is_positive),
        Literal(
            "beta_shal",
            description="Fraction of the rise time used in the computation of the slip-rate function for shallow subfaults. Default value according to Eq. 5 in Graves and Pitarka (2022).",
        ): And(NUMBER, _is_positive),
        Literal(
            "beta_shal_depth",
            description="Center depth of the shallow transition zone (km).",
        ): And(NUMBER, _is_positive),
        Literal(
            "beta_shal_depth_range",
            description="Half-width of the shallow transition zone (km).",
        ): And(NUMBER, _is_positive),
        Literal(
            "beta_subevt",
            description="Minimum value of $\\beta$ enforced on subevent patches. This functionality is not used (as subevt_mask = 0).",
        ): And(NUMBER, _is_positive),
        Literal(
            "deep_risetimedep",
            description="Sets the midpoint for the deep rise time adjustment zone.",
        ): And(NUMBER, _is_positive),
        Literal(
            "deep_risetimedep_range",
            description="Sets the range for the deep rise time adjustment zone.",
        ): And(NUMBER, _is_positive),
        Literal(
            "deep_risetimefac",
            description="Risetime adjustment factor",
        ): And(NUMBER, _is_positive),
        Literal(
            "risetimedep",
            description="Center depth of the shallow transition zone (km) used for local rise time",
        ): And(NUMBER, _is_positive),
        Literal(
            "risetimedep_range",
            description="Half-width of the shallow transition zone (km) used for local rise time",
        ): And(NUMBER, _is_positive),
        Literal(
            "risetimefac",
            description="Depth-dependent scaling factor applied to the local rise time for shallow and deep depths. Value consistent with GP10 Eq. 7.",
        ): And(NUMBER, _is_positive),
        Literal(
            "rt_rand",
            description="Scales perturbation of risetimes so they are not 1:1 correlated with slip. ln(sigma)=rt_rand*trise",
        ): And(NUMBER, _is_non_negative),
        Literal(
            "rt_scalefac",
            description="A value of 1 implies that local rise time is scaled with sqrt(slip), consistent with GP10 Eq.7.",
        ): And(NUMBER, _is_positive),
        Literal(
            "stype",
            description="Slip function type",
        ): Or(Use(Stype), None),
        # Hybrid Correlation Length (hyb_corlen) Parameters
        Literal(
            "hyb_corlen_deep_wt_end",
            description="Parameter setting the weighting in the hybrid slip approach",
        ): NUMBER,
        Literal(
            "hyb_corlen_deep_wt_start",
            description="Parameter setting the weighting in the hybrid slip approach",
        ): NUMBER,
        Literal(
            "hyb_corlen_dep",
            description="Center depth of the shallow-to-deep transition zone (km) used for the hybrid slip model",
        ): And(NUMBER, _is_positive),
        Literal(
            "hyb_corlen_dep_range",
            description="Half-width of the shallow-to-deep transition zone (km) used for the hybrid slip model",
        ): And(NUMBER, _is_positive),
        Literal(
            "hyb_corlen_fac",
            description="When using the Mai and Beroza (2022) model for both the shallow and deep regions in the hybrid slip approach, hyb_corlen_fac is the multiplicative factor used for adjusting the correlation length in the shallow region",
        ): And(NUMBER, _is_positive),
        Literal(
            "hyb_corlen_flag",
            description="If enabled, incorporate hybrid correlation lengths, using two different correlation models for shallow and deep regions.",
        ): bool,
        Literal(
            "hyb_corlen_kmodel",
            description="Model selected for the shallow region in the hybrid slip approach. Default=5 is the Suzuki (2022) model.",
        ): Use(KModel),
        Literal(
            "hyb_corlen_shal_wt_end",
            description="Parameter setting the weighting in the hybrid slip approach",
        ): NUMBER,
        Literal(
            "hyb_corlen_shal_wt_start",
            description="Parameter setting the weighting in the hybrid slip approach",
        ): NUMBER,
        Literal(
            "hyb_corlen_side_taper",
            description="Side taper of hybrid correlation structure.",
        ): And(NUMBER, _is_non_negative),
        # Rupture Velocity & Fault Dimensions
        Literal(
            "fdrup_scale_slip",
            description="Scale rslow with slip prior to computing FD times",
        ): bool,
        Literal(
            "fdrup_time",
            description="Calculate rupture initiation times with wavefront propagation",
        ): bool,
        Literal(
            "rupture_delay",
            description="Scalar delay to all rupture initiation times (s)",
        ): And(NUMBER, _is_non_negative),
        Literal(
            "rvfmax",
            description="Upper bound on how much faster rupture velocity can be than the average rupture velocity. Rupture velocity is adjusted to be faster in regions of high slip.",
        ): And(NUMBER, _is_positive),
        Literal(
            "rvfmin",
            description="Lower bound on how much faster rupture velocity can be than the average rupture velocity. Rupture velocity is adjusted to be faster in regions of high slip.",
        ): And(NUMBER, _is_positive),
        # Tapering & Slip Level Adjustments
        Literal(
            "truncate_zero_slip",
            description="If true, truncates negative slip. This can skew the spectral distribution of slip but removes non-physical values.",
        ): bool,
        Literal(
            "slip_water_level",
            description="Minimum background slip level given as a percentage of the average slip amount (basically fills-in very low/zero slip patches with long rise time low slip.",
        ): Or(NUMBER, None),
        Literal(
            "rake_sigma",
            description="Target rake std deviation (absolute value, degrees)",
        ): And(NUMBER, _is_positive),
        Literal(
            "fractal_rake",
            description="If enabled, uses a von Karman filter for rake (producing self-similar fractal rake).",
        ): bool,
        # Time Shift Factors (tsfac)
        Literal(
            "tsfac1_scor",
            description="Allow specification of correlation levels between slip and rupture time. Correlation can be between 0 (uncorrelated) and 1.0 (1:1 correlation).",
        ): NUMBER,
        Literal(
            "tsfac1_sigma",
            description="Adjusts stddev of risetime perturbations given by gaussian random numbers (via tsfac1_r array) with zero mean and sigma set to tsfac1_sigma*tsfac.",
        ): And(NUMBER, _is_positive),
        Literal(
            "tsfac2_lambda_max",
            description="Maximum wavelength considered when band-pass filtering the wavenumber spectra associated with the fault roughness model, as explained in GP16. Value in km. (Not used as alpha_rough=0)",
        ): NUMBER,
        Literal(
            "tsfac2_lambda_min",
            description="Minimum wavelength considered when band-pass filtering the wavenumber spectra associated with the fault roughness model, as explained in GP16. Value in km. (Not used as alpha_rough=0)",
        ): Or(NUMBER, None),
        Literal(
            "tsfac2_scor",
            description="Allow specification of correlation levels between roughness and rupture time. Correlation can be between 0 (uncorrelated) and 1.0 (1:1 correlation). (Not used as alpha_rough=0)",
        ): NUMBER,
        Literal(
            "tsfac2_sigma",
            description="The standard deviation of the rupture time perturbations due to roughness.",
        ): And(NUMBER, _is_positive),
        Literal(
            "tsfac_bzero",
            description="Offset constant value used when scaling the rupture time perturbation with seismic moment",
        ): NUMBER,
        Literal(
            "tsfac_coef",
            description="Coefficient equal to 1.1 given in Eq. A2 from GP16 used to scale rupture time perturbation with seismic moment. Not used anymore in the code, as now this scaling is performed with tsfac_bzero and tsfac_slop",
        ): NUMBER,
        Literal(
            "tsfac_main",
            description="Depends on tsfac_bzero, tsfac_slope and moment",
        ): Or(NUMBER, None),
        Literal(
            "tsfac_slope",
            description="Coefficient used to scale rupture time perturbation with seismic moment, similar to Eq A2 from GP16 but now adding an offset value of tsfac_bzero",
        ): NUMBER,
        # Kinematic Models & Corner Frequencies
        Literal(
            "circular_average",
            description="if set, correlation lengths are equal in both directions. only used if KModel is Mai or Sommerville.",
        ): bool,
        Literal(
            "kmodel",
            description="Correlation lengths relationship. Defaults to Mai 2002.",
        ): Use(KModel),
        Literal(
            "kord",
            description="The von Karman filter order. I believe this determines the rolloff from the correlation lengths",
        ): And(int, _is_positive),
        Literal(
            "magC",
            description="magnitude clamping for down-dip correlation lengths. only used if the KModel is Suzuki (5).",
        ): NUMBER,
        Literal(
            "mag_area_Acoef",
            description="the 'A' in M = A + B log10(area). only used if use_median_mag is true",
        ): Or(NUMBER, None),
        Literal(
            "mag_area_Bcoef",
            description="the 'B' in M = A + B log10(area). only used if use_median_mag is true",
        ): Or(NUMBER, None),
        Literal(
            "mai_wt",
            description="The weighting for Mai correlation model. Only used if KModel is set to hybrid Mai-Sommerville",
        ): And(NUMBER, _is_proportion),
        Literal(
            "modified_corners",
            description="another correlation model of unknown origin. overrides the value of KModel",
        ): bool,
        Literal(
            "somerville_wt",
            description="Parameter only used if kmodel is set as MAI_SOMERVILLE_HYBRID_FLAG, which is not the default value. weight of the Sommerville model in the hybrid Sommerville and Mai correlation model",
        ): And(NUMBER, _is_proportion),
        Literal(
            "stretch_kcorner",
            description="Appears to be unused, purpose unknown",
        ): bool,
        Literal(
            "use_gaus",
            description="Unused",
        ): bool,
        Literal(
            "use_median_mag",
            description="If true set the magnitude of the rupture according to area",
        ): bool,
        # Roughness & Wavelength Limits
        Literal(
            "lambda_max",
            description="Maximum wavelength for slip correlation (null = no limit).",
        ): Or(NUMBER, None),
        Literal(
            "lambda_min",
            description="Minimum wavelength for slip correlation (null = no limit).",
        ): Or(NUMBER, None),
        Literal(
            "wavelength_max",
            description="Maximum wavelength considered when band-pass filtering the rake spectral distribution (only if fractal_rake=0). It is also used to bandpass filter the initial risetime, and rupture time (perturbations) in the spectral domain. When it is not set, it gets a value 80% of the Nyquist frequency, 2 * sqrt(dx * dy) / 0.8. Hardcoded, will be overridden if set.",
        ): Or(NUMBER, None),
        Literal(
            "wavelength_min",
            description="Minimum wavelength considered when band-pass filtering the rake spectral distribution (only if fractal_rake=0). It is also used to bandpass filter the initial risetime, and rupture time (perturbations) in the spectral domain. When it is not set, it gets a value 80% of the Nyquist frequency, 2 * sqrt(dx * dy) / 0.8.",
        ): Or(NUMBER, None),
        # Miscellaneous Slip/Rupture/Rake Vars
        Literal(
            "asp_taper_fac",
            description="Size (proportion) of the asperity patch taper width.",
        ): And(NUMBER, _is_non_negative),
        Literal(
            "extend_fac",
            description="geometric scaling variable used during multi-segment fault simulations to adjust how spatial wavenumber spectra are evaluated. It scales individual segment dimensions up to the full aggregate dimensions of the parent multi-segment fault system, ensuring long-wavelength features are not artificially truncated.",
        ): Or(NUMBER, None),
        Literal(
            "flen_max",
            description="Seems to be a maximum along-strike length to generate SRF output",
        ): Or(NUMBER, None),
        Literal(
            "fwid_max",
            description="Seems to be a maximum down-dip width to generate SRF output",
        ): Or(NUMBER, None),
        Literal(
            "moment_fraction",
            description="Scales seismic moment by fraction given",
        ): Or(NUMBER, None),
        Literal(
            "perturb_subfault_location",
            description="Shift subfault location according to roughness (in addition to perturbing strike and dip). Only used if alpha_rough > 0",
        ): bool,
        Literal(
            "rand_rake_degs",
            description="Appears to be unused in code, purpose unknown",
        ): And(NUMBER, _is_non_negative),
        Literal(
            "rtime1_depth",
            description="This value sets the midpoint of the transition range for risetime-slip scaling. For depths above rtime_depth - rtime1_depth_range, risetime is directly proportional to slip. For depths below rtime_depth + rtime1_depth_range, risetime is correlated with slip + stochastic perturbations. The default value is set to beta_shal_depth.",
        ): Or(And(NUMBER, _is_positive), None),
        Literal(
            "rtime1_depth_range",
            description="The default value is set to beta_shal_depth_range. See rtime1_depth for a description.",
        ): Or(And(NUMBER, _is_positive), None),
        Literal(
            "rtime1_scor",
            description="Correlation coefficient between slip and rise time. set between 0 (uncorrelated) and 1 (perfectly correlated)",
        ): NUMBER,
        Literal(
            "rtime1_sigma",
            description="The coefficient of variation of the risetime distribution. The default value is  slip_sigma.",
        ): Or(And(NUMBER, _is_positive), None),
        Literal(
            "rtime2_scor",
            description="Correlation coefficient for additional perturbation of rise time with roughness.",
        ): NUMBER,
        Literal(
            "rtime2slip_exp",
            description="Adjusts the power for the correlation between rise time and slip. Rise time is correlated with slip^p, defaulting to sqrt(slip).",
        ): NUMBER,
        Literal(
            "rtime_rand",
            description="If true, correlate rise time with roughness",
        ): Or(NUMBER, None),
        Literal(
            "set_rake",
            description="If set, fix rake at every location",
        ): Or(NUMBER, None),
        Literal(
            "svr_wt",
            description="Unclear to me (Jake) anyway what this does. this and a couple of other variable set rt_scalefac but so far as I can tell that variable is unused. to review further.",
        ): And(NUMBER, _is_non_negative),
        Literal(
            "target_savg",
            description="Target slip average",
        ): Or(NUMBER, None),
        Literal(
            "use_Mw",
            description="If true, use Hanks and Kanamori (1979) Eq 4 for magnitude ('Mw'). Otherwise use Eq 7 ('M').",
        ): bool,
        # Aseismic & Segment Settings
        Literal(
            "aseis_flag",
            description="If true, enable aseismogenic creep adjustments.",
        ): bool,
        Literal(
            "aseis_smooth",
            description="If true, smooth aseismogenic factors with an averaging kernel of width 3.",
        ): bool,
        Literal(
            "aseis_dep",
            description="Terminal depth for aseismic scaling region. slip above this depth is scaled down linearly, according to asei_fac. Below this depth no adjust occurs.",
        ): And(NUMBER, _is_positive),
        Literal(
            "aseis_fac",
            description="Global setting for aseismic slip adjustment. Can be per subfault if read_aseis is set. only used if aseis_flag is true",
        ): Or(NUMBER, None),
        Literal(
            "xshift",
            description="Shift phase of slip field",
        ): NUMBER,
        Literal(
            "yshift",
            description="Shift phase of slip field",
        ): NUMBER,
        # IO settings
        Literal(
            "read_erf",
            description="If true, read an ERF file.",
        ): bool,
        Literal(
            "read_gsf",
            description="If set, read a geometry input definition",
        ): bool,
        Literal(
            "srf_version",
            description="Version of SRF to output (1.0 = basic, 2.0 = rho and Vs, 3.0 = Vp, rho, Vs and optional moment tensor)",
        ): str,
        Literal(
            "write_gsf",
            description="Output geometry definition",
        ): bool,
        Literal(
            "write_srf",
            description="Output SRF",
        ): bool,
        Literal(
            "dump_last_seed",
            description="If true, write the final state of the SRF random seed generator to seedfile",
        ): bool,
        Literal(
            "print_command",
            description="If set, output SRF command to file",
        ): bool,
        Literal(
            "print_seed",
            description="If set, output SRF seed to file",
        ): bool,
    }
)

DOMAIN_SCHEMA = Schema(
    And(
        {
            _crs_key("domain corners"): CRS_SCHEMA,
            # A function of the section's CRS, like the sources.
            Literal("domain", description="The corners of the simulation domain."): And(
                LAT_LON_SCHEMA,
                Use(
                    lambda corners: functools.partial(
                        BoundingBox.from_wgs84_coordinates, corners
                    )
                ),
            ),
            Literal("depth", description="The depth of the model (in km)"): And(
                NUMBER, _is_positive
            ),
            Literal(
                "duration", description="The duration of the simulation (in seconds)"
            ): And(NUMBER, _is_positive),
        },
        Use(
            lambda section: (
                {key: value for key, value in section.items() if key != "crs"}
                | {"domain": section["domain"](crs=section["crs"])}
            )
        ),
    )
)

RAKE_SCHEMA = Schema(
    {
        Literal("rakes", description="The fault rakes"): {
            str: And(NUMBER, _is_valid_degrees)
        },
    }
)

MAGNITUDE_SCHEMA = Schema(
    {
        Literal(
            "magnitudes",
            description="The total moment magnitude for the rupture on this fault",
        ): {str: And(NUMBER, _is_plausible_magnitude)},
    }
)


RUPTURE_PROPAGATION_SCHEMA = Schema(
    {
        Literal(
            "hypocentre",
            description="The hypocentre coordinates (or initial rupture point if not the initial fault)",
        ): FAULT_LOCAL_COORDINATES_SCHEMA,
        Literal("jump_points", description="The jump points for the rupture"): Or(
            {
                str: And(
                    {
                        "from_point": FAULT_LOCAL_COORDINATES_SCHEMA,
                        "to_point": FAULT_LOCAL_COORDINATES_SCHEMA,
                    },
                    Use(lambda pts: rupture_propagation.JumpPair(**pts)),
                )
            },
            {},
        ),
        Literal("rupture_causality_tree", description="The fault propagation tree"): {
            str: Or(str, None)
        },
    }
)

VELOCITY_MODEL_SCHEMA = Schema(
    {
        Literal(
            "min_vs",
            description="The minimum velocity (km/s) produced in the velocity model.",
        ): And(NUMBER, _is_positive),
        Literal("version", "Velocity model version"): str,
        Literal("topo_type", "Velocity model topology type"): str,
        Literal("ds_multiplier", "Velocity model ds multiplier"): And(
            NUMBER, _is_positive
        ),
        Literal("vs30", "VS30 value"): And(NUMBER, _is_positive),
        Literal("s_wave_velocity", "S-wave velocity"): And(NUMBER, _is_positive),
        Literal("rrup_interpolants", "RRup interpolants to estimate domain size"): And(
            [[And(NUMBER, _is_positive)]], Use(np.array)
        ),
        Literal("fault_buffer", "Buffer width (km) around sources in rupture."): And(
            NUMBER, _is_positive
        ),
    }
)


def _build_layer(config: dict) -> "LayerConfig":
    """Build a layer from a config dictionary"""

    # NOTE: This method exists because the LayerConfig import is relatively
    # expensive. This is because of the plugin based system nzcvm uses for layer
    # configs and mashumaro compiling all the serialisation logic. We import
    # lazily here to only pay for the cost of the import when we actually need
    # it. Review this once Python 3.15 drops with lazy imports.
    from nzcvm.config.layers import LayerConfig

    # nzcvm derives some layer fields from the layer type (`provides` and
    # `requires`: the coordinates a layer supplies to, or needs from, earlier
    # layers), and since 2026.10.1 rejects them as input. Realisations written
    # before then carry them, so drop them rather than fail to read those.
    derived = {
        field.name for field in dataclasses.fields(LayerConfig) if not field.init
    }
    return LayerConfig.from_dict(
        {key: value for key, value in config.items() if key not in derived}
    )


def _build_decay(config: dict) -> "Decay":
    """Build a terrain decay from a config dictionary."""
    # Imported lazily, like `LayerConfig` in `_build_layer`.
    from nzcvm.config.grids.terrain import Decay

    return Decay.from_dict(config)


NZCVM_SCHEMA = Schema(
    {
        Literal("layers"): [Use(_build_layer)],
        Literal("chunks"): Or({}, {Use(Coordinate): int}),
        Literal("surface"): Use(Path),
        Literal(
            "decay",
            description=(
                "The SW4 grid's terrain decay. null runs SW4 with topography;"
                " any decay runs it without, on the flat nominal model."
            ),
        ): Or(None, Use(_build_decay)),
    }
)
SEED_SCHEMA = Schema(
    {
        Literal("genslip_seed", description="The random seed passed to genslip."): int,
        Literal(
            "nshm_to_realisation_seed",
            description="The random seed passed for NSHM -> realisation.",
        ): int,
        Literal(
            "srfgen_seed",
            description="A second random seed for genslip, used for specific purposes in the generation process.",
        ): int,
        Literal(
            "rupture_propagation_seed", description="Seed for rupture propagation"
        ): int,
        Literal("hf_seed", description="HF seed."): And(int, _is_non_negative),
    }
)

VELOCITY_MODEL_1D_SCHEMA = Schema(
    {
        Literal("model", description="The 1D velocity model"): And(
            [
                {
                    "thickness": And(NUMBER, _is_positive),
                    "Vp": And(NUMBER, _is_positive),
                    "Vs": And(NUMBER, _is_positive),
                    "rho": And(NUMBER, _is_positive),
                    "Qp": And(NUMBER, _is_positive),
                    "Qs": And(NUMBER, _is_positive),
                }
            ],
            Use(pd.DataFrame),
        )
    }
)

HF_VELOCITY_MODEL_1D_SCHEMA = Schema(
    {
        **VELOCITY_MODEL_1D_SCHEMA.schema,
        Optional(
            Literal(
                "vs_moho",
                description="Shear velocity at which to truncate the model at the Moho (km/s)",
            ),
            default=999.9,
        ): And(NUMBER, _is_positive),
    }
)

REALISATION_METADATA_SCHEMA = Schema(
    {
        Literal("name", description="The name of the realisation"): str,
        Literal("version", description="The version of the realisation format"): Or(
            "1"
        ),
        Optional(
            Literal(
                "region",
                description="The region of the realisation, a region_geo key such as nz (New Zealand, the default). Its land mask bounds the domain and its back-arc polygon locates back-arc stations.",
            ),
            default=realisation_region.DEFAULT_REGION,
        ): And(
            str,
            lambda region: region and region == region.lower(),
            error="region must be a lowercase region_geo key, such as nz",
        ),
        Optional(
            Literal(
                "tag",
                description="Metadata tag for the realisation used to specify the origin or category of the realisation (e.g. NSHM, GCMT or custom).",
            )
        ): Or(str, None),
        Literal(
            "defaults_version", description="Simulation default parameters version."
        ): And(str, Use(DefaultsVersion)),
        Optional(
            Literal(
                "event_time",
                description="The event origin time, as a timezone-aware ISO 8601 timestamp. When set, waveform time axes are timestamps rather than seconds from the origin.",
            )
        ): Or(
            None,
            And(
                str,
                Use(datetime.datetime.fromisoformat),
                lambda event_time: event_time.tzinfo is not None,
                error="event_time must be an ISO 8601 timestamp with a UTC offset",
            ),
        ),
    }
)

_RUPTURE_GENERATOR_TABLE = {str: object}
"""One of the rupture generator's own tables, which its decoder checks key by key."""

JUMP_REACHES = ("sampled", "reference")
"""The jump model's reaches: the generator's `[propagation.model]` `reach`."""

RUPTURE_PROPAGATIONS = ("predetermined", "sampled", "likeliest")
"""Where the rupture's tree comes from: the generator's `[propagation]` `type`."""

RUPTURE_GENERATION_SCHEMA = _with_segments(
    Schema(
        {
            Literal(
                "spacing_km",
                description="Subfault size (km). Not the simulation grid spacing.",
            ): And(NUMBER, _is_positive),
            Literal(
                "slip", description="The slip field ([slip])"
            ): _RUPTURE_GENERATOR_TABLE,
            Literal("rise", description="Rise time ([rise])"): _RUPTURE_GENERATOR_TABLE,
            Literal("rake", description="Rake ([rake])"): _RUPTURE_GENERATOR_TABLE,
            Literal(
                "perturbation",
                description="Onset displacement off the coherent front ([perturbation])",
            ): _RUPTURE_GENERATOR_TABLE,
            Literal(
                "pulse", description="Slip-rate sampling and shape ([pulse])"
            ): _RUPTURE_GENERATOR_TABLE,
            Literal(
                "jump",
                description="How readily the rupture crosses between faults ([propagation.model])",
            ): {
                Optional(
                    Literal(
                        "reach",
                        description="Draw the widest gap each jump crosses, or take its mean: where each child fault starts no longer depends on the jump's random stream (sampled when absent)",
                    )
                ): Or(*JUMP_REACHES),
                # Optional, so a table that only sets `reach` is still a table.
                Optional(str): object,
            },
            Optional(
                Literal(
                    "propagation",
                    description="Which fault triggers which ([propagation] type): the realisation's causality tree (predetermined), a tree drawn from the jump model with the seed (sampled), or the jump model's likeliest tree",
                ),
                default="predetermined",
            ): Or(*RUPTURE_PROPAGATIONS),
            Optional(
                Literal(
                    "roughness",
                    description="A self-affine rough fault surface ([roughness]): smooth when absent or empty, amplitude_ratio 0.005 is Graves & Pitarka's",
                )
            ): _RUPTURE_GENERATOR_TABLE,
        }
    ),
    # The generator's `[segments.<name>]`, less `speed`, which `rupture_velocity` gives.
    {
        Optional(table): _RUPTURE_GENERATOR_TABLE
        for table in ("slip", "rise", "rake", "perturbation", "roughness")
    },
)

HF_CONFIG_SCHEMA = _with_segments(
    Schema(
        {
            Literal(
                "source",
                description="The earthquake source: radiation strength and rupture speed",
            ): {
                Literal(
                    "stress_drop_bars",
                    description="Brune stress parameter: one value, or a profile interpolated at each subfault's depth",
                ): Or(
                    And(NUMBER, _is_positive),
                    And(
                        {"depth_km": [NUMBER], "values": [And(NUMBER, _is_positive)]},
                        _is_depth_profile,
                    ),
                ),
                Literal(
                    "corner_frequency_constant",
                    description="c0 of Graves & Pitarka eq. 13",
                ): NUMBER,
                Literal(
                    "corner_frequency_alpha",
                    description="c_alpha of the alpha_T adjustment",
                ): NUMBER,
                Literal(
                    "rupture_velocity", description="Depth-dependent rupture taper"
                ): {
                    Literal(
                        "sigma", description="Log-normal scatter on the rupture factor"
                    ): And(NUMBER, _is_non_negative),
                },
            },
            Literal("path", description="Which rays, and how the medium attenuates"): {
                Literal("rayset", description="ray types 1: direct, 2: moho"): [
                    Or(1, 2)
                ],
                Literal(
                    "path_duration_model",
                    description="0: GP2010, 1: WUS, 2: ENA, 11: BT2014, 12: BT2015",
                ): Or(0, 1, 2, 11, 12),
            },
            Literal("site", description="The near-surface"): {
                Literal("fmax_hz", description="High-frequency cutoff"): And(
                    NUMBER, _is_positive
                ),
            },
            Literal("record", description="The shape of the record to produce"): {
                Literal("dt", description="Sample interval (s)"): And(
                    NUMBER, _is_positive
                ),
            },
        }
    )
)


def _stoch_bounds_contain_target(config: dict[str, float | None]) -> bool:
    for axis in ("dx", "dy"):
        target = config[f"stoch_target_{axis}"]
        lower = config[f"stoch_min_{axis}"]
        upper = config[f"stoch_max_{axis}"]
        assert target is not None and lower is not None
        if not lower <= target <= (math.inf if upper is None else upper):
            return False
    return True


STOCH_CONFIG_SCHEMA = Schema(
    And(
        {
            Literal("stoch_target_dx", description="Preferred stoch file dx"): And(
                NUMBER, _is_positive, math.isfinite
            ),
            Literal("stoch_min_dx", description="Smallest allowed stoch file dx"): And(
                NUMBER, _is_non_negative
            ),
            Literal(
                "stoch_max_dx",
                description="Largest allowed stoch file dx, or None for no limit",
            ): Or(None, And(NUMBER, _is_positive, math.isfinite)),
            Literal("stoch_target_dy", description="Preferred stoch file dy"): And(
                NUMBER, _is_positive, math.isfinite
            ),
            Literal("stoch_min_dy", description="Smallest allowed stoch file dy"): And(
                NUMBER, _is_non_negative
            ),
            Literal(
                "stoch_max_dy",
                description="Largest allowed stoch file dy, or None for no limit",
            ): Or(None, And(NUMBER, _is_positive, math.isfinite)),
            Literal(
                "stoch_padding_weight",
                description="Cost of a padded cell, in cells of drift from the target resolution",
            ): And(NUMBER, _is_non_negative, math.isfinite),
        },
        _stoch_bounds_contain_target,
    )
)

EMOD3D_PARAMETERS_SCHEMA = Schema(
    {
        "all_in_one": int,
        "bfilt": int,
        "bforce": int,
        "dampwidth": int,
        "dblcpl": int,
        "dmodfile": str,
        "dtts": int,
        "dump_itinc": int,
        "dxout": int,
        "dxts": int,
        "dyout": int,
        "dyts": int,
        "dzout": int,
        "dzts": int,
        "elas_only": int,
        "enable_output_dump": int,
        "enable_restart": int,
        "ffault": int,
        "fhi": NUMBER,
        "fmax": NUMBER,
        "fmin": NUMBER,
        "freesurf": int,
        "geoproj": int,
        "intmem": int,
        "ix_ts": int,
        "ix_ys": int,
        "ix_zs": int,
        "iy_ts": int,
        "iy_xs": int,
        "iy_zs": int,
        "iz_ts": int,
        "iz_xs": int,
        "iz_ys": int,
        "lonlat_out": int,
        "maxmem": int,
        "model_style": int,
        "nseis": int,
        "order": int,
        "pmodfile": str,
        "pointmt": int,
        "qbndmax": NUMBER,
        "qpfrac": NUMBER,
        "qpqs_factor": NUMBER,
        "qsfrac": NUMBER,
        "read_restart": int,
        "report": int,
        "scale": int,
        "smodfile": str,
        "span": int,
        "stype": str,
        "swap_bytes": int,
        "ts_xy": int,
        "ts_xz": int,
        "ts_yz": int,
        "tzero": NUMBER,
        "vmodel_swapb": int,
        "xseis": int,
        "yseis": int,
        "zseis": int,
        "pertbfile": str,
    }
)

BROADBAND_PARAMETERS_SCHEMA = Schema(
    {
        Literal("flo", description="low/high frequency cutoff"): And(
            NUMBER, _is_non_negative
        ),
        Literal("fmidbot", description="fmidbot for site amplification"): And(
            NUMBER, _is_non_negative
        ),
        Literal("fmin", description="fmin for site amplification"): And(
            NUMBER, _is_non_negative
        ),
        Literal("fhightop", description="fhightop for site amplification"): And(
            NUMBER, _is_non_negative
        ),
        Literal("fmax", description="fmax for site amplification"): And(
            NUMBER, _is_non_negative
        ),
        "site_amp_version": Use(SiteAmpModel),
        Optional(
            Literal(
                "backarc_model",
                description="Back-arc attenuation applied to the HF at stations in the back-arc (none when absent)",
            )
        ): Use(BackarcModel),
    }
)


INTENSITY_MEASURE_CALCUATION_PARAMETERS = Schema(
    {
        Literal("ims", description="Intensity measures to calculate"): [
            And(str, Use(im_calculation.IM))
        ],
        Literal("valid_periods", description="Valid periods to calculate for"): And(
            [And(NUMBER, _is_positive)], Use(np.array)
        ),
        Literal("fas_frequencies", description="Fourier spectrum frequencies"): And(
            [And(NUMBER, _is_positive)], Use(np.array)
        ),
    }
)


GROUND_MOTION_MODELS = [
    name
    for name, value in vars(gm_models).items()
    if isinstance(value, gm_models.Model)
] + ["NSHM2022"]
"""The names of the `gm_models` models and logic trees a realisation can evaluate."""


EMPIRICAL_PARAMETERS = Schema(
    {
        Literal(
            "tect_type",
            description="Tectonic type of the source (a gm_models.constants.TectType)",
        ): And(str, Use(str.upper), Use(TectType)),
        Literal(
            "models",
            description=(
                "Ground motion models or ground motion model logic trees to "
                f"evaluate (any of {', '.join(GROUND_MOTION_MODELS)}). "
                "BA_18 predicts only FAS (0.1-100 Hz, active shallow), and NSHM2022 only pSA"
            ),
        ): [Or(*GROUND_MOTION_MODELS)],
    }
)


LOG_ENTRY_SCHEMA = Schema(
    {
        Literal(
            "utility",
            description="The name of the utility that produced this log entry.",
        ): str,
        Literal("version", description="The version of the utility."): str,
        Literal(
            "timestamp",
            description="The timestamp of when the utility was run.",
        ): str,
        Optional(
            Literal(
                "args",
                description="The arguments the utility was executed with.",
            )
        ): [str],
    }
)

LOG_TRAIL_SCHEMA = Schema(
    {
        Literal(
            "log",
            description="The utilities executed on this realisation.",
        ): [LOG_ENTRY_SCHEMA],
    }
)

RESOLUTION_SCHEMA = Schema(
    {
        Literal("resolution", description="Simulation spatial resolution."): And(
            NUMBER, _is_positive
        )
    }
)

REFINEMENT_SCHEMA = Schema(
    {
        Literal(
            "resolution", description="Vertical mesh resolution in this layer."
        ): And(NUMBER, _is_positive),
        Literal(
            "bottom", description="Bottom depth of this refinement layer (m)."
        ): And(NUMBER, _is_positive),
    }
)

REFINEMENTS_SCHEMA = Schema(
    {
        Literal(
            "refinements",
            description="List of vertical mesh refinements from top to bottom.",
        ): [REFINEMENT_SCHEMA],
        Literal(
            "unbounded_refinement_resolution",
            description="Resolution below the last refinement layer.",
        ): And(NUMBER, _is_positive),
    }
)

SW4_COMMAND_SCHEMA = Schema(
    {
        "name": str,
        # No schema default: SW4Command's default_factory gives each command its own dict.
        Optional("parameters"): {Optional(str): Or(str, int, float, bool, None)},
    }
)

SW4_PARAMETERS_SCHEMA = Schema(
    {
        Literal("verbose", description="Fileio verbosity level."): int,
        Literal("printcycle", description="Output fileio print cycle."): int,
        Literal(
            "nz_min",
            description="Minimum vertical cells in each refinement layer.",
        ): int,
        Literal(
            "commands",
            description="SW4 input file commands (grid, supergrid, attenuation, etc.).",
        ): [SW4_COMMAND_SCHEMA],
    }
)
