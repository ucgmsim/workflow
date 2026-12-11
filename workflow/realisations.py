"""The realisations module defines the schema for the realisation file format.

The configuration schemas are contained in `_REALISATION_SCHEMAS`. The
schemas loosely validates the input data. Input bounds checking is
done directly with the schema. More complicated input checking (for
example, that the rupture propagation defines a tree with one root
node) should be done outside this module. This is to avoid having this
module become an "everything" module.

A realisation has one projected CRS, `RealisationMetadata.crs` (EPSG:2193,
NZTM2000, for New Zealand; see `workflow.crs`). The file keeps every position
in latitude and longitude. The sections with projected geometry, the sources
and the domain, are projected into the CRS when they are read
(`RealisationConfiguration.read_from_realisation` hands it to their
`from_dict`).
"""

import dataclasses
import datetime
import json
import random
import struct
import sys
from abc import ABC
from collections.abc import Iterable, Sequence
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyproj
from nzcvm.coordinates import Coordinate
from schema import Schema

from gm_models.constants import TectType
from IM import im_calculation
from site_calculation.backarc import BackarcModel
from source_modelling import crs as source_crs
from source_modelling import moment, sources
from source_modelling.magnitude_scaling import BoldM
from source_modelling.rupture_propagation import JumpPair
from source_modelling.sources import IsSource
from workflow import crs as realisation_crs
from workflow import defaults, schemas, utils
from workflow.bounding_box import BoundingBox
from workflow.defaults import DefaultsVersion
from workflow.schemas import REALISATION_FORMAT_VERSION

if TYPE_CHECKING:
    from nzcvm.config.grids.terrain import Decay
    from nzcvm.config.layers import LayerConfig


def to_name_coordinate_dictionary(
    coordinate_array: npt.NDArray[np.float64],
    coordinate_names: Sequence[str] = ("latitude", "longitude", "depth"),
) -> dict[str, float] | list[dict[str, float]]:
    """Convert an array of coordinates values into a (list of) dictionaries tagged with coordinate names.

    Parameters
    ----------
    coordinate_array : np.ndarray
        The array of values. Should have shape (k,), (m, k) where k is at most the length of `coordinate_names`.
    coordinate_names : Sequence[str]
        The names of the coordinates. Defaults to ('latitude', 'longitude', 'depth').

    Returns
    -------
    dict[str, float] or list[dict[str, float]]
        Either a dictionary with keys 'latitude', 'longitude', 'depth'
        or a list of dictionaries with the same keys. The single
        dictionary is returned only if the input is one-dimensional.

    Examples
    --------
    >>> to_name_coordinate_dictionary(np.array([1, 0]), coordinate_names=['s', 'd'])
    {'s': 1, 'd': 0}
    >>> to_name_coordinate_dictionary(np.array([0, 0, 1000]))
    {'latitude': 0, 'longitude': 0, 'depth': 1000}
    """
    coordinate_dicts = [
        dict(zip(coordinate_names, coordinate_array.tolist()))
        for coordinate_array in np.atleast_2d(coordinate_array)
    ]

    if len(coordinate_array.shape) == 1:
        return coordinate_dicts[0]

    return coordinate_dicts


class RealisationParseError(Exception):
    """Realisation JSON parse error."""


def _crs_of(realisation_config: dict[str, Any]) -> pyproj.CRS:
    """The CRS of a realisation, from its metadata.

    Parameters
    ----------
    realisation_config : dict[str, Any]
        The whole realisation, as read from its file.

    Returns
    -------
    pyproj.CRS
        `RealisationMetadata.crs`.

    Raises
    ------
    RealisationParseError
        If the realisation has no metadata, or its metadata is from an older
        realisation format without a CRS.
    """
    if RealisationMetadata._config_key not in realisation_config:
        raise RealisationParseError(
            "No metadata in realisation configuration, and the realisation's"
            " CRS is in its metadata"
        )
    return RealisationMetadata.from_dict(
        realisation_config[RealisationMetadata._config_key]
    ).crs


def _require_crs(
    config: type["RealisationConfiguration"], crs: pyproj.CRS | None
) -> pyproj.CRS:
    """Return the CRS a projected section was given, or raise if it was not.

    Parameters
    ----------
    config : type[RealisationConfiguration]
        The section's configuration class.
    crs : pyproj.CRS or None
        The CRS passed to its `from_dict`.

    Returns
    -------
    pyproj.CRS
        `crs`.

    Raises
    ------
    ValueError
        If `crs` is None.
    """
    if crs is None:
        raise ValueError(
            f"The {config._config_key} section is projected in the realisation's"
            " CRS, which was not given."
        )
    return crs


def path_serialiser(obj: Any) -> str:
    """Serialise `Path` values, which `json` does not handle natively.

    Parameters
    ----------
    obj : Any
        The object `json` could not serialise.

    Returns
    -------
    str
        The string form of `obj`.

    Raises
    ------
    TypeError
        If `obj` is not a `Path`.
    """
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


@dataclasses.dataclass
class RealisationConfiguration(ABC):
    """Abstract base class for RealisationConfiguration."""

    _config_key: ClassVar[str]
    """The configuration key to save and load from in the realisation."""
    _schema: ClassVar[Schema]
    """The reference schema to validate against when reading from a realisation."""
    _projected: ClassVar[bool] = False
    """Whether the section holds geometry projected in the realisation's CRS,
    which `read_from_realisation` then passes to `from_dict`."""

    def projected_crs(self) -> pyproj.CRS | None:
        """The CRS the section's geometry is projected in, if it has any.

        Returns
        -------
        pyproj.CRS or None
            The CRS, or None for a section without projected geometry.
        """
        return None

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the object to a dictionary representation.

        Returns
        -------
        dict
            Dictionary representation of the object.
        """
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, config: Any, crs: pyproj.CRS | None = None) -> Self:
        """Load configuration from its dictionary form, validating it against the schema.

        Parameters
        ----------
        config : Any
            The configuration section, as stored in a realisation.
        crs : pyproj.CRS, optional
            The realisation's CRS. Only a section with projected geometry
            (`_projected`) uses it, and needs it.

        Returns
        -------
        RealisationConfiguration
            The validated configuration.
        """
        return cls(**cls._schema.validate(config))

    @classmethod
    def read_from_realisation(cls, realisation_ffp: Path | str) -> Self:
        """Read configuration from a realisation file.

        Parameters
        ----------
        realisation_ffp : Path-like
            The filepath to read from.

        Returns
        -------
        RealisationConfiguration
            The configuration loaded from the realisation filepath. The
            configuration schema is looked up from `cls._config_key`
            and the key within the config is specified
            `cls._schema`.

        Raises
        ------
        RealisationParseError
            If the key in `cls._config_key` is not present in
            the realisation filepath.
        """
        realisation_ffp = Path(realisation_ffp)
        with open(realisation_ffp, "r", encoding="utf-8") as realisation_file_handle:
            realisation_config = json.load(realisation_file_handle)
            if cls._config_key not in realisation_config:
                raise RealisationParseError(
                    f"No {cls._config_key} in realisation configuration"
                )
        section = realisation_config[cls._config_key]
        if cls._projected:
            return cls.from_dict(section, crs=_crs_of(realisation_config))
        return cls.from_dict(section)

    @classmethod
    def read_from_defaults(cls, defaults_version: DefaultsVersion) -> Self:
        """Read default values for this configuration.

        Parameters
        ----------
        defaults_version : DefaultsVersion
            The default parameter version to load with.

        Returns
        -------
        RealisationConfiguration
            The configuration loaded from the defaults. The configuration
            schema is looked up from `cls._config_key` and the key within
            the config is specified `cls._schema`.

        Raises
        ------
        RealisationParseError
            If the key in `cls._config_key` is not present in the scientific
            defaults configuration.
        """
        default_config = defaults.load_defaults(defaults_version)
        if cls._config_key not in default_config:
            raise RealisationParseError(
                f"No {cls._config_key} in defaults configuration"
            )
        return cls.from_dict(default_config[cls._config_key])

    @classmethod
    def read_from_realisation_or_defaults(
        cls, realisation_ffp: Path | str, defaults_version: DefaultsVersion
    ) -> Self:
        """Read configuration from realisation, or read from defaults and write to realisation.

        Parameters
        ----------
        realisation_ffp : Path-like
                    The realisation filepath to read from.
        defaults_version : DefaultsVersion
            The default parameter version to load with.

        Returns
        -------
        RealisationConfiguration
            The configuration loaded from the realisation filepath, or the
            defaults if the realisation does not contain the configuration
            key. The configuration schema is looked up from `cls._config_key`
            and the key within the config is specified `cls._schema`.

        Raises
        ------
        RealisationParseError
            If the key in `cls._config_key` is not present in
            the realisation or scientific defaults configuration.
        """
        realisation_ffp = Path(realisation_ffp)
        try:
            return cls.read_from_realisation(realisation_ffp)
        except (RealisationParseError, FileNotFoundError):
            default_config = cls.read_from_defaults(defaults_version)
            default_config.write_to_realisation(realisation_ffp)
            return default_config

    def write_to_realisation(
        self, realisation_ffp: Path | str, update: bool = True
    ) -> None:
        """Write a configuration to a realisation file.

        The default behaviour will update the realisation and replace just
        the configuration keys specified by `config`. If `update` is set
        to False, then the realisation is completely overwritten and
        populated with only the section pertaining to the config.

        Parameters
        ----------
        realisation_ffp : Path-like
            The realisation filepath to write to.
        update : bool
            If True, then the realisation is updated, rather than
            replaced. Default is True.
        """
        realisation_ffp = Path(realisation_ffp)
        realisation_configuration = {}
        if realisation_ffp.exists() and update:
            with open(
                realisation_ffp, "r", encoding="utf-8"
            ) as realisation_file_handle:
                realisation_configuration = json.load(realisation_file_handle)
        section_crs = self.projected_crs()
        metadata = realisation_configuration.get("metadata")
        if section_crs is not None and isinstance(metadata, dict) and "crs" in metadata:
            # The section is stored in latitude and longitude, and read back in
            # the realisation's CRS: in another CRS it would read back as other
            # shapes.
            stored_crs = realisation_crs.parse_crs(metadata["crs"])
            if section_crs != stored_crs:
                raise ValueError(
                    f"The {self._config_key} section is in"
                    f" {realisation_crs.describe(section_crs)}, but the realisation"
                    f" is in {realisation_crs.describe(stored_crs)}."
                )
        realisation_configuration.update({self._config_key: self.to_dict()})
        with open(realisation_ffp, "w", encoding="utf-8") as realisation_file_handle:
            json.dump(
                realisation_configuration,
                realisation_file_handle,
                indent=4,
                default=path_serialiser,
            )


@dataclasses.dataclass
class PerSourceConfiguration(RealisationConfiguration):
    """A section whose values can differ between the realisation's sources.

    The section's own values hold for every source, except where `segments` gives a
    source a table of its own. The name and the merge are the rupture generator's
    `[segments.<name>]`: each table a segment gives replaces the keys it gives of the
    section's table of the same name, so a value that is itself a table, such as a depth
    profile, is replaced whole.
    """

    segments: dict[str, dict[str, Any]] = dataclasses.field(
        default_factory=dict, kw_only=True
    )
    """Each source's own values, by source name, over the section's."""

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the object to a dictionary representation.

        `segments` is left out when empty, so realisations written before it existed
        read and write unchanged.

        Returns
        -------
        dict
            Dictionary representation of the object.
        """
        config_dict = dataclasses.asdict(self)
        # Last, after the section's own values that it overrides.
        if segments := config_dict.pop("segments"):
            config_dict["segments"] = segments
        return config_dict

    def for_sources(self, names: Iterable[str]) -> dict[str, Self]:
        """Resolve the section's values for each source.

        Parameters
        ----------
        names : Iterable[str]
            The realisation's source names.

        Returns
        -------
        dict[str, Self]
            Each source's values, by name, without segments.

        Raises
        ------
        ValueError
            If a segment names no source in `names`.
        """
        names = list(names)
        unknown = sorted(set(self.segments) - set(names))
        if unknown:
            raise ValueError(f"{self._config_key}.segments: {unknown} are not sources")
        section = self.to_dict()
        section.pop("segments", None)
        return {
            name: self.from_dict(
                section
                | {
                    key: section[key] | table if isinstance(table, dict) else table
                    for key, table in self.segments.get(name, {}).items()
                }
            )
            for name in names
        }


def agreed[C: RealisationConfiguration](configs: dict[str, C]) -> C:
    """The one configuration every source resolves to, for a stage that takes it once.

    Parameters
    ----------
    configs : dict[str, RealisationConfiguration]
        Each source's configuration, by name, as `PerSourceConfiguration.for_sources`
        resolves them.

    Returns
    -------
    RealisationConfiguration
        The configuration every source shares.

    Raises
    ------
    ValueError
        If the sources' configurations differ, naming them and the values they differ
        in.
    """
    first = next(iter(configs.values()))
    tables = {name: config.to_dict() for name, config in configs.items()}
    reference = first.to_dict()
    differing = sorted(
        {
            key
            for table in tables.values()
            for key, value in table.items()
            if value != reference[key]
        }
    )
    if differing:
        values = "; ".join(
            f"{name}: { {key: table[key] for key in differing} }"
            for name, table in tables.items()
        )
        raise ValueError(
            f"The sources' {first._config_key} differ in {differing}, which this stage "
            f"takes once for the whole event. {values}"
        )
    return first


@dataclasses.dataclass
class Resolution(RealisationConfiguration):
    """Configuration for spatial/temporal resolution."""

    _config_key: ClassVar[str] = "resolution"
    _schema: ClassVar[Schema] = schemas.RESOLUTION_SCHEMA

    resolution: float
    """Simulation spatial resolution."""

    @property
    def dt(self) -> float:
        """float: Simulation temporal resolution."""
        return self.resolution / 20


@dataclasses.dataclass
class Seeds(RealisationConfiguration):
    """Configuration block for random seeds."""

    _config_key: ClassVar[str] = "seeds"
    _schema: ClassVar[Schema] = schemas.SEED_SCHEMA

    nshm_to_realisation_seed: int
    """The random seed for NSHM -> realisation."""
    rupture_propagation_seed: int
    """The random seed for rupture propagation."""
    genslip_seed: int
    """The random seed passed to genslip."""
    srfgen_seed: int
    """A second random seed for genslip, used for specific purposes in the generation process."""
    hf_seed: int
    """HF seed."""

    @classmethod
    def read_from_realisation_or_random(cls, realisation_ffp: Path | str) -> Self:
        """Read seeds configuration from a realisation file or generate random seeds if not present.

        This method attempts to read the seeds configuration from the specified
        realisation file. If the configuration is not present or the file is not found,
        it generates a new seeds configuration with random seeds and writes it to the
        realisation file.

        Parameters
        ----------
        realisation_ffp : Path-like
            The realisation filepath to read from.

        Returns
        -------
        Seeds
            The seeds configuration loaded from the realisation filepath, or a new
            configuration with random seeds if the realisation does not contain the
            configuration key.

        Raises
        ------
        schema.SchemaError
            If the realisation contains a seeds configuration that does not
            match the seeds schema.
        """
        try:
            return cls.read_from_realisation(realisation_ffp)
        except (RealisationParseError, FileNotFoundError):
            config = cls.random_seeds()
            config.write_to_realisation(realisation_ffp)
            return config

    @classmethod
    def random_seeds(cls) -> Self:
        """Generate random seeds for the seeds configuration.

        Returns
        -------
        Self
            A new instance of the configuration with random seeds.
        """
        return cls(
            **{
                field.name: random.randint(
                    # The following bounds for a random integer
                    # are based on the maximum machine size
                    # integer with the "i" datatype used in
                    # genslip and HF.
                    # See:
                    # https://stackoverflow.com/questions/13795758/what-is-sys-maxint-in-python-3/13796364#13796364
                    0,
                    2 ** (struct.Struct("i").size * 8 - 1) - 1,
                )
                for field in dataclasses.fields(cls)
            }
        )


@dataclasses.dataclass
class SourceConfig(RealisationConfiguration):
    """Configuration for defining sources."""

    _config_key: ClassVar[str] = "sources"
    _schema: ClassVar[Schema] = schemas.SOURCE_SCHEMA
    _projected: ClassVar[bool] = True

    source_geometries: dict[str, IsSource]
    """Dictionary mapping source names to their definitions, in the realisation's CRS."""

    @classmethod
    def from_dict(cls, config: Any, crs: pyproj.CRS | None = None) -> Self:
        """Load the sources from their dictionary form, in the realisation's CRS.

        Parameters
        ----------
        config : Any
            The configuration section, as stored in a realisation.
        crs : pyproj.CRS
            The realisation's CRS, which the sources are projected into.

        Returns
        -------
        SourceConfig
            The validated sources.
        """
        crs = _require_crs(cls, crs)
        builders = cls._schema.validate(config)["source_geometries"]
        return cls(
            source_geometries={name: build(crs=crs) for name, build in builders.items()}
        )

    def projected_crs(self) -> pyproj.CRS | None:
        """The CRS the sources are projected in.

        Returns
        -------
        pyproj.CRS or None
            The sources' CRS, or None when there are no sources.

        Raises
        ------
        ValueError
            If the sources are in different CRSs.
        """
        if not self.source_geometries:
            return None
        return source_crs.check_same_crs(*self.source_geometries.values())

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the object to a dictionary representation.

        Returns
        -------
        dict
            Dictionary representation of the object.
        """
        config_dict = {}
        for name, geometry in self.source_geometries.items():
            if isinstance(geometry, sources.Point):
                config_dict[name] = {
                    "type": "point",
                    "coordinates": to_name_coordinate_dictionary(geometry.coordinates),
                    "length": geometry.length_m,
                    "width": geometry.width_m,
                    "strike": geometry.strike,
                    "dip": geometry.dip,
                    "dip_dir": geometry.dip_dir,
                }
            elif isinstance(geometry, sources.Plane):
                config_dict[name] = {
                    "type": "plane",
                    "corners": to_name_coordinate_dictionary(geometry.corners),
                }
            elif isinstance(geometry, sources.Fault):
                config_dict[name] = {
                    "type": "fault",
                    "corners": to_name_coordinate_dictionary(geometry.corners),
                }
        return {"source_geometries": config_dict}


@dataclasses.dataclass
class SRFConfig(RealisationConfiguration):
    """Configuration for SRF generation."""

    _config_key: ClassVar[str] = "srf"
    _schema: ClassVar[Schema] = schemas.SRF_SCHEMA

    resolution: float
    """The resolution of the SRF discretisation (different, in general, from the simulation resolution)."""

    dt: float
    """SRF temporal resolution (timestep)."""

    point_source_params: schemas.PointSourceParams | None
    """Parameters for point source approximation, if applicable."""

    alpha_rough: float
    """Scalar indicating fault roughness (0 = disabled)"""

    side_taper: float
    """Fraction of along-strike length used to taper slip to zero at the lateral fault edges"""
    bot_taper: float
    """Fraction of down-dip width used to taper slip to zero at the bottom edge."""
    top_taper: float
    """Fraction of down-dip width used to taper slip to zero at the top (shallow)"""

    gwid: list[float]
    """Width of per-segment delay zone, see rvfac_seg"""
    rvfac_seg: list[float]
    """Per-segment delays for boundaries of segments"""
    seg_delay: bool
    """If true, enable per segment delays"""

    slip_sigma: float
    """Target SRF slip CoV"""

    risetime_coef: float
    """Constant used to scale the average slip rise time with seismic moment."""

    ymag_exponent: float | None
    """Sets correlation widths according to custom relation: clen_d = exp(bigM*(ymag_exponent*mag - ky_corner));"""
    xmag_exponent: float | None
    """Sets correlation lengths according to custom relation: clen_s = exp(bigM*(xmag_exponent*mag - kx_corner))"""
    kx_corner: float | None
    """Note: variable depends on kmodel. Corner wavenumber for along-strike correlation lengths."""
    ky_corner: float | None
    """Note: variable depends on kmodel. Corner wavenumber for down-dip correlation lengths."""

    # Rise time and source time function values
    beta_asp: float
    """Minimum value of β applied to asperity patches. This functionality is not used (as asp_mask = 0)."""
    beta_deep: float
    """Fraction of the rise time used in the computation of the slip-rate function used for deep subfaults. Default value according to Eq. 5 in Graves and Pitarka (2022)."""
    beta_mid: float
    """Fraction of the rise time used in the computation of the slip-rate function for mid-crust depths. Default value according to Eq. 5 in Graves and Pitarka (2022)."""
    beta_mid_depth: float
    """Center depth of the mid-to-deep transition zone (km). Default value according to Eq. 5 in Graves and Pitarka (2022)."""
    beta_mid_depth_range: float
    """Half-width of the mid-to-deep transition zone (km)."""
    beta_shal: float
    """Fraction of the rise time used in the computation of the slip-rate function for shallow subfaults. Default value according to Eq. 5 in Graves and Pitarka (2022)."""
    beta_shal_depth: float
    """Center depth of the shallow transition zone (km)."""
    beta_shal_depth_range: float
    """Half-width of the shallow transition zone (km)."""
    beta_subevt: float
    """Minimum value of β enforced on subevent patches. This functionality is not used (as subevt_mask = 0)."""
    deep_risetimedep: float
    """Sets the midpoint for the deep rise time adjustment zone."""
    deep_risetimedep_range: float
    """Sets the range for the deep rise time adjustment zone."""
    deep_risetimefac: float
    """Risetime adjustment factor"""
    risetimedep: float
    """Center depth of the shallow transition zone (km) used for local rise time"""
    risetimedep_range: float
    """Half-width of the shallow transition zone (km) used for local rise time"""
    risetimefac: float
    """Depth-dependent scaling factor applied to the local rise time for shallow and deep depths. Value consistent with GP10 Eq. 7."""
    rt_rand: float
    """Scales perturbation of risetimes so they are not 1:1 correlated with slip. ln(sigma)=rt_rand*trise"""
    rt_scalefac: float
    """A value of 1 implies that local rise time is scaled with sqrt(slip), consistent with GP10 Eq.7."""
    stype: schemas.Stype | None
    """Slip function type"""

    # Hybrid Correlation Length (hyb_corlen) Parameters
    hyb_corlen_deep_wt_end: float
    """Parameter setting the weighting in the hybrid slip approach"""
    hyb_corlen_deep_wt_start: float
    """Parameter setting the weighting in the hybrid slip approach"""
    hyb_corlen_dep: float
    """Center depth of the shallow-to-deep transition zone (km) used for the hybrid slip model"""
    hyb_corlen_dep_range: float
    """Half-width of the shallow-to-deep transition zone (km) used for the hybrid slip model"""
    hyb_corlen_fac: float
    """When using the Mai and Beroza (2022) model for both the shallow and deep regions in the hybrid slip approach, hyb_corlen_fac is the multiplicative factor used for adjusting the correlation length in the shallow region"""
    hyb_corlen_flag: bool
    """If enabled, incorporate hybrid correlation lengths, using two different correlation models for shallow and deep regions."""
    hyb_corlen_kmodel: schemas.KModel
    """Model selected for the shallow region in the hybrid slip approach. Default=5 is the Suzuki (2022) model."""
    hyb_corlen_shal_wt_end: float
    """Parameter setting the weighting in the hybrid slip approach"""
    hyb_corlen_shal_wt_start: float
    """Parameter setting the weighting in the hybrid slip approach"""
    hyb_corlen_side_taper: float
    """Side taper of hybrid correlation structure."""

    # Rupture Velocity & Fault Dimensions
    fdrup_scale_slip: bool
    """Scale rslow with slip prior to computing FD times"""
    fdrup_time: bool
    """Calculate rupture initiation times with wavefront propagation"""
    rupture_delay: float
    """Scalar delay to all rupture initiation times (s)"""
    rvfmax: float
    """Upper bound on how much faster rupture velocity can be than the average rupture velocity. Rupture velocity is adjusted to be faster in regions of high slip."""
    rvfmin: float
    """Lower bound on how much faster rupture velocity can be than the average rupture velocity. Rupture velocity is adjusted to be faster in regions of high slip."""

    # Tapering & Slip Level Adjustments
    truncate_zero_slip: bool
    """If true, truncates negative slip. This can skew the spectral distribution of slip but removes non-physical values."""
    slip_water_level: float | None
    """Minimum background slip level given as a percentage of the average slip amount (basically fills-in very low/zero slip patches with long rise time, low slip)."""
    rake_sigma: float
    """Target rake std deviation (absolute value, degrees)"""
    fractal_rake: bool
    """If enabled, uses a von Karman filter for rake (producing self-similar fractal rake)."""

    # Time Shift Factors (tsfac)
    tsfac1_scor: float
    """Allow specification of correlation levels between slip and rupture time. Correlation can be between 0 (uncorrelated) and 1.0 (1:1 correlation)."""
    tsfac1_sigma: float
    """Adjusts stddev of risetime perturbations given by gaussian random numbers (via tsfac1_r array) with zero mean and sigma set to tsfac1_sigma*tsfac."""
    tsfac2_lambda_max: float
    """Maximum wavelength considered when band-pass filtering the wavenumber spectra associated with the fault roughness model, as explained in GP16. Value in km. (Not used as alpha_rough=0)"""
    tsfac2_lambda_min: float | None
    """Minimum wavelength considered when band-pass filtering the wavenumber spectra associated with the fault roughness model, as explained in GP16. Value in km. (Not used as alpha_rough=0)"""
    tsfac2_scor: float
    """Allow specification of correlation levels between roughness and rupture time. Correlation can be between 0 (uncorrelated) and 1.0 (1:1 correlation). (Not used as alpha_rough=0)"""
    tsfac2_sigma: float
    """The standard deviation of the rupture time perturbations due to roughness."""
    tsfac_bzero: float
    """Offset constant value used when scaling the rupture time perturbation with seismic moment"""
    tsfac_coef: float
    """Coefficient equal to 1.1 given in Eq. A2 from GP16 used to scale rupture time perturbation with seismic moment. Not used anymore in the code, as now this scaling is performed with tsfac_bzero and tsfac_slope"""
    tsfac_main: float | None
    """Depends on tsfac_bzero, tsfac_slope and moment"""
    tsfac_slope: float
    """Coefficient used to scale rupture time perturbation with seismic moment, similar to Eq A2 from GP16 but now adding an offset value of tsfac_bzero"""

    # Kinematic Models & Corner Frequencies
    circular_average: bool
    """if set, correlation lengths are equal in both directions. only used if KModel is Mai or Sommerville."""
    kmodel: schemas.KModel
    """Correlation lengths relationship. Defaults to Mai 2002"""
    kord: int
    """The von Karman filter order. I believe this determines the rolloff from the correlation lengths"""
    magC: float  # noqa: N815
    """magnitude clamping for down-dip correlation lengths. only used if the KModel is Suzuki (5)."""
    mag_area_Acoef: float | None  # noqa: N815
    """the 'A' in M = A + B log10(area). only used if use_median_mag is true"""
    mag_area_Bcoef: float | None  # noqa: N815
    """the 'B' in M = A + B log10(area). only used if use_median_mag is true"""
    mai_wt: float
    """The weighting for Mai correlation model. Only used if KModel is set to hybrid Mai-Sommerville"""
    modified_corners: bool
    """another correlation model of unknown origin. overrides the value of KModel"""
    somerville_wt: float
    """Parameter only used if kmodel is set as MAI_SOMERVILLE_HYBRID_FLAG, which is not the default value. weight of the Sommerville model in the hybrid Sommerville and Mai correlation model"""
    stretch_kcorner: bool
    """Appears to be unused, purpose unknown"""
    use_gaus: bool
    """Unused"""
    use_median_mag: bool
    """If true set the magnitude of the rupture according to area"""

    # Roughness & Wavelength Limits
    lambda_max: float | None
    """Maximum wavelength for slip correlation (None = no limit)."""
    lambda_min: float | None
    """Minimum wavelength for slip correlation (None = no limit)."""
    wavelength_max: float | None
    """Maximum wavelength considered when band-pass filtering the rake spectral distribution (only if fractal_rake=0). It is also used to bandpass filter the initial risetime, and rupture time (perturbations) in the spectral domain. When it is not set, it gets a value 80% of the Nyquist frequency, 2 * sqrt(dx * dy) / 0.8. Hardcoded, will be overridden if set."""
    wavelength_min: float | None
    """Minimum wavelength considered when band-pass filtering the rake spectral distribution (only if fractal_rake=0). It is also used to bandpass filter the initial risetime, and rupture time (perturbations) in the spectral domain. When it is not set, it gets a value 80% of the Nyquist frequency, 2 * sqrt(dx * dy) / 0.8."""

    # Miscellaneous Slip/Rupture/Rake Vars
    asp_taper_fac: float
    """Size (proportion) of the asperity patch taper width."""
    extend_fac: float | None
    """geometric scaling variable used during multi-segment fault simulations to adjust how spatial wavenumber spectra are evaluated. It scales individual segment dimensions up to the full aggregate dimensions of the parent multi-segment fault system, ensuring long-wavelength features are not artificially truncated."""
    flen_max: float | None
    """Seems to be a maximum along-strike length to generate SRF output"""
    fwid_max: float | None
    """Seems to be a maximum down-dip width to generate SRF output"""
    moment_fraction: float | None
    """Scales seismic moment by fraction given"""
    perturb_subfault_location: bool
    """Shift subfault location according to roughness (in addition to perturbing strike and dip). Only used if alpha_rough > 0"""
    rand_rake_degs: float
    """Appears to be unused in code, purpose unknown"""
    rtime1_depth: float | None
    """This value sets the midpoint of the transition range for risetime-slip scaling. For depths above rtime_depth - rtime1_depth_range, risetime is directly proportional to slip. For depths below rtime_depth + rtime1_depth_range, risetime is correlated with slip + stochastic perturbations. The default value is set to beta_shal_depth."""
    rtime1_depth_range: float | None
    """The default value is set to beta_shal_depth_range. See rtime1_depth for a description."""
    rtime1_scor: float
    """Correlation coefficient between slip and rise time. set between 0 (uncorrelated) and 1 (perfectly correlated)"""
    rtime1_sigma: float | None
    """The coefficient of variation of the risetime distribution. The default value is  slip_sigma."""
    rtime2_scor: float
    """Correlation coefficient for additional perturbation of rise time with roughness."""
    rtime2slip_exp: float
    """Adjusts the power for the correlation between rise time and slip. Rise time is correlated with slip^p, defaulting to sqrt(slip)."""
    rtime_rand: float | None
    """If true, correlate rise time with roughness"""
    set_rake: float | None
    """If set, fix rake at every location"""
    svr_wt: float
    """Unclear to me (Jake) anyway what this does. this and a couple of other variable set rt_scalefac but so far as I can tell that variable is unused. to review further."""
    target_savg: float | None
    """Target slip average"""
    use_Mw: bool  # noqa: N815
    """If true, use Hanks and Kanamori (1979) Eq 4 for magnitude ('Mw'). Otherwise use Eq 7 ('M')."""

    # Aseismic & Segment Settings
    aseis_flag: bool
    """If true, enable aseismogenic creep adjustments."""
    aseis_smooth: bool
    """If true, smooth aseismogenic factors with an averaging kernel of width 3."""
    aseis_dep: float
    """Terminal depth for aseismic scaling region. slip above this depth is scaled down linearly, according to asei_fac. Below this depth no adjust occurs."""
    aseis_fac: float | None
    """Global setting for aseismic slip adjustment. Can be per subfault if read_aseis is set. only used if aseis_flag is true"""
    xshift: float
    """Shift phase of slip field"""
    yshift: float
    """Shift phase of slip field"""

    # IO settings
    read_erf: bool
    """If true, read an ERF file."""
    read_gsf: bool
    """If set, read a geometry input definition"""
    srf_version: str
    """Version of SRF to output (1.0 = basic, 2.0 = rho and Vs, 3.0 = Vp, rho, Vs and optional moment tensor)"""
    write_gsf: bool
    """Output geometry definition"""
    write_srf: bool
    """Output SRF"""
    dump_last_seed: bool
    """If true, write the final state of the SRF random seed generator to seedfile"""
    print_command: bool
    """If set, output SRF command to file"""
    print_seed: bool
    """If set, output SRF seed to file"""

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the object to a dictionary representation.

        Returns
        -------
        dict
            Dictionary representation of the object.
        """
        config_dict = dataclasses.asdict(self)
        if self.point_source_params is not None:
            config_dict["point_source_params"] = dataclasses.asdict(
                self.point_source_params
            )
        return config_dict


@dataclasses.dataclass
class RuptureGenerationConfig(PerSourceConfiguration):
    """Kinematic rupture generation with the `rupture_generator` package.

    The successor to :class:`SRFConfig`, which drives genslip and stays alongside it
    until the genslip path is retired. Its defaults are the `srf` defaults restated in
    the generator's terms, except where they follow genslip v5.6.3 through the
    generator's own defaults: the correlation lengths, slip's being Graves & Pitarka's
    depth-dependent hybrid, and the rise time, whose mean scales with the mean slip. A
    `noise` list in `slip`, `rake` or `perturbation` overrides the lengths.

    **Mirrors `rupture_generator.config.RuptureConfig` table for table**: each group here
    is that file's table of the same name, deserialised by the generator's own strict
    decoder rather than translated. Keep it that way: a translation layer between two
    descriptions of the same physics is the thing that drifts.

    The tables of that file this one does *not* carry are the ones the realisation
    already knows. `geometry`, `hypocentre`, `medium`, `source` (the per-fault
    magnitudes and rakes) and the seed all come from other sections. So does `speed`:
    genslip read the rupture-speed profile from :class:`RuptureVelocity`, which `hf-sim`
    shares. All of them are injected by `generate-rupture`. `[propagation]` is
    split: `propagation` is its `type`, `jump` its `model`, and under `predetermined`
    its `parents` are the realisation's causality tree.

    `segments` is the generator's `[segments.<name>]`, a source's own `slip`, `rise`,
    `rake` and `perturbation` tables, passed through as the rest is. A source's `speed`
    comes from its :class:`RuptureVelocity` instead.
    """

    _config_key: ClassVar[str] = "rupture_generation"
    _schema: ClassVar[Schema] = schemas.RUPTURE_GENERATION_SCHEMA

    spacing_km: float
    """Subfault size (km). Different, in general, from the simulation resolution."""
    slip: dict[str, Any]
    """The slip field. The generator's `[slip]`."""
    rise: dict[str, Any]
    """Rise time. The generator's `[rise]`."""
    rake: dict[str, Any]
    """Rake. The generator's `[rake]`."""
    perturbation: dict[str, Any]
    """Onset displacement off the coherent front. The generator's `[perturbation]`."""
    pulse: dict[str, Any]
    """Slip-rate sampling and shape. The generator's `[pulse]`."""
    jump: dict[str, Any]
    """How readily the rupture crosses between faults. The generator's `[propagation.model]`.

    Its `reach` is `"sampled"` (the generator's default) to draw the widest gap each
    jump crosses, or `"reference"` to take that draw's mean. Under `"reference"`, where
    and when each child fault starts follows from its parent's rupture alone, and not
    from the jump's own random stream.
    """
    propagation: Literal["predetermined", "sampled", "likeliest"] = "predetermined"
    """Which fault triggers which. The generator's `[propagation]` `type`.

    - `"predetermined"`: the realisation's `rupture_propagation.rupture_causality_tree`.
    - `"sampled"`: a tree the generator draws from `jump` with the realisation's seed.
    - `"likeliest"`: `jump`'s maximum-likelihood tree.

    Under `"sampled"` and `"likeliest"` the SRF does not follow the realisation's tree.
    The hypocentre and the fault it is on still come from the realisation, as the root
    of the generator's tree, and every fault still ruptures. A single fault has no tree,
    whatever this says.
    """

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the object to a dictionary representation.

        `propagation` is left out when it is `"predetermined"`, the value a section
        without it reads as, so `migrate` has no key to add to realisations written
        before it existed. So are empty `segments`.

        Returns
        -------
        dict
            Dictionary representation of the object.
        """
        config_dict = super().to_dict()
        if self.propagation == "predetermined":
            del config_dict["propagation"]
        return config_dict


@dataclasses.dataclass
class Rakes(RealisationConfiguration):
    """Configuration for fault rakes."""

    _config_key: ClassVar[str] = "rakes"
    _schema: ClassVar[Schema] = schemas.RAKE_SCHEMA

    rakes: dict[str, float]
    """A map from faults to their rake angles."""

    def as_vectors(self) -> dict[str, npt.NDArray[np.float64]]:
        """Represent each rake angle as a unit vector.

        Rakes are angles, so they cannot be averaged directly (the mean of
        -179 and 179 degrees is 0, not 180). Averaging the unit vectors and
        recovering the angle with `arctan2` avoids this.

        Returns
        -------
        dict
            A map from faults to the unit vector of their rake angle.
        """
        return {
            k: np.array([np.cos(np.radians(r)), np.sin(np.radians(r))])
            for k, r in self.rakes.items()
        }

    def __getitem__(self, key: str) -> float:
        """Get the rake for a fault name.

        Parameters
        ----------
        key : str
            The fault rake to retrieve.

        Returns
        -------
        float
            The rake.
        """
        return self.rakes[key]


@dataclasses.dataclass
class Magnitudes(RealisationConfiguration):
    """Configuration for fault magnitudes."""

    _config_key: ClassVar[str] = "magnitudes"
    _schema: ClassVar[Schema] = schemas.MAGNITUDE_SCHEMA

    magnitudes: dict[str, BoldM]
    """A map from faults to their magnitudes."""

    def __getitem__(self, key: str) -> BoldM:
        """Get the magnitude for a fault name.

        Parameters
        ----------
        key : str
            The fault magnitude to retrieve.

        Returns
        -------
        BoldM
            The magnitude.
        """
        return self.magnitudes[key]

    @property
    def moments(self) -> dict[str, float]:
        """dict: a map from faults to their moment."""
        return {
            k: moment.magnitude_to_moment(mag, bold_m=True)
            for k, mag in self.magnitudes.items()
        }

    def moment_averaged(self, values: dict[str, Any]) -> Any:
        """Average per-fault quantities, weighted by fault moment.

        Parameters
        ----------
        values : dict
            A map from faults to the quantity to average. Every fault in
            this realisation must be present. Values may be scalars or
            arrays, provided they all share the same shape.

        Returns
        -------
        Any
            The moment-weighted average of `values`, with the same shape as
            the individual values.
        """
        keys = list(self.magnitudes)
        moments = self.moments
        return np.average(
            [values[key] for key in keys],
            weights=[moments[key] for key in keys],
            axis=0,
        )

    @property
    def total_moment(self) -> float:
        """float: total moment of realisation"""
        return sum(
            moment.magnitude_to_moment(mag, bold_m=True)
            for mag in self.magnitudes.values()
        )

    @property
    def total_magnitude(self) -> BoldM:
        """BoldM: total magnitude of realisation"""
        return moment.moment_to_magnitude(self.total_moment, bold_m=True)


@dataclasses.dataclass
class RupturePropagationConfig(RealisationConfiguration):
    """Configuration for rupture propagation."""

    _config_key: ClassVar[str] = "rupture_propagation"
    _schema: ClassVar[Schema] = schemas.RUPTURE_PROPAGATION_SCHEMA

    rupture_causality_tree: dict[str, str | None]
    """A dict where the keys are faults and the values the parent fault (i.e. if fault a triggers fault b then rupture_causality_tree[fault b] = fault a)."""
    jump_points: dict[str, JumpPair]
    """A map from each triggered fault to its jump pair of fault-local coordinates. If the rupture jumps from point a on fault a to point b on fault b, then jump_points[fault b] = JumpPair(from_point=point a, to_point=point b)."""
    hypocentre: npt.NDArray[np.float64]
    """The hypocentre of the fault."""

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the object to a dictionary representation.

        Returns
        -------
        dict
            Dictionary representation of the object.
        """
        config_dict = dataclasses.asdict(self)
        config_dict["jump_points"] = {
            fault: {
                "from_point": to_name_coordinate_dictionary(
                    jump_point.from_point, ["s", "d"]
                ),
                "to_point": to_name_coordinate_dictionary(
                    jump_point.to_point, ["s", "d"]
                ),
            }
            for fault, jump_point in self.jump_points.items()
        }
        config_dict["hypocentre"] = to_name_coordinate_dictionary(
            self.hypocentre, ["s", "d"]
        )
        return config_dict

    @property
    def hypocentres(self) -> dict[str, npt.NDArray[np.float64]]:
        """Dict from str to array: the hypocentres on each fault in the simulation."""
        hypocentres = {
            fault_name: jump_point.to_point
            for fault_name, jump_point in self.jump_points.items()
        }

        hypocentres[self.initial_fault] = self.hypocentre

        return hypocentres

    @property
    def initial_fault(self) -> str:
        """The initial fault in the rupture.

        Returns
        -------
        str
            The initial fault in the rupture.
        """
        return next(
            fault_name
            for fault_name, parent_name in self.rupture_causality_tree.items()
            if parent_name is None
        )


@dataclasses.dataclass
class DomainParameters(RealisationConfiguration):
    """Parameters defining the spatial and temporal domain for simulation."""

    _config_key: ClassVar[str] = "domain"
    _schema: ClassVar[Schema] = schemas.DOMAIN_SCHEMA
    _projected: ClassVar[bool] = True

    domain: BoundingBox
    """The bounding box for the domain, in the realisation's CRS."""
    depth: float
    """The depth of the domain (in kilometres)."""
    duration: float
    """The simulation duration (in seconds)."""

    def projected_crs(self) -> pyproj.CRS:
        """The CRS the domain is projected in.

        Returns
        -------
        pyproj.CRS
            The domain's CRS.
        """
        return self.domain.crs

    def nx(self, resolution: float) -> int:
        """Calculate the number of point in the x-direction in the simulation domain.

        Parameters
        ----------
        resolution : float
            The simulation resolution in km, e.g. 0.1 for 100m.

        Returns
        -------
        int
            The number of points in the x-direction in the simulation domain.
        """
        # The C NZVM code always rounds 0.5 up to 1.0 but Python does not always
        # round in the same way. So we manually replicate the C rounding behaviour
        # here for consistency.
        return int((self.domain.extent_x / resolution) + 0.5)

    def ny(self, resolution: float) -> int:
        """Calculate the number of point in the y-direction in the simulation domain.

        Parameters
        ----------
        resolution : float
            The simulation resolution in km, e.g. 0.1 for 100m.

        Returns
        -------
        int
            The number of points in the y-direction in the simulation domain.
        """
        return int((self.domain.extent_y / resolution) + 0.5)

    def nz(self, resolution: float) -> int:
        """Calculate the number of point in the z-direction in the simulation domain.

        Parameters
        ----------
        resolution : float
            The simulation resolution in km, e.g. 0.1 for 100m.

        Returns
        -------
        int
            The number of points in the z-direction in the simulation domain.
        """
        return int((self.depth / resolution) + 0.5)

    @classmethod
    def from_dict(cls, config: Any, crs: pyproj.CRS | None = None) -> Self:
        """Load the domain from its dictionary form, in the realisation's CRS.

        Parameters
        ----------
        config : Any
            The configuration section, as stored in a realisation.
        crs : pyproj.CRS
            The realisation's CRS, which the domain is projected into.

        Returns
        -------
        DomainParameters
            The validated domain.
        """
        crs = _require_crs(cls, crs)
        parameters = cls._schema.validate(config)
        return cls(**parameters | {"domain": parameters["domain"](crs=crs)})

    def to_dict(self) -> dict:
        """
        Convert the object to a dictionary representation.

        Returns
        -------
        dict
            Dictionary representation of the object.
        """
        param_dict = dataclasses.asdict(self)
        param_dict["domain"] = to_name_coordinate_dictionary(
            self.domain.corners,
        )
        return param_dict


@dataclasses.dataclass
class Refinement:
    """One vertical mesh refinement layer."""

    resolution: float
    """Grid spacing within this layer (metres)."""
    bottom: float
    """Depth of the bottom of this layer (metres)."""


@dataclasses.dataclass
class Refinements(RealisationConfiguration):
    """The vertical mesh refinements, from the surface down."""

    _config_key: ClassVar[str] = "refinements"
    _schema: ClassVar[Schema] = schemas.REFINEMENTS_SCHEMA
    refinements: list[Refinement]
    """The refinement layers, from the surface down."""
    unbounded_refinement_resolution: float
    """Grid spacing below the last refinement layer (metres)."""

    def __post_init__(self) -> None:
        """Coerce refinements read from JSON into `Refinement` instances."""
        if self.refinements and not isinstance(self.refinements[0], Refinement):
            self.refinements = [Refinement(**item) for item in self.refinements]

    def refinements_for_depth(self, depth: float) -> list[Refinement]:
        """Truncate or extend the refinements to cover a domain of a given depth.

        When there are two or more layers, the last layer is at least two
        cells thick. A single layer (a domain no deeper than the first
        layer, or no refinements at all) ends at `depth` without padding,
        so it may be thinner than two cells.

        Parameters
        ----------
        depth : float
            The domain depth, in kilometres.

        Returns
        -------
        list of Refinement
            The layers covering `depth`, from the surface down.
        """
        depth_m = depth * 1000.0
        refinements = []
        for refinement in self.refinements:
            refinements.append(
                dataclasses.replace(refinement, bottom=min(refinement.bottom, depth_m))
            )
            if refinement.bottom >= depth_m:
                break
        else:
            # Refinements end above `depth`.
            refinements.append(
                Refinement(
                    resolution=self.unbounded_refinement_resolution, bottom=depth_m
                )
            )

        match refinements:
            case [*_, previous_layer, last_layer]:
                last_layer.bottom = max(
                    previous_layer.bottom + last_layer.resolution * 2, last_layer.bottom
                )

        return refinements


@dataclasses.dataclass
class NZCVMSettings(RealisationConfiguration):
    """Settings for generating a velocity model with NZCVM."""

    _config_key: ClassVar[str] = "nzcvm"
    _schema: ClassVar[Schema] = schemas.NZCVM_SCHEMA

    layers: list["LayerConfig"]
    """nzcvm layer config"""
    chunks: dict[Coordinate, int]
    """nzcvm chunk configuration"""
    surface: Path
    """nzcvm DEM surface"""
    decay: "Decay | None"
    """The SW4 grid's terrain decay: None for SW4 with topography, any decay
    for SW4 without topography, on the flat nominal model."""

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the settings to a dictionary representation.

        Each layer is serialised by nzcvm itself, which leaves out the fields
        it derives from the layer type (`provides` and `requires`). nzcvm
        rejects those as input, so `dataclasses.asdict`, which writes every
        field, would write a realisation nzcvm cannot read back.

        Returns
        -------
        dict
            Dictionary representation of the settings.
        """
        return {
            "layers": [layer.to_dict() for layer in self.layers],
            "chunks": dict(self.chunks),
            "surface": self.surface,
            "decay": None if self.decay is None else self.decay.to_dict(),
        }


@dataclasses.dataclass
class VelocityModelParameters(RealisationConfiguration):
    """Parameters defining the velocity model."""

    _config_key: ClassVar[str] = "velocity_model"
    _schema: ClassVar[Schema] = schemas.VELOCITY_MODEL_SCHEMA

    min_vs: float
    """The minimum velocity in the velocity model."""
    version: str
    """The velocity model version."""
    topo_type: str
    """The topology type of the velocity model."""
    ds_multiplier: float
    """The ds multiplier used to adjust simulation duration."""
    vs30: float
    """The reference vs30 value for duration estimation."""
    s_wave_velocity: float
    """The s-wave velocity."""
    rrup_interpolants: npt.NDArray[np.float32]
    """Target RRup values at specific magnitudes, used to estimate domain size."""
    fault_buffer: float
    """Buffer width (km) around sources in rupture. Domain edge is guaranteed not be within this distance from any source."""

    def to_dict(self) -> dict:
        """
        Convert the object to a dictionary representation.

        Returns
        -------
        dict
            Dictionary representation of the object.
        """
        _dict = dataclasses.asdict(self)
        _dict["rrup_interpolants"] = _dict["rrup_interpolants"].tolist()
        return _dict


@dataclasses.dataclass
class VelocityModel1D(RealisationConfiguration):
    """1D Velocity Model for SRF and HF."""

    _config_key: ClassVar[str] = "velocity_model_1d"
    _schema: ClassVar[Schema] = schemas.VELOCITY_MODEL_1D_SCHEMA
    _columns: ClassVar[tuple[str, ...]] = ("thickness", "Vp", "Vs", "rho", "Qp", "Qs")

    model: pd.DataFrame
    """The layers of the velocity model, one row per layer."""

    @property
    def vs30(self) -> float:
        """float: Time-averaged shear-wave velocity in the top 30 m of the model, m/s.

        The last layer is a half-space, and extends as deep as it needs to.
        """
        thickness_m = self.model["thickness"].to_numpy(np.float64) * 1000
        vs_m_s = self.model["Vs"].to_numpy(np.float64) * 1000
        top = np.concatenate(([0.0], np.cumsum(thickness_m)[:-1]))
        bottom = np.append(top[1:], np.inf)
        thickness_in_top_30m = np.clip(np.minimum(bottom, 30.0) - top, 0.0, None)
        return float(30.0 / np.sum(thickness_in_top_30m / vs_m_s))

    def write_velocity_model(self, velocity_model_path: Path) -> None:
        """Write a 1D velocity model to the specified path.

        Parameters
        ----------
        velocity_model_path : Path
            The path to write the 1D velocity model.
        """
        with open(velocity_model_path, "w") as velocity_model:
            velocity_model.write(f"{len(self.model)}\n")
            self.model[list(self._columns)].to_csv(
                velocity_model, header=False, index=False, sep=" "
            )

    def to_dict(self) -> dict:
        """
        Convert the object to a dictionary representation.

        Returns
        -------
        dict
            Dictionary representation of the object.
        """
        _dict = dataclasses.asdict(self)
        _dict["model"] = _dict["model"].to_dict("records")
        return _dict


@dataclasses.dataclass
class HFVelocityModel1D(VelocityModel1D):
    """1D Velocity Model for SRF and HF.

    Differs from the VelocityModel1D class in the default case with a minimum
    Vs of 500 m/s, and in carrying `vs_moho` -- which is a property of the model, not of
    the simulation, and truncates it.
    """

    _config_key: ClassVar[str] = "hf_velocity_model_1d"
    _schema: ClassVar[Schema] = schemas.HF_VELOCITY_MODEL_1D_SCHEMA

    vs_moho: float = 999.9
    """Shear velocity at which to truncate the model at the Moho, km/s."""


@dataclasses.dataclass
class RealisationMetadata(RealisationConfiguration):
    """Metadata for describing a realisation."""

    _config_key: ClassVar[str] = "metadata"
    _schema: ClassVar[Schema] = schemas.REALISATION_METADATA_SCHEMA

    name: str
    """The name of the realisation."""
    version: str
    """The version of the realisation format (`schemas.REALISATION_FORMAT_VERSION`)."""
    defaults_version: DefaultsVersion
    """The version of the scientific defaults to use."""
    tag: str | None = None
    """Metadata tag for the realisation used to specify the origin or
    category of the realisation (e.g. NSHM, GCMT or custom)."""
    event_time: datetime.datetime | None = None
    """The (timezone-aware) origin time of the event. When set, the LF, HF and
    BB waveform time axes are timestamps rather than seconds from the origin."""
    crs: pyproj.CRS = realisation_crs.DEFAULT_CRS
    """The projected CRS of the realisation (see `workflow.crs`). Its sources
    and domain are projected into it, and its simulations are gridded in it.
    EPSG:2193 (NZTM2000) for New Zealand."""

    @classmethod
    def from_dict(cls, config: Any, crs: pyproj.CRS | None = None) -> Self:
        """Load the metadata from its dictionary form, validating it against the schema.

        Parameters
        ----------
        config : Any
            The metadata section, as stored in a realisation.
        crs : pyproj.CRS, optional
            Ignored: the metadata holds the realisation's CRS.

        Returns
        -------
        RealisationMetadata
            The validated metadata.

        Raises
        ------
        RealisationParseError
            If the realisation is in an older format, which `migrate` updates.
        """
        version = config.get("version") if isinstance(config, dict) else None
        if version is not None and version != REALISATION_FORMAT_VERSION:
            raise RealisationParseError(
                f"The realisation is in format version {version}, and this workflow"
                f" reads version {REALISATION_FORMAT_VERSION}. Run `migrate"
                " REALISATION_FFP DEFAULTS_VERSION` to update it (version 2 adds"
                " metadata.crs, EPSG:2193 for an existing realisation)."
            )
        return cls(**cls._schema.validate(config))

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the object to a dictionary representation.

        Returns
        -------
        dict
            Dictionary representation of the object.
        """
        config_dict = dataclasses.asdict(self)
        if self.event_time is not None:
            config_dict["event_time"] = self.event_time.isoformat()
        config_dict["crs"] = realisation_crs.crs_to_string(self.crs)
        return config_dict


@dataclasses.dataclass
class RuptureVelocity(PerSourceConfiguration):
    """Rupture velocities for source and high-frequency simulation.

    `generate-rupture` draws each source at its own (see `segments`), and `hf-sim` gives
    each source's segments its own.
    """

    _config_key: ClassVar[str] = "rupture_velocity"
    _schema: ClassVar[Schema] = schemas.RUPTURE_VELOCITY_SCHEMA

    rvfrac: float
    """Rupture velocity factor (rupture : Vs)"""
    rvfrac_shal: float
    """Rupture velocity at shallow depths"""
    rvfrac_slip_sig: float | None
    """Rupture velocity fraction slip sigma (None = disabled)."""
    rvfrac_deep: float
    """Rupture velocity at depth"""
    shallow_depth: float
    """Shallow depth (km). Marks transition to rvfrac_shal from rvfrac."""
    shallow_transition_range: float
    """Shallow depth transition range (km)."""
    deep_depth: float
    """Deep depth (km). Marks transition to rvfrac_deep from rvfrac."""
    deep_transition_range: float
    """Deep depth transition range (km)."""


@dataclasses.dataclass
class HFConfig(PerSourceConfiguration):
    """High frequency simulation configuration.

    **Mirrors `hf_simulation.HfConfig` group for group and field for field**, so this
    section can be deserialised straight into it rather than translated. Keep it that way:
    a translation layer between two descriptions of the same physics is the thing that
    drifts.

    Two of that class's inputs are deliberately absent. `record.duration_s` is computed
    from the domain, and the three `source.rupture_velocity` multipliers live in
    :class:`RuptureVelocity` because SRF generation reads the same physical values. Both
    are injected by `hf-sim`.

    One field here is not in that class at all: `source.stress_drop_bars`. The
    simulation takes the stress parameter per subfault; the realisation keeps one value,
    or a profile of it with depth (`depth_km` and `values`), and `generate-stoch` gives
    every subfault the value at its own depth. The per-station
    `kappa_s` and `q_frequency_exponent` are site parameters, read from the site table
    (see `workflow.sites`).

    `segments` gives a source its own values, as `rupture_generation`'s does.
    `generate-stoch` gives each source's subfaults its own stress parameter; `hf-sim`
    takes the rest, the rupture-velocity scatter included, once for the whole event, and
    refuses sources whose values differ.
    """

    _config_key: ClassVar[str] = "hf"
    _schema: ClassVar[Schema] = schemas.HF_CONFIG_SCHEMA

    source: dict[str, Any]
    """Radiation strength and rupture speed. See `hf_simulation.SourceParameters`."""
    path: dict[str, Any]
    """Rays and attenuation. See `hf_simulation.PathParameters`."""
    site: dict[str, Any]
    """The near-surface. See `hf_simulation.SiteParameters`."""
    record: dict[str, Any]
    """Duration and sample interval. See `hf_simulation.RecordParameters`."""

    @property
    def dt(self) -> float:
        """float: Sample interval, seconds."""
        return self.record["dt"]


@dataclasses.dataclass
class StochConfig(RealisationConfiguration):
    """Stoch file generation.

    Not part of :class:`HFConfig`: these size the stoch grid, which is an input to the
    high-frequency simulation rather than one of its parameters.

    generate-stoch picks one dx and one dy for every plane, as the HF code
    requires, trading drift from the target resolution against padding (see
    `generate_stoch.stoch_resolution`). A padding weight of 0 always gives the
    target resolution, however much the planes are padded. For a single plane, a
    weight above 1 gives srf2stoch's ``target_dx`` behaviour: the whole number
    of cells closest to the target, with no padding. Weights in between suit
    multi-segment ruptures, where no resolution fits every plane. The resolution
    always lies within the bounds, which must contain the target.
    """

    _config_key: ClassVar[str] = "stoch"
    _schema: ClassVar[Schema] = schemas.STOCH_CONFIG_SCHEMA

    stoch_target_dx: float
    """Preferred stoch file resolution along strike (km)."""
    stoch_min_dx: float
    """Smallest stoch file resolution along strike (km)."""
    stoch_max_dx: float | None
    """Largest stoch file resolution along strike (km), or None for no limit."""
    stoch_target_dy: float
    """Preferred stoch file resolution down dip (km)."""
    stoch_min_dy: float
    """Smallest stoch file resolution down dip (km)."""
    stoch_max_dy: float | None
    """Largest stoch file resolution down dip (km), or None for no limit."""
    stoch_padding_weight: float
    """Cost of one wasted (padded) cell, measured in cells of drift from the target."""


@dataclasses.dataclass
class EMOD3DParameters(RealisationConfiguration):
    """Parameters for EMOD3D LF simulation."""

    _config_key: ClassVar[str] = "emod3d"
    _schema: ClassVar[Schema] = schemas.EMOD3D_PARAMETERS_SCHEMA

    all_in_one: int
    """Unknown!"""
    bfilt: int
    """Unknown!"""
    bforce: int
    """Unknown!"""
    dampwidth: int
    """Width of damping region"""
    dblcpl: int
    """Unknown!"""
    dmodfile: str
    """Path to density file"""
    dtts: int
    """dt per timeslice"""
    dump_itinc: int
    """Dump iteration increment"""
    dxout: int
    """Unknown!"""
    dxts: int
    """dx per timeslice"""
    dyout: int
    """Unknown!"""
    dyts: int
    """dy per timeslice"""
    dzout: int
    """Unknown!"""
    dzts: int
    """dz per timeslice"""
    elas_only: int
    """If non-zero, perform elastic calculations"""
    enable_output_dump: int
    """Unknown!"""
    enable_restart: int
    """Enable checkpoints"""
    ffault: int
    """If non-zero, source is a finite fault"""
    fhi: float
    """High-frequency cutoff?"""
    fmax: float
    """Maximum simulation frequency"""
    fmin: float
    """Minimum simulation frequency"""
    freesurf: int
    """Damping boundary related, 0 for absorbing"""
    geoproj: int
    """Geographic projection to use"""
    intmem: int
    """Unknown!"""
    ix_ts: int
    """Timeslice offset for ix?"""
    ix_ys: int
    """y-slice offset for ix?"""
    ix_zs: int
    """z-slice offset for ix?"""
    iy_ts: int
    """Timeslice offset for iy?"""
    iy_xs: int
    """x-slice offset for iy?"""
    iy_zs: int
    """z-slice offset for iy?"""
    iz_ts: int
    """Timeslice offset for iz?"""
    iz_xs: int
    """x-slice offset for iz?"""
    iz_ys: int
    """y-slice offset for iz?"""
    lonlat_out: int
    """Unknown!"""
    maxmem: int
    """Maximum memory usage in Mb"""
    model_style: int
    """Model type for simulation, 0 = 1d, 1 = 3d VM, 2 = 1d VM with 3d pertubations, 3 = 3d VM with 3d perturbations"""
    nseis: int
    """Individual points? (from the EMOD3D wiki page)"""
    order: int
    """Spatial differencing order"""
    pmodfile: str
    """Point to Vp file."""
    pointmt: int
    """Unknown!"""
    qbndmax: float
    """Unknown!"""
    qpfrac: float
    """Multiplier from Vp to Qp"""
    qpqs_factor: float
    """Ratio between qpfrac and qsfrac"""
    qsfrac: float
    """Multiplier from Vs to Qs"""
    read_restart: int
    """Read from checkpoint files?"""
    report: int
    """Unknown!"""
    scale: int
    """Unknown!"""
    smodfile: str
    """Path to vs file"""
    span: int
    """Unknown!"""
    stype: str
    """Unknown!"""
    swap_bytes: int
    """Endianness?"""
    ts_xy: int
    """Unknown!"""
    ts_xz: int
    """Unknown!"""
    ts_yz: int
    """Unknown!"""
    tzero: float
    """Start time offset"""
    vmodel_swapb: int
    """Velocity model endianness"""
    xseis: int
    """Unknown!"""
    yseis: int
    """Unknown!"""
    zseis: int
    """Unknown!"""
    pertbfile: str
    """Path to pertubation file"""


@dataclasses.dataclass
class BroadbandParameters(RealisationConfiguration):
    """Parameters for broadband waveform merger."""

    _config_key: ClassVar[str] = "bb"
    _schema: ClassVar[Schema] = schemas.BROADBAND_PARAMETERS_SCHEMA

    flo: float
    """low/high frequency cutoff."""
    fmidbot: float
    """fmidbot for site amplification"""
    fmin: float
    """fmin for site amplification."""
    fhightop: float
    """fhightop for site amplification."""
    fmax: float
    """fmax for site amplification."""
    site_amp_version: schemas.SiteAmpModel
    """The site amplification model."""
    backarc_model: BackarcModel | None = None
    """The back-arc attenuation applied to the HF at stations in the back-arc, before
    site amplification. None applies none. Set by a subduction source's defaults."""

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the object to a dictionary representation.

        `backarc_model` is left out when it is None, the value a section without it
        reads as, so `migrate` has no key to add to realisations written before it
        existed.

        Returns
        -------
        dict
            Dictionary representation of the object.
        """
        config_dict = dataclasses.asdict(self)
        if self.backarc_model is None:
            del config_dict["backarc_model"]
        return config_dict


@dataclasses.dataclass
class SW4Command:
    """A single SW4 input file command, e.g. `attenuation maxfreq=10 nmech=3`."""

    name: str
    """The SW4 command name (e.g. `attenuation`, `supergrid`, `imagehdf5`)."""
    parameters: dict[str, Any] = dataclasses.field(default_factory=dict)
    """The command's key=value parameters. None values are omitted."""

    def render(self) -> str:
        """Render this command as a single SW4 input file line.

        Returns
        -------
        str
            The command name followed by its `key=value` parameters, with
            booleans as `0`/`1`.
        """
        parts = [self.name]
        for key, value in self.parameters.items():
            if value is None:
                continue
            if isinstance(value, bool):
                value = int(value)
            parts.append(f"{key}={value}")
        return " ".join(parts)

    def merged(self, **overrides: Any) -> "SW4Command":
        """Return a copy of this command with `overrides` merged into its parameters.

        Parameters
        ----------
        **overrides : str | float | bool | None
            Parameter values to overlay on top of the existing parameters.

        Returns
        -------
        SW4Command
            A new command with the merged parameters.
        """
        return dataclasses.replace(self, parameters={**self.parameters, **overrides})


def find_command(commands: list[SW4Command], name: str) -> SW4Command | None:
    """Find the first command with the given name.

    Parameters
    ----------
    commands : list[SW4Command]
        The commands to search.
    name : str
        The command name to look for.

    Returns
    -------
    SW4Command | None
        The first matching command, or None if no command has this name.
    """
    return next((command for command in commands if command.name == name), None)


@dataclasses.dataclass
class SW4Parameters(RealisationConfiguration):
    """Parameters for SW4 simulation."""

    _config_key: ClassVar[str] = "sw4"
    _schema: ClassVar[Schema] = schemas.SW4_PARAMETERS_SCHEMA

    verbose: int
    """Fileio verbosity level."""
    printcycle: int
    """Output fileio print cycle."""
    nz_min: int
    """Minimum vertical cells in each refinement layer."""
    commands: list[SW4Command]
    """Other SW4 input file commands (grid, supergrid, attenuation, etc.)."""

    def __post_init__(self) -> None:
        """Coerce commands read from JSON into `SW4Command` instances."""
        if self.commands and not isinstance(self.commands[0], SW4Command):
            self.commands = [SW4Command(**item) for item in self.commands]


@dataclasses.dataclass
class IntensityMeasureCalculationParameters(RealisationConfiguration):
    """Intensity measure calculation parameters."""

    _config_key: ClassVar[str] = "im"
    _schema: ClassVar[Schema] = schemas.INTENSITY_MEASURE_CALCUATION_PARAMETERS

    ims: list[im_calculation.IM]
    """Intensity measures to calculate."""
    valid_periods: npt.NDArray[np.float64]
    """Valid periods to calculate for, applicable for pSA and SDI."""
    fas_frequencies: npt.NDArray[np.float64]
    """Fourier spectrum frequencies."""

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the object to a dictionary representation.

        Returns
        -------
        dict
            Dictionary representation of the object.
        """
        _dict = dataclasses.asdict(self)
        _dict["valid_periods"] = self.valid_periods.tolist()
        _dict["fas_frequencies"] = self.fas_frequencies.tolist()
        return _dict


@dataclasses.dataclass
class EmpiricalParameters(RealisationConfiguration):
    """Empirical (ground motion model) intensity measure parameters."""

    _config_key: ClassVar[str] = "empirical"
    _schema: ClassVar[Schema] = schemas.EMPIRICAL_PARAMETERS

    tect_type: TectType
    """The tectonic type of the source."""
    models: list[str]
    """The names of the `gm_models` models or logic trees to evaluate."""


@dataclasses.dataclass
class LogEntry:
    """Log entry for workflow utilities."""

    utility: str
    """The name of the utility."""
    version: str
    """The version of the utility."""
    timestamp: datetime.datetime
    """The timestamp of when the utility was run."""
    args: list[str] = dataclasses.field(default_factory=list)
    """The arguments passed to the utility."""

    def __post_init__(self) -> None:
        """Post-initialisation of the log entry."""
        if isinstance(self.timestamp, str):
            self.timestamp = datetime.datetime.fromisoformat(self.timestamp)

    @classmethod
    def from_utility(cls, utility: str, args: list[str]) -> Self:
        """Create a log entry from a utility.

        Parameters
        ----------
        utility : str
            The name of the utility.
        args : list[str]
            The arguments passed to the utility.

        Returns
        -------
        LogEntry
            A log entry for the utility.

        Raises
        ------
        importlib.metadata.PackageNotFoundError
            If the package is not installed.
        """
        # The distribution name differs from the import package name
        # (``workflow``), so ``__package__`` cannot be used here.
        version = metadata.version("ucgmsim-workflow")
        return cls(
            utility=utility,
            version=version,
            timestamp=datetime.datetime.now(tz=datetime.UTC),
            args=args,
        )


@dataclasses.dataclass
class LogTrail(RealisationConfiguration):
    """Log of workflow utilities executed on this file."""

    _config_key: ClassVar[str] = "log_trail"
    _schema: ClassVar[Schema] = schemas.LOG_TRAIL_SCHEMA

    log: list[LogEntry]
    """Log entries, in the order the utilities were executed."""

    def __post_init__(self) -> None:
        """Post-initialisation of the log trail."""
        if self.log is None:
            self.log = []
        if self.log and not isinstance(self.log[0], LogEntry):
            self.log = [LogEntry(**log_entry) for log_entry in self.log]

    def log_entry(self, utility: str, args: list[str]) -> None:
        """Add a log entry to the log trail.

        Parameters
        ----------
        utility : str
            The name of the utility.
        args : list[str]
            The arguments passed to the utility.
        """
        self.log.append(LogEntry.from_utility(utility, args))

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the object to a dictionary representation.

        Returns
        -------
        dict
            Dictionary representation of the object.
        """
        config_dict = dataclasses.asdict(self)
        for entry in config_dict["log"]:
            entry["timestamp"] = entry["timestamp"].isoformat()
        return config_dict


def source_sections(
    defaults_version: DefaultsVersion,
    overrides: dict[str, dict[str, dict[str, Any]]],
) -> list[RealisationConfiguration]:
    """Read the sections that sources' overridden defaults change.

    A section whose values can differ between sources (a `PerSourceConfiguration`) takes
    each source's overrides as that source's segment table. Any other section holds for
    the whole event, and takes the overrides into its own values.

    Parameters
    ----------
    defaults_version : DefaultsVersion
        The default parameter version to read the sections from.
    overrides : dict[str, dict[str, dict[str, Any]]]
        Each source's overrides, by source name, keyed by section as
        `defaults.source_overrides` returns them.

    Returns
    -------
    list[RealisationConfiguration]
        The defaults of each section the overrides change, with the overrides in place.
    """
    configs = {
        cls._config_key: cls
        for cls in globals().values()
        if isinstance(cls, type)
        and issubclass(cls, RealisationConfiguration)
        and hasattr(cls, "_config_key")
    }
    sections: dict[str, dict[str, Any]] = {}
    for name, tables in overrides.items():
        for key, table in tables.items():
            section = sections.setdefault(
                key, configs[key].read_from_defaults(defaults_version).to_dict()
            )
            if issubclass(configs[key], PerSourceConfiguration):
                section.setdefault("segments", {})[name] = table
            else:
                utils.merge_dictionaries(section, table)
    return [configs[key].from_dict(section) for key, section in sections.items()]


def append_log_entry(realisation_ffp: Path | str) -> None:
    """Append a log entry to the realisation file.

    Parameters
    ----------
    realisation_ffp : Path-like
        The realisation filepath to write to.
    """
    realisation_ffp = Path(realisation_ffp)
    utility = Path(sys.argv[0]).name
    args = sys.argv[1:]
    log_entry = LogEntry.from_utility(utility, args)

    try:
        log_trail = LogTrail.read_from_realisation(realisation_ffp)
        log_trail.log_entry(utility, args)
    except (RealisationParseError, FileNotFoundError):
        log_trail = LogTrail(log=[log_entry])

    log_trail.write_to_realisation(realisation_ffp)
