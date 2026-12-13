"""Convert a legacy realisation into the modern JSON format."""

from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import pyproj
import typer

from qcore import cli
from source_modelling.sources import Fault, Plane
from workflow import crs as realisation_crs
from workflow import region as realisation_region
from workflow.defaults import DefaultsVersion
from workflow.realisations import (
    Magnitudes,
    Rakes,
    RealisationMetadata,
    RupturePropagationConfig,
    SourceConfig,
)

app = typer.Typer()


@cli.from_docstring(app)
def convert_realisation(
    old_realisation_path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            dir_okay=False,
        ),
    ],
    realisation_path: Annotated[
        Path,
        typer.Argument(writable=True, dir_okay=False),
    ],
    defaults_version: Annotated[
        DefaultsVersion,
        typer.Argument(),
    ],
    crs: Annotated[
        pyproj.CRS, typer.Option(parser=realisation_crs.parse_crs)
    ] = realisation_crs.DEFAULT_CRS,
    region: Annotated[
        str, typer.Option(parser=realisation_region.check_region)
    ] = realisation_region.DEFAULT_REGION,
) -> None:
    """Convert a realisation from the old CSV format to the new JSON format.

    Parameters
    ----------
    old_realisation_path : Path
        Path to the old realisation CSV.
    realisation_path : Path
        Path to output converted realisation.
    defaults_version : DefaultsVersion
        Defaults version to use for the new realisation.
    crs : pyproj.CRS
        The projected CRS the realisation is in (an authority code such as
        ``EPSG:32719``, a PROJ string or WKT). Defaults to EPSG:2193 (NZTM2000),
        for New Zealand. It must cover the source without distorting lengths
        by more than 1%; the error names a UTM zone that does.
    region : str
        The region of the realisation, a `region_geo` key: ``nz`` (New
        Zealand, the default), ``global`` (a coarse coastline for anywhere
        else) or a region registered with `region_geo.register_region`. Its
        land mask bounds the domain and its back-arc polygon locates back-arc
        stations.
    """
    old_realisation = pd.read_csv(old_realisation_path).iloc[0]
    name = old_realisation["name"].item()
    metadata = RealisationMetadata(
        name=name,
        version="1",
        defaults_version=defaults_version,
        region=region,
    )
    planes: list[Plane] = []
    dip = old_realisation["dip"].item()
    dip_dir = old_realisation["dip_dir"].item()
    for i in range(old_realisation["plane_count"].item()):
        centroid = np.array(
            [
                old_realisation[f"clat_subfault_{i}"].item(),
                old_realisation[f"clon_subfault_{i}"].item(),
            ]
        )
        strike = old_realisation[f"strike_subfault_{i}"].item()
        dtop = old_realisation[f"dtop_subfault_{i}"].item()
        length = old_realisation[f"length_subfault_{i}"].item()
        width = old_realisation[f"width_subfault_{i}"].item()
        planes.append(
            Plane.from_centroid_strike_dip(
                centroid,
                dip,
                length,
                width,
                dtop=dtop,
                strike=strike,
                dip_dir=dip_dir,
                crs=crs,
            )
        )
    fault = Fault(planes)
    shypo = old_realisation["shypo"] / fault.length + 1 / 2
    dhypo = old_realisation["dhypo"] / fault.width
    magnitudes = Magnitudes({name: old_realisation["magnitude"].item()})
    rakes = Rakes({name: old_realisation["rake"].item()})
    sources = SourceConfig(source_geometries={name: fault}, crs=crs)
    realisation_crs.check_sources(crs, sources.source_geometries.values())
    rupture_propagation_config = RupturePropagationConfig(
        rupture_causality_tree={name: None},  # Trivial rupture propagation tree
        jump_points={},  # no jump points
        hypocentre=np.array([shypo, dhypo]),
    )
    for config in [metadata, sources, rupture_propagation_config, magnitudes, rakes]:
        config.write_to_realisation(realisation_path)
