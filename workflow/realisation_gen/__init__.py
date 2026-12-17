"""Write realisations from NSHM 2022 ruptures and from GCMT, GeoNet or USGS CMT solutions.

Each public function writes one realisation file.
The functions raise `KeyError` for an unknown rupture ID and `ValueError` for an invalid option combination.
The command line interface is `realisation-gen` (see `workflow.scripts.realisation_gen`).

Examples
--------
>>> from pathlib import Path
>>> from nshmdb.read import NSHMDB
>>> from workflow.defaults import DefaultsVersion
>>> from workflow import realisation_gen
>>> with NSHMDB(Path("nshmdb.sqlite")) as db:  # doctest: +SKIP
...     realisation_gen.write_fault_rupture_realisation(
...         db, 1071072, Path("realisation.json"), DefaultsVersion.v26_7_1Hz
...     )
"""

from workflow.realisation_gen.gcmt import write_gcmt_realisation
from workflow.realisation_gen.nshm import (
    write_ds_rupture_realisation,
    write_fault_rupture_realisation,
)

__all__ = [
    "write_ds_rupture_realisation",
    "write_fault_rupture_realisation",
    "write_gcmt_realisation",
]
