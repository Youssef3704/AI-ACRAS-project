"""Read side of the pipeline: the only entry point for project data.

Loaders own their extractor and fetch on a miss, so callers never touch an
extractor directly. Coverage is an `ingest_run` question, never a row count --
see `loaders/base.py` for why that distinction is what keeps empty windows from
being re-downloaded on every run.
"""

from __future__ import annotations

from .base import Loader, StaticLoader, WindowedLoader
from .flight import FlightLoader
from .meteo import MeteoLoader
from .reference import StationsLoader, ZonesLoader
from .sonic import SonicLoader

__all__ = [
    "Loader",
    "StaticLoader",
    "WindowedLoader",
    "FlightLoader",
    "MeteoLoader",
    "SonicLoader",
    "StationsLoader",
    "ZonesLoader",
]
