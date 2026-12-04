"""Reference metadata: zones and the station registry.

Fetched once and then read from the table. These are the two loaders whose
extractor refetches its whole route on every run, so `StaticLoader` only calls
it when nothing has succeeded yet; a change upstream is picked up by running
the extractor by hand.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..extractors.reference import StationsExtractor, ZonesExtractor
from .base import StaticLoader

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd


class ZonesLoader(StaticLoader):
    extractor_class = ZonesExtractor
    columns = (
        "id", "name", "active", "account_id", "account_name",
        "lat_min", "lat_max", "lng_min", "lng_max",
    )

    def read(self) -> "pd.DataFrame":
        return self._query(
            f"select {', '.join(self.columns)} from zone order by name, id", ()
        )


class StationsLoader(StaticLoader):
    """The full station registry.

    `sample_rate` and `nb_sensors` live here rather than in a constant: they
    define the acoustic frequency axis and the array that makes a direction of
    arrival possible, and they differ per station.
    """

    extractor_class = StationsExtractor
    columns = ("id", "name", "latitude", "longitude", "altitude", "nb_sensors", "sample_rate")

    def read(self) -> "pd.DataFrame":
        return self._query(
            f"select {', '.join(self.columns)} from station order by name", ()
        )

    def station_id(self, name: str) -> int | None:
        """The numeric id for a station name, or None if it is not stored.

        The sonic route is keyed by station *name* while `meteo_data.station_id`
        is a bigint, so joining the two needs this lookup.
        """
        frame = self.load()
        matches = frame.loc[frame["name"] == name, "id"]
        return int(matches.iloc[0]) if not matches.empty else None
