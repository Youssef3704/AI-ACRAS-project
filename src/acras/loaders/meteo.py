"""Weather observations for a zone, as typed columns rather than raw JSON."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from ..extractors.meteo import MeteoExtractor
from .base import WindowedLoader

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd


# Generated stored columns on meteo_data: Postgres extracts these from
# `content` on write, typed. The candidate weather features for the model.
WEATHER = (
    "temperature_2m", "apparent_temperature", "relative_humidity_2m",
    "pressure_msl", "surface_pressure",
    "wind_speed_10m", "wind_gusts_10m", "wind_direction_10m",
    "precipitation", "rain", "snowfall",
    "cloud_cover", "weather_code", "is_day",
)


class MeteoLoader(WindowedLoader):
    extractor_class = MeteoExtractor

    # `content` is omitted: the jsonb source of truth is expensive per row and
    # already materialized above. Add it if a feature needs something the
    # generated columns miss. `success` stays so failed upstream weather
    # records can be excluded downstream.
    columns = (
        "id", "kind", "zone_id", "station_id", "date_time",
        "latitude", "longitude", "success", *WEATHER,
    )

    def read(
        self,
        scope: str,
        start: datetime,
        end: datetime,
        *,
        station_id: int | None = None,
        **_: Any,
    ) -> "pd.DataFrame":
        """Rows for the zone in [start, end).

        `station_id` is the numeric `station.id`, not the "ACRAS2-8" name used
        as the sonic scope. Dataset builds leave it None and take the whole
        zone, which returns every station and grid point -- several rows can
        share one `date_time`, so the caller decides how to reduce them.
        """
        return self._query(
            f"""select {', '.join(self.columns)}
                  from meteo_data
                 where zone_id = %(zone)s
                   and date_time >= %(start)s and date_time < %(end)s
                   and (%(station)s::bigint is null or station_id = %(station)s)
                 order by date_time, station_id, id""",
            {
                "zone": str(UUID(scope)),
                "start": start,
                "end": end,
                "station": station_id,
            },
        )
