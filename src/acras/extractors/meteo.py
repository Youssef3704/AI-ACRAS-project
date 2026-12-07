"""Weather observations, retaining spatial grid points and source units."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Sequence
from uuid import UUID

from psycopg.types.json import Jsonb

from .base import WindowedExtractor
from .common import records, timestamp, window_params


class MeteoExtractor(WindowedExtractor):
    name = "meteo"
    path = "/meteo-data/historic"
    table = "meteo_data"
    columns = (
        "id", "kind", "zone_id", "station_id", "date_time", "latitude", "longitude",
        "success", "http_status_code", "content",
    )
    conflict = "on conflict (id) do nothing"

    @property
    def window(self) -> timedelta:
        return self.config.meteo_window

    def params(self, scope: str, start: datetime, end: datetime) -> dict[str, Any]:
        return window_params(
            str(UUID(scope)), start, end, selector="zoneId", maximum=timedelta(days=1)
        )

    def to_rows(
        self, scope: str, payload: Any, start: datetime, end: datetime
    ) -> list[Sequence[Any]]:
        zone = UUID(scope)
        rows = []
        for record in records(payload):
            moment = timestamp(record.get("dateTime"))
            if not start <= moment < end:
                continue
            if record.get("zoneId") is not None and UUID(record["zoneId"]) != zone:
                raise ValueError("Weather response contains an unexpected zoneId")
            content = record.get("content")
            if content is None:
                # The route returns records with no content -- a reading it was
                # asked for and did not get, often carrying success=false. Skip
                # the record, not the window: raising here discarded every good
                # record alongside it, and from 2025-12 on most windows hold
                # both. Measured on 2026-10-05: 32 empty records were losing
                # 393 valid ones, which is why weather was absent from 48% of
                # the first build's rows and from 99% of its validation split.
                continue
            if not isinstance(content, dict):
                # A content that is neither absent nor an object means the
                # response shape changed, which should still fail loudly.
                raise ValueError(
                    f"Weather content must be a JSON object or null, got "
                    f"{type(content).__name__}"
                )
            rows.append((
                str(UUID(record["id"])), record.get("kind"), str(zone), record.get("stationId"),
                moment, record.get("latitude"), record.get("longitude"),
                record.get("success"), record.get("httpStatusCode"), Jsonb(content),
            ))
        return rows
