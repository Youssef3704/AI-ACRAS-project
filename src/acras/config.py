"""Runtime configuration, read from the environment only.

Never hardcode the API key. It comes from .env (gitignored) or the Docker
environment. See .env.example.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch

#: Earliest moment the API is known to serve. A property of the dataset, not
#: of this machine, so it is a constant rather than an environment variable.
#: Use it instead of retyping a datetime: `load(zone, DATA_START, DATA_START +
#: timedelta(days=1))`. Widen it if the service turns out to go back further.
#:
#: Measured by probing /flight-data/historic, not assumed: 2025-06-14 returns
#: nothing, 2025-06-15 nothing until the afternoon, 2025-06-15 22:00Z returns
#: 1725 records. Earlier probes (2024-06, 2025-01, 2025-04, 2025-06-01) are all
#: empty. Midnight of the first day with data, so the leading empty hours are
#: cheap no-ops rather than a boundary to get exactly right.
DATA_START = datetime(2025, 6, 15, tzinfo=timezone.utc)

#: Earliest moment all six sonic series exist. Before this only the three `lf`
#: series were recorded, so a frame cannot be assembled at its full width and
#: every second of those two months is unusable for a six-series dataset.
#:
#: Probed per station on 2026-12-06 with one-minute windows: 2025-08-02, -04
#: and -06 return 3/6 series, and 2025-08-07 onward returns 6/6, identically on
#: ACRAS2-8 and ACRAS1-8 -- one rollout to both on the same day. Spot checks at
#: 2025-09-15, 2025-12-15, 2026-04-15, 2026-08-15 and 2026-12-01 are all 6/6.
#:
#: This matters more than the 7 weeks it costs: the main-rotor blade-passage
#: fundamental (~20 Hz for a 4-blade rotor at ~5 Hz) sits inside vlfSpectrogram's
#: 0-40 Hz, while lfSpectrogram starts at 40 Hz and sees only its harmonics.
SONIC_FULL_START = datetime(2025, 8, 7, tzinfo=timezone.utc)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NORMALIZATION_CHUNK_SIZE = 20_000


def day(year: int, month: int, number: int) -> datetime:
    """A UTC midnight, for the ranges these loaders take."""
    return datetime(year, month, number, tzinfo=timezone.utc)


def _env(name: str, default: str | None = None, *, required: bool = False) -> str:
    value = os.environ.get(name, default)
    if required and not value:
        raise RuntimeError(
            f"{name} is not set. Copy .env.example to .env and fill it in, "
            f"or pass it through docker compose."
        )
    return value or ""


@dataclass(frozen=True)
class Config:
    api_key: str = field(repr=False)
    base_url: str
    database_url: str = field(repr=False)
    data_dir: Path

    # Per-request window sizes, tuned to the measured payload sizes:
    #   flight ~4.3 MB/hour, meteo tiny, sonic ~25.6 MB/hour/station.
    flight_window: timedelta = timedelta(hours=1)
    meteo_window: timedelta = timedelta(hours=6)
    sonic_window: timedelta = timedelta(minutes=10)

    http_timeout: float = 120.0
    max_retries: int = 5

    @classmethod
    def from_env(cls) -> "Config":
        # Stations are not configuration: they are a scope the caller passes to
        # an extractor or loader, like the zone id for flight and weather.
        return cls(
            api_key=_env("ACRAS_API_KEY", required=True),
            base_url=_env("ACRAS_BASE_URL", "https://acras.iav.ch/api").rstrip("/"),
            database_url=_env(
                "DATABASE_URL",
                "postgresql://acras:acras@localhost:5432/acras",
            ),
            data_dir=Path(_env("ACRAS_DATA_DIR", "./data")).resolve(),
        )
