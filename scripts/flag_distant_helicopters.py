"""Flag the negative rows that may hold the sound of a helicopter just outside the radius.

    set -a; source .env; set +a
    python scripts/flag_distant_helicopters.py data/datasets/detection-acras2-8-v3

Writes `ring.parquet` beside the dataset: one boolean column, `ring`, in the row
order of `rows.parquet`. A row is flagged when it is a negative of the dataset
AND the dataset's own labeller, run again with a larger radius (default 8 km),
calls it positive AND, run with the dataset's radius, still calls it negative.

So a flag means: a target helicopter was within 8 km (slant range) early enough
for its sound to be arriving, and none counted as within 5 km. The label window
grows with the radius (15 s at 5 km, 24 s at 8 km), so a few flags are a
helicopter that was inside 5 km 16 to 24 s earlier.

Reads the flight observations already in the database; downloads nothing.
Helicopters without ADS-B cannot be seen by this, or by the dataset.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from acras.config import Config
from acras.dataset_preparation.labelling import (
    ROTORCRAFT_CATEGORY,
    ROTORCRAFT_TYPES,
    LabelSpec,
    Station,
    label_moments,
)


def read_flights(conn, zone_id: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Helicopter observations in [start, end)."""
    # Targets are chosen by type code alone, as the dataset build does
    # (`_as_targets`): some helicopters never broadcast category A7.
    cursor = conn.execute(
        """select date_time, latitude, longitude, icao24, icao_type_code, geo_altitude_m, baro_altitude_m
             from flight_data
            where zone_id = %s and date_time >= %s and date_time < %s and icao_type_code = any(%s)""",
        (zone_id, start, end, sorted(ROTORCRAFT_TYPES)),
    )
    flights = pd.DataFrame(cursor.fetchall(), columns=[column.name for column in cursor.description])
    flights["date_time"] = pd.to_datetime(flights["date_time"], utc=True)
    flights["best_category"] = ROTORCRAFT_CATEGORY
    return flights.sort_values(["date_time", "icao24"]).reset_index(drop=True)


def present_within(
    rows: pd.DataFrame, conn, zone_id: str, station: Station, radii_m: tuple[float, ...]
) -> list[np.ndarray]:
    """The labeller's `present` for every row, once per radius.

    Flights are read one month at a time and labelled one day at a time.
    """
    results = [np.zeros(len(rows), dtype=bool) for _ in radii_m]
    margin = timedelta(seconds=120)  # more than any label window reaches back
    days = rows["group_day"].astype(str)
    for month, in_month in rows.groupby(days.str[:7]).indices.items():
        moments_of_month = rows["moment"].iloc[in_month]
        flights = read_flights(conn, zone_id, moments_of_month.min() - margin,
                               moments_of_month.max() + timedelta(seconds=1))
        print(f"  {month}: {len(in_month):>6} rows, {len(flights):>6} helicopter positions", flush=True)
        for _, within_month in days.iloc[in_month].groupby(days.iloc[in_month]).indices.items():
            positions = in_month[within_month]
            moments = [moment.to_pydatetime() for moment in rows["moment"].iloc[positions]]
            low = min(moments) - margin
            high = max(moments) + timedelta(seconds=1)
            chunk = flights.iloc[flights["date_time"].searchsorted(low) : flights["date_time"].searchsorted(high)]
            if chunk.empty:
                continue
            for present, radius_m in zip(results, radii_m):
                labels = label_moments(moments, flights=chunk, station=station, spec=LabelSpec(radius_m=radius_m),
                                       covered_from=low, covered_to=high)
                present[positions] = labels["present"].to_numpy()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="the dataset directory")
    parser.add_argument("--outer-radius", type=float, default=8000.0, help="metres")
    args = parser.parse_args()

    manifest = json.loads((args.root / "manifest.json").read_text())
    inner_radius = float(manifest["spec"]["radius_m"])
    rows = pd.read_parquet(args.root / "rows.parquet",
                           columns=["moment", "station", "present", "source", "group_day"])
    inner = np.zeros(len(rows), dtype=bool)
    outer = np.zeros(len(rows), dtype=bool)

    # A distance only means something from one station, so each station's rows
    # are labelled from its own position.
    with psycopg.connect(Config.from_env().database_url) as conn:
        for name in manifest["stations"]:
            latitude, longitude = conn.execute(
                "select latitude, longitude from station where name = %s", (name,)
            ).fetchone()
            positions = np.flatnonzero(rows["station"].to_numpy() == name)
            print(f"{name}: {len(positions)} rows")
            of_station = rows.iloc[positions].reset_index(drop=True)
            inner[positions], outer[positions] = present_within(
                of_station, conn, manifest["zone_id"], Station(name, latitude, longitude),
                (inner_radius, args.outer_radius))

    positive = rows["present"].to_numpy(dtype=bool)
    ring = outer & ~inner & ~positive

    # Both should be close to perfect; otherwise the flights in the database are
    # not the ones the dataset was labelled from.
    print(f"check at {inner_radius / 1000:g} km: {inner[positive].mean():.2%} of positives reproduced, "
          f"{inner[~positive].mean():.2%} of negatives called positive")
    negatives = rows.assign(ring=ring)[~positive]
    print(f"flagged {ring.sum()} of {len(negatives)} negatives ({ring.sum() / len(negatives):.1%})")
    print(negatives.groupby("source")["ring"].agg(["sum", "count", "mean"]).round(3))

    pd.DataFrame({"ring": ring}).to_parquet(args.root / "ring.parquet")
    print(f"wrote {args.root / 'ring.parquet'}")


if __name__ == "__main__":
    main()
