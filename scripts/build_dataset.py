"""Build a detection dataset from stored observations.

Load your local .env into the shell first. Without --fetch-sonic the build uses
only audio already on disk and drops moments whose audio is missing, which makes
a trial run free; with it, the build downloads, which is the one step that costs
hours and bandwidth.

A long run should be held awake:

    systemd-inhibit --what=sleep:idle:handle-lid-switch \
        python scripts/build_dataset.py --execute --fetch-sonic ...
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import logging
import sys
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from acras.api import AcrasClient
from acras.config import Config, SONIC_FULL_START
from acras.dataset_preparation import DatasetSpec, build_detection_dataset, plan_detection_dataset
from acras.loaders import FlightLoader, MeteoLoader, SonicLoader, StationsLoader


def utc_timestamp(value: str) -> datetime:
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use an ISO timestamp with a timezone.") from exc
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise argparse.ArgumentTypeError("Include Z or a timezone offset in timestamps.")
    return moment.astimezone(timezone.utc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="dataset directory name")
    parser.add_argument("--zone", required=True, help="zone id")
    parser.add_argument("--station", action="append", required=True,
                        help="station name; repeat for several")
    # Not DATA_START: flight data begins 2025-06-15 but the vlf series only on
    # 2025-08-07, and a frame cannot be assembled without them.
    parser.add_argument("--start", type=utc_timestamp, default=SONIC_FULL_START)
    parser.add_argument("--end", type=utc_timestamp,
                        default=datetime.now(timezone.utc).replace(
                            hour=0, minute=0, second=0, microsecond=0))
    parser.add_argument("--out-dir", type=Path, default=Path("data/datasets"))
    parser.add_argument("--fetch-sonic", action="store_true",
                        help="download missing audio; without it only stored audio is used")
    parser.add_argument("--execute", action="store_true",
                        help="actually build; without it only the plan is printed")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    config = Config.from_env()
    client = AcrasClient(config.api_key, config.base_url)
    conn = psycopg.connect(config.database_url, row_factory=dict_row, connect_timeout=10)
    conn.autocommit = True

    flight = FlightLoader(client, conn, config)
    sonic = SonicLoader(client, conn, config)
    meteo = MeteoLoader(client, conn, config)
    stations = StationsLoader(client, conn, config)
    spec = DatasetSpec()

    common = dict(zone_id=args.zone, station_names=args.station,
                  start=args.start, end=args.end, spec=spec)

    # Planning costs the same labelling pass as building, so it runs only when
    # asked for: as the estimate before a download, not as a preamble to one.
    if not args.execute:
        plan = plan_detection_dataset(flight=flight, stations=stations, **common)
        print(plan.describe())
        print("\nPlan only. Re-run with --execute to build"
              + (" (and --fetch-sonic to download audio)." if not args.fetch_sonic else "."))
        return 0

    days = (args.end - args.start) / timedelta(days=1)
    print(f"\nbuilding {args.name}: {args.start:%Y-%m-%d} .. {args.end:%Y-%m-%d} "
          f"({days:.0f} days, {len(args.station)} station(s)), "
          f"fetch_sonic={args.fetch_sonic}")

    manifest = build_detection_dataset(
        out_dir=args.out_dir, name=args.name, flight=flight, sonic=sonic,
        meteo=meteo, stations=stations, fetch_sonic=args.fetch_sonic,
        **common,
    )
    counts = manifest["counts"]
    frames = manifest["frames"]
    print(f"\n{args.name}: {counts['rows']:,} rows "
          f"({counts['positive']:,} positive) over {counts['group_days']} days")
    print(f"  segments {counts['segments']:,}   frames {frames['shape'][0]:,} "
          f"({frames['bytes']/1e9:.2f} GB)")
    print(f"  by source {counts['by_source']}")
    print(f"  by type   {dict(sorted(counts['by_type'].items(), key=lambda kv: -kv[1])[:8])}")
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
