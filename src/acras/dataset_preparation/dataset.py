"""Build a training dataset on disk from the loaders.

Two phases, because they cost wildly different amounts:

  `plan_detection_dataset`  reads only flight data, which is already on disk.
                            It decides every moment that will be in the dataset
                            and reports how much sonic that implies. Cheap and
                            repeatable -- run it until the counts look right.

  `build_detection_dataset` fetches the sonic for those moments and writes the
                            files. Sonic is the 1 TB side of the API, so this
                            is the step that costs hours and the one you want
                            to get right first time.

The output is a *stream plus an index*, not one row per training example:

    frames.npy        (total_frames, 1451) int16 -- the audio, stored ONCE
    segments.parquet  stream position -> (station, start_time, n_frames)
    rows.parquet      one row per example: segment, offset, label, group, weather
    manifest.json     the spec, provenance and counts

Materialising each example's own `t`-second array would write every frame `t`
times over, since consecutive examples overlap in all but one second. Slicing a
memmap instead costs nothing, keeps `stride` free to retune, and lets the
detection and type models index the same audio two different ways.
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from ..extractors.base import uncovered_ranges
from ..extractors.sonic import SERIES
from .labelling import (
    ROTORCRAFT_CATEGORY,
    ROTORCRAFT_TYPES,
    LabelSpec,
    Station,
    label_moments,
    seconds_between,
    slant_range_m,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd

    from ..loaders import FlightLoader, MeteoLoader, SonicLoader, StationsLoader

log = logging.getLogger(__name__)

#: Values per sonic frame, across the six series. The row width of frames.npy.
VALUES_PER_FRAME = 1451

#: Generated weather columns to carry into the dataset. `content` (raw jsonb) and
#: the HTTP bookkeeping are left behind.
WEATHER_COLUMNS = (
    "temperature_2m",
    "apparent_temperature",
    "relative_humidity_2m",
    "pressure_msl",
    "surface_pressure",
    "wind_speed_10m",
    "wind_gusts_10m",
    "wind_direction_10m",
    "precipitation",
    "rain",
    "snowfall",
    "cloud_cover",
    "weather_code",
    "is_day",
)

#: Where a negative came from. Recorded per row so the mix can be audited, and
#: so a model can be evaluated against each kind separately -- the headline
#: number is meaningless if it is carried by easy night-time negatives.
NEGATIVE_SOURCES = ("near", "aircraft", "random")


@dataclass(frozen=True)
class DatasetSpec:
    """How to turn labelled moments into a dataset.

    `negatives_per_positive` is a *download* ratio, deliberately generous:
    subsampling at training time is free, re-downloading sonic is a night.
    """

    label: LabelSpec = field(default_factory=LabelSpec)

    #: Seconds between consecutive candidate moments. 1 gives maximally
    #: redundant examples; 5-10 gives more diverse ones for the same disk.
    stride: int = 1

    negatives_per_positive: float | None = 5.0

    #: Proportions of the negative budget drawn from each source. Must sum to 1.
    #: `near` are the most valuable (same ambient scene, no helicopter) and
    #: `aircraft` stop the model learning "aircraft" rather than "helicopter".
    negative_mix: tuple[tuple[str, float], ...] = (
        ("near", 0.4),
        ("aircraft", 0.3),
        ("random", 0.3),
    )

    #: Moments this close to a positive are used as neither positive nor
    #: negative. Propagation smears a pass in time and ADS-B coverage starts
    #: late, so the seconds either side of a pass are genuinely ambiguous.
    guard_seconds: int = 30

    #: How far from a pass still counts as a `near` negative.
    near_seconds: int = 600

    #: Match the negatives' hour-of-day histogram to the positives'. Without
    #: this the model learns the day/night acoustic signature instead.
    stratify_by_hour: bool = True

    #: Flight is read in chunks this long; chunks overlap by the label lookback.
    chunk_hours: int = 4

    seed: int = 0

    def __post_init__(self) -> None:
        if self.stride < 1:
            raise ValueError("stride must be at least 1")
        if self.guard_seconds < 0 or self.near_seconds < 0:
            raise ValueError("guard_seconds and near_seconds must not be negative")
        if self.chunk_hours < 1:
            raise ValueError("chunk_hours must be at least 1")
        if self.negatives_per_positive is not None and self.negatives_per_positive < 0:
            raise ValueError("negatives_per_positive must not be negative")
        names = [name for name, _ in self.negative_mix]
        if sorted(names) != sorted(NEGATIVE_SOURCES):
            raise ValueError(f"negative_mix must name exactly {NEGATIVE_SOURCES}")
        total = sum(weight for _, weight in self.negative_mix)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"negative_mix weights must sum to 1, got {total}")


@dataclass
class DatasetPlan:
    """Which moments the dataset will hold, and what sonic that costs."""

    rows: "pd.DataFrame"
    sonic_spans: dict[str, list[tuple[datetime, datetime]]]
    counts: dict[str, int]

    @property
    def sonic_seconds(self) -> int:
        return sum(
            int((end - start).total_seconds())
            for spans in self.sonic_spans.values()
            for start, end in spans
        )

    @property
    def sonic_hours(self) -> float:
        return self.sonic_seconds / 3600.0

    @property
    def sonic_bytes(self) -> int:
        """Bytes `frames.npy` will occupy: 1451 int16 per second of audio."""
        return self.sonic_seconds * VALUES_PER_FRAME * 2

    def describe(self) -> str:
        parts = [f"{key}={value:,}" for key, value in sorted(self.counts.items())]
        return (
            f"{len(self.rows):,} rows ({', '.join(parts)}); "
            f"{self.sonic_hours:,.1f} h of sonic to fetch "
            f"= {self.sonic_bytes / 2**30:,.2f} GiB on disk"
        )


def plan_detection_dataset(
    *,
    flight: "FlightLoader",
    stations: "StationsLoader",
    zone_id: str,
    station_names: Sequence[str],
    start: datetime,
    end: datetime,
    spec: DatasetSpec | None = None,
) -> DatasetPlan:
    """Choose the dataset's moments from flight data alone. No sonic is fetched.

    Labels every candidate second in every station's ball, then keeps all the
    positives and a stratified sample of negatives. Returns the chosen moments
    and the sonic spans they imply, so the download can be sized before it is
    started.
    """
    import pandas as pd

    spec = spec or DatasetSpec()
    registry = stations.load()
    targets = [Station.from_registry(registry, name) for name in station_names]
    if not targets:
        raise ValueError("station_names must not be empty")

    covered = _flight_coverage(flight, zone_id, start, end)
    if not covered:
        raise ValueError(
            f"No committed flight coverage in [{start}, {end}). Run the flight "
            f"backfill first: negatives drawn from un-fetched time would be "
            f"labelled 'no helicopter' when the truth is 'not known'."
        )

    labelled: list["pd.DataFrame"] = []
    for station in targets:
        for window_start, window_end in covered:
            labelled.extend(
                _label_covered_window(flight, zone_id, station, window_start, window_end, spec)
            )
    if not labelled:
        return DatasetPlan(rows=_empty_rows(), sonic_spans={}, counts={"positive": 0})

    everything = pd.concat(labelled, ignore_index=True)
    rows = _select_rows(everything, spec)
    spans = _sonic_spans(rows, spec)
    counts = {"positive": int(rows["present"].sum())}
    for source in NEGATIVE_SOURCES:
        counts[f"negative_{source}"] = int((rows["source"] == source).sum())
    return DatasetPlan(rows=rows, sonic_spans=spans, counts=counts)


def build_detection_dataset(
    *,
    out_dir: Path,
    name: str,
    flight: "FlightLoader",
    sonic: "SonicLoader",
    meteo: "MeteoLoader",
    stations: "StationsLoader",
    zone_id: str,
    station_names: Sequence[str],
    start: datetime,
    end: datetime,
    spec: DatasetSpec | None = None,
    plan: DatasetPlan | None = None,
    fetch_sonic: bool = False,
) -> dict[str, Any]:
    """Write the dataset to `out_dir / name` and return its manifest.

    `fetch_sonic=False` (the default) builds only from sonic already on disk and
    drops moments whose audio is missing. That makes an accidental run cheap:
    downloading sonic is the one irreversible-in-time step here, so it has to be
    asked for. Pass an already-reviewed `plan` to skip re-planning.
    """
    import numpy as np
    import pandas as pd

    spec = spec or DatasetSpec()
    plan = plan or plan_detection_dataset(
        flight=flight,
        stations=stations,
        zone_id=zone_id,
        station_names=station_names,
        start=start,
        end=end,
        spec=spec,
    )
    log.info("plan: %s", plan.describe())

    target = Path(out_dir) / name
    target.mkdir(parents=True, exist_ok=True)
    registry = stations.load()

    segments: list[dict[str, Any]] = []
    blocks: list[Any] = []
    position = 0
    for station_name, spans in sorted(plan.sonic_spans.items()):
        for span_start, span_end in spans:
            if fetch_sonic:
                frame = sonic.load(station_name, span_start, span_end)
            else:
                frame = sonic.read(station_name, span_start, span_end)
            for run_start, block in _contiguous_runs(frame):
                segments.append(
                    {
                        "segment_id": len(segments),
                        "station": station_name,
                        "start_time": run_start,
                        "n_frames": len(block),
                        "position": position,
                    }
                )
                blocks.append(block)
                position += len(block)

    if not blocks:
        raise ValueError(
            "No sonic frames available for the planned moments. Pass "
            "fetch_sonic=True to download them, after checking plan.describe()."
        )

    frames = np.concatenate(blocks, axis=0)
    _check_int16(frames)
    frames_path = target / "frames.npy"
    np.save(frames_path, frames.astype("int16"), allow_pickle=False)
    del blocks

    segment_frame = pd.DataFrame(segments)
    rows = _place_rows_in_segments(plan.rows, segment_frame, spec)
    rows = _attach_weather(rows, meteo, zone_id, registry, start, end)
    rows = _assign_groups(rows)

    segment_frame.to_parquet(target / "segments.parquet", index=False)
    _writable(rows).to_parquet(target / "rows.parquet", index=False)

    manifest = _manifest(
        name=name,
        zone_id=zone_id,
        station_names=list(station_names),
        start=start,
        end=end,
        spec=spec,
        rows=rows,
        frames=frames,
        segments=segment_frame,
        fetch_sonic=fetch_sonic,
    )
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    log.info(
        "wrote %s: %d rows, %d frames (%.2f GiB)",
        target,
        len(rows),
        len(frames),
        frames.nbytes / 2**30,
    )
    return manifest


# ----------------------------------------------------------------- labelling


def _flight_coverage(
    flight: "FlightLoader", zone_id: str, start: datetime, end: datetime
) -> list[tuple[datetime, datetime]]:
    """Committed flight windows inside [start, end).

    The complement of `plan()`: whatever the loader would still have to fetch is
    exactly what must be excluded, because a negative label there would assert
    "no helicopter" about time nobody has looked at.
    """
    holes = flight.plan(zone_id, start, end)
    covered: list[tuple[datetime, datetime]] = []
    cursor = start
    for hole_start, hole_end in sorted(holes):
        if hole_start > cursor:
            covered.append((cursor, hole_start))
        cursor = max(cursor, hole_end)
    if cursor < end:
        covered.append((cursor, end))
    return covered


def _label_covered_window(
    flight: "FlightLoader",
    zone_id: str,
    station: Station,
    start: datetime,
    end: datetime,
    spec: DatasetSpec,
) -> list["pd.DataFrame"]:
    """Label one covered range for one station, chunk by chunk."""
    import pandas as pd

    label = spec.label
    lookback = timedelta(seconds=label.label_lookback_seconds)
    chunk = timedelta(hours=spec.chunk_hours)
    out: list["pd.DataFrame"] = []

    cursor = start
    while cursor < end:
        chunk_end = min(cursor + chunk, end)
        moments = [
            moment
            for moment in seconds_between(cursor, chunk_end, spec.stride)
            if moment - lookback >= start
        ]
        if not moments:
            cursor = chunk_end
            continue

        # Read back by the label lookback so the window of the earliest moment
        # is complete; `label_moments` refuses a chunk that falls short.
        flights = flight.load(
            zone_id, min(moments) - lookback, max(moments) + timedelta(seconds=1)
        )
        rotorcraft = _as_targets(flights, label)
        labels = label_moments(moments, flights=rotorcraft, station=station, spec=label)

        any_aircraft = label_moments(
            moments,
            flights=flights,
            station=station,
            spec=replace(label, categories=None, types=None),
        )
        labels["other_aircraft"] = any_aircraft["present"].to_numpy() & ~labels[
            "present"
        ].to_numpy()
        out.append(labels)
        cursor = chunk_end
    return out


def _as_targets(flights: "pd.DataFrame", label: LabelSpec) -> "pd.DataFrame":
    """Narrow a flight frame to target airframes, by airframe not by row.

    `FlightLoader.read(categories=...)` already resolves the category through
    the `aircraft` table, so every row it returns belongs to an airframe whose
    `best_category` is one of those asked for. Stamping that on as a constant
    column is therefore true by construction, and it stops `_occupancy_events`
    falling back to the row-level `category`, which is null on 45% of a
    helicopter's track.
    """
    if label.categories is None:
        return flights
    narrowed = flights
    if "icao_type_code" in narrowed.columns and label.types is not None:
        narrowed = narrowed[narrowed["icao_type_code"].isin(label.types)]
    narrowed = narrowed.copy()
    narrowed["best_category"] = next(iter(label.categories))
    return narrowed


# ------------------------------------------------------------------ sampling


def _select_rows(labelled: "pd.DataFrame", spec: DatasetSpec) -> "pd.DataFrame":
    """All positives, plus a stratified sample of negatives from three sources."""
    import numpy as np
    import pandas as pd

    frame = labelled.copy()
    frame["source"] = "positive"
    positives = frame[frame["present"]].copy()
    if positives.empty or spec.negatives_per_positive is None:
        return positives.reset_index(drop=True)

    guarded = _guard_mask(frame, spec)
    candidates = frame[~frame["present"] & ~guarded].copy()
    if candidates.empty:
        return positives.reset_index(drop=True)

    near = _near_mask(frame, candidates, spec)
    candidates["source"] = np.where(
        near, "near", np.where(candidates["other_aircraft"], "aircraft", "random")
    )

    budget = int(round(len(positives) * spec.negatives_per_positive))
    rng = np.random.default_rng(spec.seed)
    chosen: list["pd.DataFrame"] = [positives]
    for source, weight in spec.negative_mix:
        pool = candidates[candidates["source"] == source]
        want = int(round(budget * weight))
        if pool.empty or want <= 0:
            continue
        chosen.append(_sample(pool, want, positives, spec, rng))
    return pd.concat(chosen, ignore_index=True).sort_values(["station", "moment"]).reset_index(
        drop=True
    )


def _sample(
    pool: "pd.DataFrame",
    want: int,
    positives: "pd.DataFrame",
    spec: DatasetSpec,
    rng: Any,
) -> "pd.DataFrame":
    """Take `want` rows, matching the positives' hour-of-day histogram."""
    import numpy as np
    import pandas as pd

    if not spec.stratify_by_hour or want >= len(pool):
        take = min(want, len(pool))
        return pool.iloc[rng.choice(len(pool), size=take, replace=False)]

    hours = positives["moment"].dt.hour.value_counts(normalize=True)
    picks: list["pd.DataFrame"] = []
    pool_hours = pool["moment"].dt.hour
    for hour, share in hours.items():
        bucket = pool[pool_hours == hour]
        if bucket.empty:
            continue
        take = min(int(round(want * share)), len(bucket))
        if take:
            picks.append(bucket.iloc[rng.choice(len(bucket), size=take, replace=False)])
    if not picks:
        return pool.iloc[rng.choice(len(pool), size=min(want, len(pool)), replace=False)]
    return pd.concat(picks, ignore_index=True)


def _guard_mask(frame: "pd.DataFrame", spec: DatasetSpec):
    """Moments within `guard_seconds` of a positive, per station."""
    import numpy as np

    guard = np.zeros(len(frame), dtype=bool)
    if not spec.guard_seconds:
        return frame["present"].to_numpy()
    window = np.timedelta64(spec.guard_seconds, "s")
    for station, block in frame.groupby("station", sort=False):
        times = block["moment"].to_numpy("datetime64[s]")
        hits = times[block["present"].to_numpy()]
        if not len(hits):
            continue
        near = np.zeros(len(times), dtype=bool)
        for hit in hits:
            near |= (times >= hit - window) & (times <= hit + window)
        guard[frame.index.get_indexer(block.index)] = near
    return guard


def _near_mask(frame: "pd.DataFrame", candidates: "pd.DataFrame", spec: DatasetSpec):
    """Candidates within `near_seconds` of a pass: the temporal hard negatives."""
    import numpy as np

    near = np.zeros(len(candidates), dtype=bool)
    if not spec.near_seconds:
        return near
    window = np.timedelta64(spec.near_seconds, "s")
    positives = frame[frame["present"]]
    for station, block in candidates.groupby("station", sort=False):
        hits = positives.loc[positives["station"] == station, "moment"].to_numpy(
            "datetime64[s]"
        )
        if not len(hits):
            continue
        times = block["moment"].to_numpy("datetime64[s]")
        flags = np.zeros(len(times), dtype=bool)
        for hit in hits:
            flags |= (times >= hit - window) & (times <= hit + window)
        near[candidates.index.get_indexer(block.index)] = flags
    return near


def _sonic_spans(
    rows: "pd.DataFrame", spec: DatasetSpec
) -> dict[str, list[tuple[datetime, datetime]]]:
    """Audio needed for the chosen moments: the union of [n - t + 1, n + 1)."""
    history = timedelta(seconds=spec.label.history_seconds - 1)
    spans: dict[str, list[tuple[datetime, datetime]]] = {}
    for station, block in rows.groupby("station", sort=True):
        intervals = sorted(
            (moment.to_pydatetime() - history, moment.to_pydatetime() + timedelta(seconds=1))
            for moment in block["moment"]
        )
        merged: list[tuple[datetime, datetime]] = []
        for low, high in intervals:
            if merged and low <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], high))
            else:
                merged.append((low, high))
        spans[station] = merged
    return spans


# -------------------------------------------------------------------- writing


def _contiguous_runs(frame: "pd.DataFrame") -> Iterable[tuple[datetime, Any]]:
    """Split a sonic frame into runs of consecutive seconds, as 2-D arrays.

    A run is the unit a training example may be sliced from: a slice that
    crossed a gap would splice together audio from either side of missing time.
    """
    import numpy as np

    if frame.empty:
        return []
    ordered = frame.sort_values("start_time")
    times = ordered["start_time"].to_numpy("datetime64[s]")
    breaks = np.flatnonzero(np.diff(times.astype("int64")) != 1) + 1
    runs = []
    for piece in np.split(np.arange(len(ordered)), breaks):
        if not len(piece):
            continue
        block = ordered.iloc[piece]
        values = np.empty((len(block), VALUES_PER_FRAME), dtype="int64")
        offset = 0
        for series in SERIES:
            stacked = np.stack(
                [
                    cell if cell is not None and not np.isscalar(cell) else np.zeros(0)
                    for cell in block[series]
                ]
            )
            values[:, offset : offset + stacked.shape[1]] = stacked
            offset += stacked.shape[1]
        if offset != VALUES_PER_FRAME:
            raise ValueError(f"expected {VALUES_PER_FRAME} values per frame, assembled {offset}")
        runs.append((block["start_time"].iloc[0].to_pydatetime(), values))
    return runs


def _check_int16(frames: Any) -> None:
    """Refuse to narrow to int16 if that would wrap a value."""
    low, high = int(frames.min()), int(frames.max())
    if low < -32768 or high > 32767:
        raise ValueError(
            f"sonic values span [{low}, {high}], which does not fit int16; "
            f"widen the stored dtype rather than letting it wrap"
        )


def _place_rows_in_segments(
    rows: "pd.DataFrame", segments: "pd.DataFrame", spec: DatasetSpec
) -> "pd.DataFrame":
    """Resolve each moment to (segment_id, offset), dropping those without audio.

    A row survives only when its whole `t`-second history sits inside one
    segment, so `frames[position - t + 1 : position + 1]` is real contiguous
    audio rather than a splice across a gap.
    """
    import numpy as np
    import pandas as pd

    history = spec.label.history_seconds
    placed: list["pd.DataFrame"] = []
    for station, block in rows.groupby("station", sort=False):
        own = segments[segments["station"] == station]
        if own.empty:
            continue
        starts = own["start_time"].to_numpy("datetime64[s]")
        moments = block["moment"].to_numpy("datetime64[s]")
        index = np.searchsorted(starts, moments, side="right") - 1
        valid = index >= 0
        candidate = block[valid].copy()
        index = index[valid]
        offset = (
            candidate["moment"].to_numpy("datetime64[s]").astype("int64")
            - starts[index].astype("int64")
        )
        inside = (offset < own["n_frames"].to_numpy()[index]) & (offset >= history - 1)
        candidate = candidate[inside].copy()
        candidate["segment_id"] = own["segment_id"].to_numpy()[index][inside]
        candidate["offset"] = offset[inside]
        candidate["position"] = own["position"].to_numpy()[index][inside] + offset[inside]
        placed.append(candidate)

    if not placed:
        return rows.iloc[0:0].assign(segment_id=[], offset=[], position=[])
    kept = pd.concat(placed, ignore_index=True)
    dropped = len(rows) - len(kept)
    if dropped:
        log.info("dropped %d of %d rows with no contiguous %ds of audio", dropped, len(rows), history)
    return kept


def _attach_weather(
    rows: "pd.DataFrame",
    meteo: "MeteoLoader",
    zone_id: str,
    registry: "pd.DataFrame",
    start: datetime,
    end: datetime,
) -> "pd.DataFrame":
    """Join the latest weather at or before each moment, nearest grid point.

    No staleness cap: the grid arrives every 15 minutes, and nothing in it moves
    enough over that interval to matter. What does matter is that weather was
    *fetched* -- a row whose nearest reading is days old is a coverage failure,
    so `weather_age_s` is kept to make that visible rather than silent.
    """
    import numpy as np
    import pandas as pd

    if rows.empty:
        return rows
    weather = meteo.load(zone_id, start, end)
    if weather.empty:
        log.warning("no weather in [%s, %s); weather columns will be null", start, end)
        for column in WEATHER_COLUMNS:
            rows[column] = np.nan
        rows["weather_age_s"] = np.nan
        return rows

    out: list["pd.DataFrame"] = []
    for station_name, block in rows.groupby("station", sort=False):
        station = Station.from_registry(registry, station_name)
        grid = weather.dropna(subset=["latitude", "longitude"]).copy()
        grid["_range"] = slant_range_m(station, grid["latitude"], grid["longitude"], 0.0)
        nearest = grid.loc[grid["_range"].idxmin()]
        column_pick = grid[
            (grid["latitude"] == nearest["latitude"]) & (grid["longitude"] == nearest["longitude"])
        ]
        column_pick = column_pick.sort_values("date_time")
        merged = pd.merge_asof(
            block.sort_values("moment"),
            column_pick[["date_time", *WEATHER_COLUMNS]],
            left_on="moment",
            right_on="date_time",
            direction="backward",
        )
        merged["weather_age_s"] = (
            merged["moment"] - merged["date_time"]
        ).dt.total_seconds()
        out.append(merged.drop(columns=["date_time"]))
    return pd.concat(out, ignore_index=True)


def _assign_groups(rows: "pd.DataFrame") -> "pd.DataFrame":
    """The split key: the UTC date.

    Days, not rows or stations. Consecutive seconds share nearly all their
    audio, both stations see the same pass (they are 3.7 km apart, so their 5 km
    balls overlap), and weather is correlated within a day -- splitting by day
    puts all three inside one fold instead of across the boundary.
    """
    if rows.empty:
        return rows
    rows = rows.copy()
    rows["group_day"] = rows["moment"].dt.strftime("%Y-%m-%d")
    return rows


def _writable(rows: "pd.DataFrame") -> "pd.DataFrame":
    """Turn the frozenset columns into lists, which Parquet can store."""
    out = rows.copy()
    for column in ("types", "icao24"):
        if column in out.columns:
            out[column] = out[column].map(lambda value: sorted(value) if value else [])
    return out


def _manifest(
    *,
    name: str,
    zone_id: str,
    station_names: list[str],
    start: datetime,
    end: datetime,
    spec: DatasetSpec,
    rows: "pd.DataFrame",
    frames: Any,
    segments: "pd.DataFrame",
    fetch_sonic: bool,
) -> dict[str, Any]:
    """Everything needed to rebuild this dataset, or to describe it in a paper."""
    types: dict[str, int] = {}
    if "types" in rows.columns:
        for value in rows["types"]:
            for code in value or ():
                types[code] = types.get(code, 0) + 1
    return {
        "name": name,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "zone_id": zone_id,
        "stations": station_names,
        "range": {"start": start.isoformat(), "end": end.isoformat()},
        "spec": {
            "history_seconds": spec.label.history_seconds,
            "offset_seconds": spec.label.offset_seconds,
            "window_seconds": spec.label.window_seconds,
            "radius_m": spec.label.radius_m,
            "categories": sorted(spec.label.categories) if spec.label.categories else None,
            "types": sorted(spec.label.types) if spec.label.types else None,
            "stride": spec.stride,
            "negatives_per_positive": spec.negatives_per_positive,
            "negative_mix": dict(spec.negative_mix),
            "guard_seconds": spec.guard_seconds,
            "near_seconds": spec.near_seconds,
            "stratify_by_hour": spec.stratify_by_hour,
            "seed": spec.seed,
            "fetch_sonic": fetch_sonic,
        },
        "frames": {
            "path": "frames.npy",
            "shape": list(frames.shape),
            "dtype": "int16",
            "values_per_frame": VALUES_PER_FRAME,
            "series_order": list(SERIES),
            "bytes": int(frames.nbytes),
        },
        "counts": {
            "rows": int(len(rows)),
            "positive": int(rows["present"].sum()) if "present" in rows else 0,
            "segments": int(len(segments)),
            "group_days": int(rows["group_day"].nunique()) if "group_day" in rows else 0,
            "by_source": rows["source"].value_counts().to_dict() if "source" in rows else {},
            "by_type": types,
        },
    }


def _git_commit() -> str | None:
    """The checkout that built this, so a dataset is traceable to its code."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _empty_rows() -> "pd.DataFrame":
    import pandas as pd

    from .labelling import LABEL_COLUMNS

    return pd.DataFrame({name: [] for name in (*LABEL_COLUMNS, "source", "other_aircraft")})
