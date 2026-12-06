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
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence, Iterator

from scipy.ndimage import distance_transform_edt
import numpy as np
from ..extractors.base import iter_windows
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
    import numpy as np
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

    #: Negatives are drawn as contiguous runs this long rather than as
    #: isolated seconds. Every moment carries `t` seconds of audio history,
    #: and scattered seconds share none of theirs: 1,910 scattered negatives
    #: a day need the whole day downloaded (252 GiB over the range, both
    #: stations), the same number in 20 s runs needs 9% of it (23 GiB).
    #: Within a run the rows are views of one ambient scene, which is the
    #: trade -- 20 s still leaves ~95 independent scenes a day.
    negative_block_seconds: int = 20

    #: Weather older than this is written as NaN. Not a freshness filter --
    #: weather barely moves in fifteen minutes, and the cadence is fifteen
    #: minutes. Two hours only catches a real coverage hole, where the nearest
    #: reading is hours or days away and would otherwise be carried in as if
    #: it described the moment.
    weather_max_age_seconds: int = 2 * 60 * 60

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
        if self.weather_max_age_seconds < 0:
            raise ValueError("weather_max_age_seconds must not be negative")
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
    """Choose the dataset's moments from flight data. No **sonic** is fetched.

    Labels every candidate second in every station's ball, then keeps all the
    positives and a stratified sample of negatives. Returns the chosen moments
    and the sonic spans they imply, so that download can be sized before it is
    started.

    Flight data it needs but does not have, it fetches: `FlightLoader.load()`
    fills its own holes, so there is nothing to run by hand first and the range
    is covered by construction once this returns. That is also what makes the
    negatives honest -- a negative asserts "no target here", which is only true
    of time somebody looked at, and after loading, all of it has been.

    Cheap relative to building, not absolute: flight is ~4.3 MB/hour for a whole
    zone against ~25.6 MB/hour for one station's sonic, and it is the index the
    sonic selection is derived from, so it has to exist either way.
    """
    import pandas as pd

    spec = spec or DatasetSpec()
    registry = stations.load()
    targets = [Station.from_registry(registry, name) for name in station_names]
    if not targets:
        raise ValueError("station_names must not be empty")

    labelled: list["pd.DataFrame"] = []
    for station in targets:
        labelled.extend(_label_range(flight, zone_id, station, start, end, spec))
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

    stations = [Station.from_registry(registry, name) for name in station_names]

    if not stations:
        raise ValueError("station_names must not be empty")
    for station in stations:
        span = timedelta(hours=spec.chunk_hours)
        for current_window in _iter_window(start, end, span):
            #here we make the creation of all the dataset from taking positive labels and their associated negatives
            current_window_start = current_window
            current_window_end = min(current_window + span, end)
            #label the flights and find the required random negatives.
            label_ranges = _label_range(flight, zone_id=zone_id, station=station, start=current_window_start, end=current_window_end, spec=spec)

            #exclude columns that are negative next to the positive ones to avoid the model forcing to learn a helicopter that is just 5m away which is still audible
            #now find corresponding negative labels in the three categories near/aircraft/random
            near_n, random_n, aircraft_n = _select_negative_rows_while_excluding_too_close_to_positives(label_ranges,
                                                                                                  spec=spec,
                                                                                                  start_interval=current_window_start,
                                                                                                  end_interval_datetime=current_window_end)
            positive = label_ranges[label_ranges["present"]
                                    & (label_ranges["moment"] >= current_window_start)
                                    & (label_ranges["moment"] < current_window_end)]

            new_labels = pd.concat([near_n, random_n, aircraft_n, positive], ignore_index=True, sort=False)
            new_labels.reset_index(drop=True, inplace=True)
            new_labels.sort_values(by=["moment"], inplace=True)

            weather = meteo.load(scope=zone_id, start=current_window_start - timedelta(seconds=spec.weather_max_age_seconds),
                                 end=current_window_end)

            # then save the weather needed for the dataset in each label point
            with_weather = _attach_weather(new_labels, weather, station=station, spec=spec)


            #then find the sonic span that we need to save for this dataset

def _select_negative_rows_while_excluding_too_close_to_positives(labels: "pd.DataFrame",
                                                                 spec: DatasetSpec,
                                                                 start_interval: datetime,
                                                                 end_interval_datetime) -> tuple["pd.DataFrame", "pd.DataFrame", "pd.DataFrame"]:
    # One station at a time: edt measures along the array, so two stations
    # stacked here would let one station's positive shorten the other's
    # distance.
    present = labels["present"].to_numpy(dtype=bool)

    if present.any():
        dist = distance_transform_edt(~present) * spec.stride
    else:
        # edt on an all-False array counts up from the edge (1, 2, 3, ...)
        # rather than returning infinity, which would guard the first
        # guard_seconds of a helicopter-free chunk for no reason.
        dist = np.full(len(present), np.inf)

    #now select the kinds positive/excluded/near/random
    # present first, or a positive (dist == 0) is called excluded and the
    # column can no longer tell "is a helicopter" from "too close to one"
    selection = np.select(
        [present, dist <= spec.guard_seconds, dist <= spec.near_seconds],
        ["positive", "excluded", "near"], "random")

    labels = labels.assign(negative_status=selection)

    # labels spans [start - M, end + M) so the distance above is exact for
    # every row we keep. The overlap was context only: drawing a negative
    # from it would have the neighbouring chunk emit that second again.
    labels = labels[(labels["moment"] >= start_interval)
                    & (labels["moment"] < end_interval_datetime)]

    # Sorted explicitly, because the stratum sampler reads *adjacent rows* as
    # adjacent seconds: that is what makes a run share its audio history. The
    # masks below preserve whatever order arrives, so relying on label_moments
    # to have ordered them would make the guarantee incidental.
    labels = labels.sort_values("moment", kind="stable")

    #select based on how much positives we have on that interval we select positive * negatives per positive * the rate of each category

    positives = labels["present"].sum()
    near_length = int(positives * spec.negatives_per_positive * spec.negative_mix[0][1])
    different_aircraft_length = int(positives * spec.negatives_per_positive * spec.negative_mix[1][1])
    random_length = int(positives * spec.negatives_per_positive * spec.negative_mix[2][1])

    near = labels[(labels["negative_status"] == "near") & (labels["other_aircraft"] == False)]
    random_rows = labels[(labels["negative_status"] == "random") & (labels["other_aircraft"] == False)]
    # a fixed-wing within near_seconds of a helicopter is still a fixed-wing
    # example, so take these from either band instead of only from random
    aircraft = labels[labels["negative_status"].isin(("near", "random"))
                      & (labels["other_aircraft"] == True)]

    # Drawn as contiguous runs, not as isolated seconds: every moment carries
    # `t` seconds of audio history, and scattered moments share none of theirs,
    # so the union of their histories saturates the day. See the sampler.
    pick = _pick_negatives_within_group_by_stratum
    return (pick(near, near_length, spec),
            pick(random_rows, random_length, spec),
            pick(aircraft, different_aircraft_length, spec))




def _iter_window(start: datetime, end: datetime, span: timedelta) -> Iterator[datetime]:
    cur = start
    while cur < end:
        yield cur
        cur += span


# ----------------------------------------------------------------- labelling


def _label_range(
    flight: "FlightLoader",
    zone_id: str,
    station: Station,
    start: datetime,
    end: datetime,
    spec: DatasetSpec,
) -> "pd.DataFrame":
    """Label every candidate second in [start - M, end + M) for one station, in chunks.

    Walks the range at a time:

      1. lists the candidate moments -- every `stride`-th second;
      2. loads that chunk's flight data through the loader, which downloads
         whatever is missing, so nothing has to be backfilled by hand;
      3. labels the moments against the target airframes;
      4. labels them a second time with every airframe (`categories=None`), and
         keeps the difference as `other_aircraft` -- moments where something was
         in the ball but not a target. Those are the fixed-wing hard negatives,
         and without them a model learns "aircraft" rather than "helicopter".

    `M` is how far anything about a row reaches back or forward beyond it:

      - `excluded` reaches `guard_seconds`, `near` reaches `near_seconds`.
        Both are distances to the nearest positive, and a distance measured
        near the edge of an array only counts positives *inside* it, so a row
        is trustworthy for thresholds up to its distance from the edge.
      - a row's sonic history reaches `t` seconds back.

    Labelling `M` either side and emitting only [start, end) therefore makes
    every annotation exact for every row kept. The overlap is context: the
    caller must drop it, or the neighbouring chunk emits those seconds a
    second time. At day-sized chunks it costs ~1.4% extra labelling.

    The flight load additionally starts `o + d` before the first moment, so
    that moment's label window is complete -- `label_moments` raises rather
    than labelling from truncated evidence. It stops *at* the last moment:
    labels look strictly backward, over emissions in [n-o-d, n-o], so no
    flight data after the last moment can change any label.
    """
    label = spec.label
    lookback = timedelta(seconds=label.label_lookback_seconds)

    M = timedelta(
        seconds=max(spec.guard_seconds, spec.near_seconds, label.history_seconds)
    )

    moments = seconds_between(start - M, end + M, spec.stride)

    flights = flight.load(zone_id, moments[0] - lookback, moments[-1])

    labels = label_moments(
        moments, flights=_as_targets(flights, label), station=station, spec=label
    )

    any_aircraft = label_moments(
        moments,
        flights=flights,
        station=station,
        spec=replace(label, categories=None, types=None),
    )
    labels["other_aircraft"] = (
            any_aircraft["present"].to_numpy() & ~labels["present"].to_numpy()
    )

    return labels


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


def _attach_weather(
    rows: "pd.DataFrame",
    weather: "pd.DataFrame",
    station: Station,
    spec: DatasetSpec,
) -> "pd.DataFrame":
    """Carry the most recent weather at or before each row's moment.

    An as-of join, backward only, so a row never sees a reading taken after
    it -- the same no-lookahead rule the labels follow.

    `weather_age_s` records how old the reading was. Readings older than
    `spec.weather_max_age_seconds` become NaN instead of being dropped: a
    weather hole should cost one feature, not the whole example, and the
    model can be given the age so it knows when the feature is absent.

    The zone's weather arrives as a 5x5 grid sharing one `date_time`, so a
    grid point has to be chosen before joining. `merge_asof` matches a single
    row, and left to itself takes an arbitrary point -- a different one from
    row to row, silently, which is why this is not left to it.
    """
    import pandas as pd

    out = rows.sort_values("moment", kind="stable").copy()
    nan = np.float32("nan")
    for column in (*WEATHER_COLUMNS, "weather_age_s"):
        out[column] = nan

    grid = weather
    if len(grid) and "success" in grid.columns:
        grid = grid[grid["success"] != False]  # noqa: E712
    if not len(grid) or not len(out):
        return out

    # nearest grid point to the station, then one reading per timestamp
    if {"latitude", "longitude"}.issubset(grid.columns):
        offset = np.hypot(
            grid["latitude"].to_numpy(dtype="float64") - station.latitude,
            grid["longitude"].to_numpy(dtype="float64") - station.longitude,
        )
        grid = grid[offset == offset.min()]
    grid = (
        grid.sort_values("date_time")
        .drop_duplicates("date_time", keep="last")
        .loc[:, ["date_time", *WEATHER_COLUMNS]]
    )

    joined = pd.merge_asof(
        out[["moment"]].reset_index(drop=True),
        grid.reset_index(drop=True),
        left_on="moment",
        right_on="date_time",
        direction="backward",
    )
    age = (joined["moment"] - joined["date_time"]).dt.total_seconds().to_numpy()
    # NaN age means no reading at all before this moment, which is as stale as
    # it gets; the comparison is false either way, so no special case.
    fresh = age <= spec.weather_max_age_seconds

    for column in WEATHER_COLUMNS:
        values = pd.to_numeric(joined[column], errors="coerce").to_numpy(dtype="float32")
        out[column] = np.where(fresh, values, nan)
    out["weather_age_s"] = np.where(fresh, age, np.nan).astype("float32")
    return out


# ------------------------------------------------------------------ sampling

def _pick_negatives_within_group_by_stratum(
    negatives_of_that_group: "pd.DataFrame",
    negatives_needed_in_that_group: int,
    spec: DatasetSpec,
) -> "pd.DataFrame":
    """Take the needed negatives as contiguous runs, one run per stratum.

    Contiguity is the whole point: a moment carries `t` seconds of audio
    history, scattered moments share none of theirs, and the union of their
    histories saturates the day. Runs share almost all of theirs, which is
    the difference between downloading 252 GiB and 23 GiB.

    Strata are counted in **row positions**, not index labels. This frame
    holds only the eligible rows, so its index has holes wherever a positive
    or a guarded second was dropped: `max - min + 1` overstates the row count
    and label arithmetic walks off the end of the frame. Positions also make
    the runs disjoint by construction, since run `b` stays inside stratum
    `b`.

    A run of consecutive rows can still straddle a hole and so cover two
    stretches of time rather than one. That is harmless -- `_sonic_spans`
    merges real intervals, not row counts -- it just shares slightly less
    history than a clean run would.
    """
    per_run = max(1, spec.negative_block_seconds // spec.stride)
    total = len(negatives_of_that_group)
    needed = min(int(negatives_needed_in_that_group), total)
    if needed <= 0:
        return negatives_of_that_group.iloc[:0]
    if total <= per_run:
        # fewer eligible rows than one run: take them all, up to what is owed
        return negatives_of_that_group.iloc[:needed]

    # Round the run count up so the strata cover `needed`, and cap it so the
    # runs fit without overlapping. Integer division then makes every stratum
    # at least `per_run` wide, which is what lets the offset be drawn without
    # any clamping below.
    n_strata = min(-(-needed // per_run), total // per_run)
    stratum = total // n_strata

    rng = np.random.default_rng(spec.seed)
    positions: list[int] = []
    for b in range(n_strata):
        start = b * stratum + int(rng.integers(0, stratum - per_run + 1))
        positions.extend(range(start, start + per_run))

    # The loop normally overshoots, since n_strata was rounded up. It falls
    # short only when the cap bit -- `needed` close to the whole supply, so
    # n_strata is limited by how many runs fit rather than by what is owed.
    # The rows past the last stratum are a contiguous run themselves, so they
    # close the gap without scattering anything.
    if len(positions) < needed:
        positions.extend(range(n_strata * stratum, total))

    # Trim the overshoot off the last run rather than shaving a share off
    # every one: one stratum of a hundred ends up short, which is cheaper to
    # read than spreading the remainder across all of them.
    return negatives_of_that_group.iloc[positions[:needed]]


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


def _check_int16(frames: Any) -> None:
    """Refuse to narrow to int16 if that would wrap a value."""
    low, high = int(frames.min()), int(frames.max())
    if low < -32768 or high > 32767:
        raise ValueError(
            f"sonic values span [{low}, {high}], which does not fit int16; "
            f"widen the stored dtype rather than letting it wrap"
        )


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
