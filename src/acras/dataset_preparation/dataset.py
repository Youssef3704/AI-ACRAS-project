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
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from itertools import accumulate
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence, Iterator

from scipy.ndimage import distance_transform_edt
import pyarrow as pa
import pyarrow.parquet as pq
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

#: Values per second in each series, in `SERIES` order. A frame is their
#: concatenation, so these are also the split points for reading frames.bin
#: back: the reader cannot recover them from the file, which is a flat int16
#: stream, and `VALUES_PER_FRAME` alone does not say where one series ends.
SERIES_WIDTHS = (801, 180, 45, 200, 180, 45)

#: Values per sonic frame, across the six series. The row width of frames.bin.
VALUES_PER_FRAME = sum(SERIES_WIDTHS)  # 1451

#: Where each series sits in a frame, as a half-open column range keyed by name:
#: `frame[..., SERIES_COLUMNS["vlfAzimuth"]]`. The ints are on `.start`/`.stop`
#: for a manifest or a stats artifact.
#:
#: Derived from `SERIES_WIDTHS` rather than written out. A width change shifts
#: every series after it, and a stale literal here would hand a caller its
#: neighbour's data -- a wrong frequency axis, with nothing raising anywhere.
#:
#: The order is `SERIES` order, which is also the layout written to disk:
#:     lfSpectrogram   0:801     lfAzimuth    801:981     lfElevation   981:1026
#:     vlfSpectrogram  1026:1226 vlfAzimuth  1226:1406    vlfElevation 1406:1451
#: Note that `vlfAzimuth` and `vlfElevation` are the final 225 columns, so
#: dropping them (they are identically zero for ACRAS2-8) is a contiguous
#: truncation at 1226 rather than a gather.
SERIES_COLUMNS = {
    name: slice(stop - width, stop)
    for name, width, stop in zip(SERIES, SERIES_WIDTHS, accumulate(SERIES_WIDTHS))
}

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

#: The weather columns that are model *features*, in the order the model sees
#: them. Defined here rather than in `training` so the Dataset that builds the
#: tensor and the normaliser that scales it cannot disagree: `weather_code` is
#: dropped from the *middle* of `WEATHER_COLUMNS`, so a width mismatch would
#: not merely lose a column, it would slide `is_day` onto another column's
#: statistics.
#:
#: `weather_code` is out because a WMO code is nominal -- 61 is not "more" than
#: 3 -- so standardising it is meaningless; it wants a one-hot or an embedding.
#: `weather_age_s` was never a feature: the meteo cadence is 15 minutes and the
#: value does not move enough for its age to carry information.
NORMALIZED_WEATHER_COLUMNS = tuple(c for c in WEATHER_COLUMNS if c != "weather_code")

#: Where a negative came from. Recorded per row so the mix can be audited, and
#: so a model can be evaluated against each kind separately -- the headline
#: number is meaningless if it is carried by easy night-time negatives.
NEGATIVE_SOURCES = ("near", "aircraft", "random")

#: The pool quiet-day negatives come from. Deliberately *not* in
#: `NEGATIVE_SOURCES`: that tuple is the domain of `negative_mix`, whose weights
#: are shares of a per-positive budget, and a quiet day has no positives to take
#: a share of. Its rows sit in the `random` band -- they are infinitely far from
#: any positive -- so `negative_status` stays "random" and only `source` says
#: where they came from, which is what lets them be scored separately.
QUIET_SOURCE = "quiet"

#: Rows buffered before a Parquet row group is flushed. One group per window
#: would give ~8,300 groups of ~300 rows over the full range, which reads 8x
#: slower than ~50 large ones and bloats the footer with per-group metadata.
ROW_GROUP_ROWS = 50_000

#: One row per contiguous run of audio in `frames.bin`.
#:
#: `frames.bin` is a flat (n, VALUES_PER_FRAME) int16 array with no timestamps
#: inside it, so two rows can be neighbours in the file and hours apart in
#: time. This table is the only place that is recorded: within one segment,
#: row k is exactly `start_time + k` seconds, which is what makes
#: `position = segment.position + (moment - segment.start_time)` valid.
#:
#: `start_time` and `n_frames` describe the frames the API actually returned,
#: never the span that was asked for. A missing second splits the run into two
#: segments, which is what keeps the arithmetic above true rather than
#: silently shifting every later frame.
#: `end_time` is the last frame's own second, inclusive, so a segment reads as
#: the closed interval [start_time, end_time] that it is. It is redundant with
#: `start_time + n_frames`, and worth the four bytes: placing a row is then
#: "which interval contains this moment", and checking its history is
#: "moment - t + 1 >= start_time", instead of offset arithmetic that has to be
#: got right in two places.
SEGMENTS_SCHEMA = pa.schema(
    [
        ("segment_id", pa.int32()),
        ("station", pa.string()),
        ("start_time", pa.timestamp("us", tz="UTC")),
        ("end_time", pa.timestamp("us", tz="UTC")),
        ("n_frames", pa.int32()),
        ("position", pa.int64()),
    ]
)

#: One row per training example, declared explicitly rather than inferred.
#:
#: `ParquetWriter` demands an identical schema from every `write_table`, and
#: inference varies with the data: a window where no helicopter flew has an
#: empty `types` in every row and infers `list<null>` instead of
#: `list<string>`, which is rejected -- in the middle of a build, hours into
#: the sonic download. Passing this schema to `Table.from_pandas` casts
#: instead of guessing.
#:
#: Floats are 32-bit throughout: it halves the memory on read and no field
#: here carries more than a few significant digits. Weather is NaN wherever
#: the nearest reading was staler than `weather_max_age_seconds`, so every
#: weather column has to be a float even where the value is a code or a flag.
ROWS_SCHEMA = pa.schema(
    [
        # identity
        ("moment", pa.timestamp("us", tz="UTC")),
        ("station", pa.string()),
        # label
        ("present", pa.bool_()),
        ("types", pa.list_(pa.string())),
        ("icao24", pa.list_(pa.string())),
        ("n_in_ball", pa.int16()),
        ("min_range_m", pa.float32()),
        # provenance: `source` is the pool a row was drawn from, while
        # `negative_status` is the band it sits in. They differ for the
        # aircraft pool, which is drawn from both the near and random bands.
        ("source", pa.string()),
        ("negative_status", pa.string()),
        ("other_aircraft", pa.bool_()),
        # where the audio is. Resolved at build time against SEGMENTS_SCHEMA,
        # with history_seconds of frames guaranteed to precede `position`
        # inside the same segment, so training never checks.
        ("segment_id", pa.int32()),
        ("position", pa.int64()),
        # split key. Grouping by day keeps a helicopter's whole pass, and the
        # negatives sharing its ambient scene, on one side of the split.
        ("group_day", pa.date32()),
        # weather, as of `moment`, never after it
        *((column, pa.float32()) for column in WEATHER_COLUMNS),
        ("weather_age_s", pa.float32()),
    ]
)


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

    #: Negatives taken from days when no target aircraft came near the station.
    #: Such a day yields no positives, so the per-positive budget gives it
    #: nothing and it disappears from the dataset: 151 of the 487 days in the
    #: first build, while ~31% of real days are helicopter-free. A model that
    #: has never seen a quiet day has never seen the commonest day in
    #: deployment. The default is roughly the mean positives per day (357), so
    #: the quota is the same order as a busy day's own contribution.
    #: 0 disables the whole quiet-day pass.
    quiet_day_negatives: int = 360

    #: Length of each contiguous run of quiet-day negatives. The run *count*
    #: follows from the quota, as it does for `negative_block_seconds`:
    #: 360 seconds in runs of 60 is six runs, at six different times of day.
    #:
    #: Longer runs are cheaper per row, because every run also drags in `t`
    #: seconds of history: one run of 360 s costs 1.17x the audio, six of 60 s
    #: cost 1.98x, twelve of 30 s cost 2.97x (0.21 / 0.37 / 0.55 GB over 151
    #: days). Shorter runs buy more distinct ambient scenes, which is the whole
    #: point of these rows, so this is not a knob to minimise.
    quiet_day_block_seconds: int = 60

    #: Weather older than this is written as NaN. Not a freshness filter --
    #: weather barely moves in fifteen minutes, and the cadence is fifteen
    #: minutes. Two hours only catches a real coverage hole, where the nearest
    #: reading is hours or days away and would otherwise be carried in as if
    #: it described the moment.
    weather_max_age_seconds: int = 2 * 60 * 60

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
        if self.quiet_day_negatives < 0:
            raise ValueError("quiet_day_negatives must not be negative")
        if self.quiet_day_block_seconds < 1:
            raise ValueError("quiet_day_block_seconds must be at least 1")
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

    # Chunked for the same reason the build is: one `_label_range` over the
    # whole range is 46M moments. Only four columns are kept per window, since
    # a plan is read for its totals and its spans.
    kept: list["pd.DataFrame"] = []
    spans: dict[str, list[tuple[datetime, datetime]]] = {}
    width = timedelta(hours=spec.chunk_hours)
    for station in targets:
        # Planned the same way the build selects them, or the estimate understates
        # the download by the quiet days' audio -- 35 h at six blocks of 60 s.
        quiet_days, quiet_negatives = _select_quiet_day_negatives(
            flight, zone_id, station, start, end, spec
        )
        if quiet_negatives is not None and not quiet_negatives.empty:
            kept.append(quiet_negatives[["moment", "present", "source", "types"]])
            spans.setdefault(station.name, []).extend(
                _sonic_spans(quiet_negatives, spec)
            )
        for window in _iter_window(start, end, width):
            stop = min(window + width, end)
            if _span_is_entirely_quiet(window, stop, quiet_days):
                continue
            labels = _label_range(flight, zone_id, station, window, stop, spec)
            if labels.empty:
                continue
            near, random_rows, aircraft = (
                _select_negative_rows_while_excluding_too_close_to_positives(
                    labels,
                    spec=spec,
                    start_interval=window,
                    end_interval_datetime=stop,
                )
            )
            positive = labels[
                labels["present"]
                & (labels["moment"] >= window)
                & (labels["moment"] < stop)
            ]
            chosen = pd.concat(
                [
                    near.assign(source="near"),
                    random_rows.assign(source="random"),
                    aircraft.assign(source="aircraft"),
                    positive.assign(source="positive"),
                ],
                ignore_index=True,
                sort=False,
            )
            if quiet_days:
                # Same rule as the build: a quiet day's rows come only from the
                # pre-pass, so a straddling span must not plan them twice.
                chosen = chosen[~chosen["moment"].dt.date.isin(quiet_days)]
            if chosen.empty:
                continue
            kept.append(chosen[["moment", "present", "source", "types"]])
            spans.setdefault(station.name, []).extend(_sonic_spans(chosen, spec))

    if not kept:
        return DatasetPlan(rows=_empty_rows(), sonic_spans={}, counts={"positive": 0})

    rows = pd.concat(kept, ignore_index=True)
    counts = {"positive": int(rows["present"].sum())}
    for source in (*NEGATIVE_SOURCES, QUIET_SOURCE):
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
    # Never plan here. Planning now labels and selects the whole range exactly
    # as this loop does, so doing it implicitly would double the build's work
    # to print one line. Plan when you want the estimate, then pass it.
    if plan is not None:
        log.info("plan: %s", plan.describe())

    target = Path(out_dir) / name
    target.mkdir(parents=True, exist_ok=True)
    log.info(
        "build %s started: %s .. %s, stations %s, fetch_sonic=%s, writing to %s",
        name, start.date(), end.date(), list(station_names), fetch_sonic, target,
    )
    registry = stations.load()

    stations = [Station.from_registry(registry, name) for name in station_names]

    if not stations:
        raise ValueError("station_names must not be empty")

    # One ExitStack rather than nested `with`: a Parquet file whose footer was
    # never written is unreadable, so an unclosed writer loses the whole file
    # and not only the window that raised.
    with ExitStack() as handles:
        frames_file = handles.enter_context(open(target / "frames.bin", "wb"))
        segments_writer = handles.enter_context(
            pq.ParquetWriter(target / "segments.parquet", SEGMENTS_SCHEMA)
        )
        rows_writer = handles.enter_context(
            pq.ParquetWriter(target / "rows.parquet", ROWS_SCHEMA)
        )
        # Rows are buffered across windows; segments are not. One row group per
        # window would leave ~8,300 tiny groups, while segments are few enough
        # that writing them per window costs nothing and makes a crashed build
        # resumable -- without them, frames.bin is audio nothing can interpret.
        pending: list["pd.DataFrame"] = []
        pending_rows = 0
        # Unique across the whole build, not per window, so a segment_id in
        # rows.parquet identifies one run in segments.parquet.
        next_segment_id = 0

        for station in stations:
            span = timedelta(hours=spec.chunk_hours)
            # Before the chunk loop, because a quiet day is a property of a
            # whole day and a chunk is an arbitrary number of hours: asking the
            # chunk instead would read the night of every busy day as quiet.
            quiet_days, quiet_negatives = _select_quiet_day_negatives(
                flight, zone_id, station, start, end, spec
            )
            if quiet_days:
                log.info(
                    "%s: %d quiet day(s) of %d, %d ambient negative(s) selected",
                    station.name,
                    len(quiet_days),
                    (end - start).days,
                    0 if quiet_negatives is None else len(quiet_negatives),
                )
            for current_window in _iter_window(start, end, span):
                #here we make the creation of all the dataset from taking positive labels and their associated negatives
                current_window_start = current_window
                current_window_end = min(current_window + span, end)

                quiet_here = None
                if quiet_negatives is not None:
                    quiet_here = quiet_negatives[
                        (quiet_negatives["moment"] >= current_window_start)
                        & (quiet_negatives["moment"] < current_window_end)
                    ]

                if _span_is_entirely_quiet(current_window_start, current_window_end, quiet_days):
                    # Nothing here to label: no positives by definition, and the
                    # ambient rows were chosen before the loop. Skipping the
                    # labelling is what keeps the pre-pass from doubling the
                    # build's flight work on these days.
                    if quiet_here is None or quiet_here.empty:
                        continue
                    new_labels = quiet_here.copy()
                else:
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

                    # Stamp the pool each row came from while they are still
                    # separate -- after the concat it cannot be recovered, since
                    # `negative_status` records the band and not the pool.
                    new_labels = pd.concat([near_n.assign(source="near"),
                                            random_n.assign(source="random"),
                                            aircraft_n.assign(source="aircraft"),
                                            positive.assign(source="positive")],
                                           ignore_index=True, sort=False)
                    if quiet_days:
                        # A quiet day's rows come from the pre-pass and nowhere
                        # else. Without this a span straddling midnight could
                        # also draw that day's seconds against the neighbouring
                        # day's budget, and emit the same second twice. The drop
                        # happens after selection, not before: the band is a
                        # distance measured along the rows, so removing rows
                        # first would shorten it and over-guard the survivors.
                        new_labels = new_labels[
                            ~new_labels["moment"].dt.date.isin(quiet_days)
                        ]
                        if quiet_here is not None and not quiet_here.empty:
                            new_labels = pd.concat(
                                [new_labels, quiet_here], ignore_index=True, sort=False
                            )
                if new_labels.empty:
                    continue
                new_labels.reset_index(drop=True, inplace=True)
                new_labels.sort_values(by=["moment"], inplace=True)

                weather = meteo.load(scope=zone_id, start=current_window_start - timedelta(seconds=spec.weather_max_age_seconds),
                                     end=current_window_end)

                # then save the weather needed for the dataset in each label point
                with_weather = _attach_weather(new_labels, weather, station=station, spec=spec)

                #then find the sonic spans that we need to save for this dataset
                spans = _sonic_spans(with_weather, spec=spec)

                # Audio before the rows that point into it. A row may only be
                # written once its frames are on disk and their position known;
                # the other order leaves rows referring to audio a crash never
                # wrote, and nothing in the file says which ones.
                written = _write_sonic(
                    sonic,
                    station,
                    spans,
                    frames_file,
                    first_segment_id=next_segment_id,
                    fetch=fetch_sonic,
                )
                next_segment_id += len(written)
                if written:
                    segments_writer.write_table(
                        pa.Table.from_pandas(
                            pd.DataFrame(written),
                            schema=SEGMENTS_SCHEMA,
                            preserve_index=False,
                        )
                    )

                # An NA position means the audio never arrived, or that the
                # row's history would cross a segment boundary. Dropping those
                # here is exactly what lets training slice with no bounds
                # check: every row in the file has its full t seconds.
                placed = _place_rows_in_segments(with_weather, written, spec)
                placed = placed.dropna(subset=["position"])
                if placed.empty:
                    continue
                # The split key. A date and not a timestamp: folds are whole
                # days, so a helicopter's pass and the negatives that share its
                # ambient scene cannot land on opposite sides of a split.
                placed["group_day"] = placed["moment"].dt.date

                # `types` and `icao24` arrive as frozensets, which Parquet has
                # no type for.
                pending.append(_writable(placed))
                pending_rows += len(placed)
                if pending_rows >= ROW_GROUP_ROWS:
                    rows_writer.write_table(
                        pa.Table.from_pandas(
                            pd.concat(pending, ignore_index=True),
                            schema=ROWS_SCHEMA,
                            preserve_index=False,
                        )
                    )
                    pending, pending_rows = [], 0

        # The buffer rarely lands on a boundary, so without this flush the tail
        # is dropped -- and the file would still open and read cleanly, which is
        # the kind of loss nothing surfaces.
        if pending:
            rows_writer.write_table(
                pa.Table.from_pandas(
                    pd.concat(pending, ignore_index=True),
                    schema=ROWS_SCHEMA,
                    preserve_index=False,
                )
            )

    # Described from the files as written, not from what the loop believed it
    # wrote, so the manifest cannot disagree with the dataset it describes.
    rows_written = pq.read_table(target / "rows.parquet").to_pandas()
    segments_written = pq.read_table(target / "segments.parquet").to_pandas()
    n_frames = int(segments_written["n_frames"].sum()) if len(segments_written) else 0

    manifest = _manifest(
        name=name,
        zone_id=zone_id,
        station_names=list(station_names),
        start=start,
        end=end,
        spec=spec,
        rows=rows_written,
        n_frames=n_frames,
        segments=segments_written,
        fetch_sonic=fetch_sonic,
    )
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    log.info(
        "built %s: %d rows (%d positive), %d segments, %d frames, %.2f GB audio",
        name,
        len(rows_written),
        int(rows_written["present"].sum()) if len(rows_written) else 0,
        len(segments_written),
        n_frames,
        n_frames * VALUES_PER_FRAME * 2 / 1e9,
    )

    # Verify before returning, against the files rather than this loop's beliefs.
    # Training slices `frames[position - t + 1 : position + 1]` with no bounds
    # check, so a row whose history reaches past the start of its own segment
    # produces audio that never existed, and nothing downstream would notice.
    # A local import: `verify` reads this module's constants, so importing it at
    # the top would be a cycle.
    from .verify import check_dataset

    problems = check_dataset(target)
    if problems:
        for problem in problems:
            log.error("%s: %s", name, problem)
        raise ValueError(
            f"{name} was written to {target} but violates {len(problems)} invariant(s); "
            f"the first is: {problems[0]}"
        )
    log.info("%s: verified -- every row's history lies inside its own segment", name)
    return manifest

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




def _select_quiet_day_negatives(
    flight: "FlightLoader",
    zone_id: str,
    station: Station,
    start: datetime,
    end: datetime,
    spec: DatasetSpec,
) -> tuple[set, "pd.DataFrame | None"]:
    """Ambient negatives from the days no target aircraft came near the station.

    Returns the quiet days and the rows chosen on them, or `(set(), None)` when
    the pass is disabled or nothing qualified.

    **Chunked at exactly one day**, whatever `chunk_hours` says. Two reasons:
    "was it quiet" is a question about a whole day, and a day of labels is about
    95 MiB while the whole range is 50 GiB -- the same constraint that makes the
    build stream. Only the sampled rows are kept, 151 x 360 = ~31 MiB, so the
    day's labels are discarded as soon as its verdict is known.

    A day counts as quiet only when the *extended* labelled frame holds no
    positive, so a pass ten minutes into the next day disqualifies it. That is
    the conservative direction on purpose: calling a day quiet when a helicopter
    was in earshot would write un-heard audio as a confirmed negative, which is
    the same error as treating un-fetched time as empty sky.

    `other_aircraft` seconds are left out, so these rows are ambient rather than
    fixed-wing -- the `aircraft` pool already exists for that, and it is drawn
    against positives these days do not have. Filtering them leaves holes, so a
    run can straddle one and cover two stretches of time; `_sonic_spans` merges
    real intervals rather than row counts, so that is harmless.

    The quota is taken through `_pick_negatives_within_group_by_stratum` with a
    longer `block_seconds`, so there is no second sampler to keep in step.
    """
    import pandas as pd

    if not spec.quiet_day_negatives:
        return set(), None

    quiet: set = set()
    kept: list["pd.DataFrame"] = []
    total_days = -(-(end - start) // timedelta(days=1))  # ceiling
    log.info(
        "%s: quiet-day pre-pass started, labelling %d day(s) from %s to %s",
        station.name, total_days, start.date(), end.date(),
    )
    for day_number, day_start in enumerate(
        _iter_window(start, end, timedelta(days=1)), start=1
    ):
        log.info(
            "%s: quiet-day pre-pass day %d/%d (%s), %d quiet so far",
            station.name, day_number, total_days, day_start.date(), len(quiet),
        )
        day_end = min(day_start + timedelta(days=1), end)
        labels = _label_range(flight, zone_id, station, day_start, day_end, spec)
        if labels.empty or labels["present"].any():
            continue
        inside = labels[(labels["moment"] >= day_start) & (labels["moment"] < day_end)]
        ambient = inside[~inside["other_aircraft"].astype(bool)]
        # Sorted for the same reason as in the negative selector: the sampler
        # reads adjacent rows as adjacent seconds, which is what makes a run
        # share its audio history.
        ambient = ambient.sort_values("moment", kind="stable")
        if ambient.empty:
            continue
        quiet.add(day_start.date())
        picked = _pick_negatives_within_group_by_stratum(
            ambient,
            spec.quiet_day_negatives,
            spec,
            block_seconds=spec.quiet_day_block_seconds,
        )
        if not picked.empty:
            kept.append(picked.assign(negative_status="random", source=QUIET_SOURCE))

    log.info(
        "%s: quiet-day pre-pass done, %d quiet day(s) of %d",
        station.name, len(quiet), total_days,
    )
    if not kept:
        return quiet, None
    return quiet, pd.concat(kept, ignore_index=True, sort=False)


def _span_is_entirely_quiet(start: datetime, end: datetime, quiet_days: set) -> bool:
    """True when every UTC day the half-open span touches was quiet.

    `chunk_hours` is arbitrary, so a span can sit inside one day, straddle two,
    or cover several. Only when all of them are quiet can the chunk skip
    labelling altogether -- there are no positives to find and its rows were
    already chosen by the pre-pass. A span that straddles keeps labelling, and
    drops the quiet days' own seconds from what it selects, so no second is
    chosen twice.
    """
    if not quiet_days or end <= start:
        return False
    day = start.date()
    # end is exclusive: a span ending at midnight does not touch the next day.
    last = (end - timedelta(microseconds=1)).date()
    while day <= last:
        if day not in quiet_days:
            return False
        day += timedelta(days=1)
    return True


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

    # Keep the range asked for: it is the coverage, and the frames themselves
    # cannot report it. `_as_targets` filters to rotorcraft, which drops most
    # rows and all of them on a quiet night.
    loaded_from, loaded_to = moments[0] - lookback, moments[-1]
    flights = flight.load(zone_id, loaded_from, loaded_to)

    labels = label_moments(
        moments,
        flights=_as_targets(flights, label),
        station=station,
        spec=label,
        covered_from=loaded_from,
        covered_to=loaded_to,
    )

    any_aircraft = label_moments(
        moments,
        flights=flights,
        station=station,
        # `assume_ground_altitude` here and never for the positives. This pass
        # feeds `other_aircraft` only, and treating an unknown altitude as zero
        # makes the slant range equal the horizontal one -- a lower bound on
        # the true distance, so the aircraft is more readily judged inside the
        # ball. That errs toward marking a moment `other_aircraft`, which keeps
        # it out of the random pool. The same assumption on the positive pass
        # would instead invent helicopters overhead.
        spec=replace(label, categories=None, types=None, assume_ground_altitude=True),
        covered_from=loaded_from,
        covered_to=loaded_to,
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
        .copy()
    )
    # Both keys to the same tz object. Postgres hands back `Etc/UTC` and the
    # labels carry pandas' `UTC`; they are the same instant but `merge_asof`
    # compares the dtypes and refuses the join.
    grid["date_time"] = pd.to_datetime(grid["date_time"], utc=True)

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
    block_seconds: int | None = None,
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
    # `block_seconds` overrides `spec.negative_block_seconds` for one call. The
    # 20 s default is tuned for runs sitting beside a pass; quiet days want
    # longer ones, because each run also drags in `t` seconds of history and
    # short runs are then mostly overhead.
    per_run = max(1, (block_seconds or spec.negative_block_seconds) // spec.stride)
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
) -> list[tuple[datetime, datetime]]:
    """Audio needed for the chosen moments: the union of [n - t + 1, n + 1)."""
    history = timedelta(seconds=spec.label.history_seconds - 1)
    spans: dict[str, list[tuple[datetime, datetime]]] = {}
    intervals = sorted(
        (moment.to_pydatetime() - history, moment.to_pydatetime() + timedelta(seconds=1))
        for moment in rows["moment"]
    )
    merged: list[tuple[datetime, datetime]] = []
    for low, high in intervals:
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return merged


# -------------------------------------------------------------------- writing


def _write_sonic(
    sonic: "SonicLoader",
    station: Station,
    spans: Sequence[tuple[datetime, datetime]],
    frames_file: Any,
    first_segment_id: int,
    fetch: bool,
) -> list[dict[str, Any]]:
    """Append each span's audio to `frames_file`, a segment per contiguous run.

    Returns the segment rows written, shaped for `SEGMENTS_SCHEMA`. The
    position of each run is read back from the file rather than counted, so
    the two can never disagree: a drifted counter would hand a row somebody
    else's audio, and nothing downstream could detect it.

    Runs are cut where the **returned** timestamps stop being one second
    apart, never where the requested span ends. Inside a segment row k is
    exactly `start_time + k` seconds, and that is the whole basis of
    `position = segment.position + (moment - segment.start_time)`. Trusting
    the request instead would, on a single missing second, shift every later
    frame of the hour against its label -- silently, since the audio still
    looks like audio.

    A frame the loader returns with any series missing is dropped. It cannot
    be assembled into VALUES_PER_FRAME values, and padding the hole with
    zeros would read as silence in that band; dropping splits the run, and
    the history guard then refuses to slice across it.
    """
    import pandas as pd

    frame_bytes = VALUES_PER_FRAME * 2
    segments: list[dict[str, Any]] = []

    for span_start, span_end in spans:
        source = sonic.load if fetch else sonic.read
        frame = source(station.name, span_start, span_end)
        if frame.empty:
            log.warning(
                "%s %s..%s: no audio returned", station.name, span_start, span_end
            )
            continue
        returned = len(frame)
        absent = [series for series in SERIES if frame[series].isna().all()]
        frame = (
            frame.dropna(subset=list(SERIES))
            # A duplicate start_time would diff to zero and be read as a gap.
            # The manifest already excludes superseded hours, so this is a
            # belt-and-braces guard rather than an expected case.
            .drop_duplicates(subset="start_time")
            .sort_values("start_time")
        )
        # Say so. Dropping an unassemblable frame is right, but silence here is
        # what let a build download for 42 days, report success per window, and
        # leave frames.bin at zero bytes: before 2025-08-07 only the three `lf`
        # series exist, so every frame of those months fails this filter.
        if frame.empty:
            log.warning(
                "%s %s..%s: all %d frames unusable%s",
                station.name,
                span_start,
                span_end,
                returned,
                f"; absent for the whole span: {', '.join(absent)}" if absent else "",
            )
            continue
        if returned - len(frame) > returned // 10:
            log.warning(
                "%s %s..%s: kept %d of %d frames%s",
                station.name,
                span_start,
                span_end,
                len(frame),
                returned,
                f"; absent: {', '.join(absent)}" if absent else "",
            )

        # One conversion per series rather than per frame: ~6x fewer Python
        # round trips, and it raises rather than padding if a series comes
        # back at an unexpected width.
        values = np.hstack(
            [np.asarray(frame[series].tolist(), dtype="int64") for series in SERIES]
        )
        if values.shape[1] != VALUES_PER_FRAME:
            raise ValueError(
                f"{station.name} {span_start:%Y-%m-%dT%H:%M:%SZ}: assembled "
                f"{values.shape[1]} values per frame, expected {VALUES_PER_FRAME}; "
                f"the series widths have changed and VALUES_PER_FRAME with them"
            )
        _check_int16(values)
        values = values.astype("int16")

        stamps = frame["start_time"].to_numpy()
        steps = np.diff(stamps).astype("timedelta64[s]").astype("int64")
        for run in np.split(np.arange(len(frame)), np.flatnonzero(steps != 1) + 1):
            position = frames_file.tell() // frame_bytes
            frames_file.write(values[run].tobytes())
            segments.append(
                {
                    "segment_id": first_segment_id + len(segments),
                    "station": station.name,
                    "start_time": pd.Timestamp(stamps[run[0]]),
                    # inclusive: the last frame's own second, not one past it
                    "end_time": pd.Timestamp(stamps[run[-1]]),
                    "n_frames": len(run),
                    "position": position,
                }
            )

    return segments


def _place_rows_in_segments(
    rows: "pd.DataFrame",
    segments: Sequence[Mapping[str, Any]],
    spec: DatasetSpec,
) -> "pd.DataFrame":
    """Add `segment_id` and `position`, left NA where the audio is not there.

    Each segment is the closed interval [start_time, end_time], so placing a
    row is just finding the interval that contains its moment -- one
    `IntervalIndex.get_indexer` call, which answers -1 for a moment in a gap
    between segments.

    A row also needs its whole history inside that same interval, which is
    `moment - (t - 1) >= start_time`. Without that test
    `frames[p - t + 1 : p + 1]` reaches past the segment's first frame and
    splices in whatever run precedes it in the file -- possibly hours or a
    different day away. The slice would still have the right shape and still
    look like audio, so nothing downstream could catch it.

    Rows failing either test keep NA, for the caller to drop. They are rare by
    construction: spans are cut as [n - t + 1, n + 1), so the earliest moment
    of a span sits at exactly offset t - 1 and passes. What fails is a span
    the API split by dropping a second.
    """
    import pandas as pd

    out = rows.copy()
    out["segment_id"] = pd.array([pd.NA] * len(out), dtype="Int32")
    out["position"] = pd.array([pd.NA] * len(out), dtype="Int64")
    if out.empty or not segments:
        return out

    frame = pd.DataFrame(list(segments)).sort_values("start_time")
    # One station only: two stations' segments interleave in time, and a row
    # could then be placed against the other station's audio.
    stations = set(frame["station"]) | set(rows["station"].unique())
    if len(stations) > 1:
        raise ValueError(
            f"_place_rows_in_segments takes one station at a time, got {sorted(stations)}"
        )

    # `dtype=` is not decoration: `.to_numpy()` on a tz-aware column returns
    # dtype=object, an array of Timestamp. The arithmetic below then runs as a
    # Python loop per row, and subtracting a datetime64 from it raises outright.
    starts = frame["start_time"].to_numpy(dtype="datetime64[ns]")
    moments = pd.DatetimeIndex(out["moment"]).to_numpy(dtype="datetime64[ns]")

    intervals = pd.IntervalIndex.from_arrays(
        frame["start_time"], frame["end_time"], closed="both"
    )
    which = intervals.get_indexer(out["moment"])  # row number in `frame`, or -1

    # Two steps, because -1 is a legal numpy index meaning "the last element".
    # As one expression, `starts[which]` would test a gap row against the final
    # segment and could pass it, giving the row audio from another hour.
    history_start = moments - np.timedelta64(spec.label.history_seconds - 1, "s")
    found = which >= 0
    keep = found.copy()
    keep[found] = history_start[found] >= starts[which[found]]

    # Where the row's own frame sits: the first frame of its segment, plus the
    # number of seconds the moment falls into that segment.
    chosen = which[keep]
    into_segment = (
        (moments[keep] - starts[chosen]).astype("timedelta64[s]").astype("int64")
    )
    # numpy on the right of `.loc`, never a Series: pandas aligns a Series on
    # its index rather than by position, and would write NA throughout.
    out.loc[keep, "segment_id"] = frame["segment_id"].to_numpy()[chosen]
    out.loc[keep, "position"] = frame["position"].to_numpy()[chosen] + into_segment
    return out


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
            # `is not None` rather than truthiness, for the same reason as in
            # `_manifest`: these cells hold frozensets on the way out but numpy
            # arrays on the way back in, and bool(array) raises on two entries.
            out[column] = out[column].map(
                lambda value: sorted(value) if value is not None else []
            )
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
    n_frames: int,
    segments: "pd.DataFrame",
    fetch_sonic: bool,
) -> dict[str, Any]:
    """Everything needed to rebuild this dataset, or to describe it in a paper."""
    types: dict[str, int] = {}
    if "types" in rows.columns:
        for value in rows["types"]:
            # `is not None`, never truthiness: a parquet list<string> column
            # round-trips as a numpy array per cell, and bool(array) raises as
            # soon as a cell holds two codes -- a moment with two rotorcraft
            # types in the ball at once, which only shows up over a long range.
            if value is None:
                continue
            for code in value:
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
            "negative_block_seconds": spec.negative_block_seconds,
            "quiet_day_negatives": spec.quiet_day_negatives,
            "quiet_day_block_seconds": spec.quiet_day_block_seconds,
            "weather_max_age_seconds": spec.weather_max_age_seconds,
            "chunk_hours": spec.chunk_hours,
            "seed": spec.seed,
            "fetch_sonic": fetch_sonic,
        },
        "frames": {
            "path": "frames.bin",
            "shape": [int(n_frames), VALUES_PER_FRAME],
            "dtype": "int16",
            "values_per_frame": VALUES_PER_FRAME,
            "series_order": list(SERIES),
            "bytes": int(n_frames) * VALUES_PER_FRAME * 2,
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
