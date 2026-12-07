"""The writing half of dataset preparation: audio to disk, rows to positions.

Offline and synthetic. No API, no database, no sonic download -- the loader is
a stub that returns whatever a test asks for, including the awkward cases the
real API produces (a dropped second, a series missing for one frame).

The invariant under test throughout is the one training depends on: a row in
`rows.parquet` can be sliced as `frames[position - t + 1 : position + 1]` with
no bounds check and no segment lookup, and get exactly its own `t` seconds.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from acras.dataset_preparation.dataset import (
    ROWS_SCHEMA,
    SEGMENTS_SCHEMA,
    VALUES_PER_FRAME,
    DatasetSpec,
    _place_rows_in_segments,
    _sonic_spans,
    _write_sonic,
    _writable,
)
from acras.dataset_preparation.labelling import LabelSpec, Station, label_moments
from acras.extractors.sonic import SERIES

STATION = Station(name="ACRAS2-8", latitude=46.30770, longitude=6.18244)
WIDTHS = {"lfSpectrogram": 801, "lfAzimuth": 180, "lfElevation": 45,
          "vlfSpectrogram": 200, "vlfAzimuth": 180, "vlfElevation": 45}
T = 20                                   # history_seconds; must exceed o+d=15
SPEC = DatasetSpec(label=LabelSpec(history_seconds=T))


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)


class FakeSonic:
    """Returns one frame per second of the requested range.

    Each frame is filled with `second % 32000` so a frame can be traced back to
    the second it represents after it lands in the file.
    """

    def __init__(self, *, drop_seconds=(), null_series_at=None, widths=None,
                 huge=False, empty=False):
        self.drop = {at(s) if isinstance(s, str) else s for s in drop_seconds}
        self.null_series_at = null_series_at
        self.widths = widths or WIDTHS
        self.huge = huge
        self.empty = empty
        self.read_calls: list[tuple[datetime, datetime]] = []
        self.load_calls: list[tuple[datetime, datetime]] = []

    def _frame(self, start, end):
        stamps = pd.date_range(start, end, freq="1s", inclusive="left", tz="UTC")
        stamps = pd.DatetimeIndex([s for s in stamps if s.to_pydatetime() not in self.drop])
        if self.empty or len(stamps) == 0:
            return pd.DataFrame(columns=["start_time", *SERIES])
        data: dict = {"start_time": stamps}
        fill = 40000 if self.huge else 0
        for series in SERIES:
            width = self.widths[series]
            column = []
            for stamp in stamps:
                if self.null_series_at is not None and stamp == at(self.null_series_at) \
                        and series == SERIES[0]:
                    column.append(np.nan)          # the loader's "missing cell"
                else:
                    value = fill or int(stamp.timestamp()) % 32000
                    column.append(np.full(width, value, dtype="int64"))
            data[series] = column
        return pd.DataFrame(data)

    def read(self, name, start, end):
        self.read_calls.append((start, end))
        return self._frame(start, end)

    def load(self, name, start, end):
        self.load_calls.append((start, end))
        return self._frame(start, end)


def write(tmp_path, sonic, spans, *, first_segment_id=0, fetch=False, mode="wb"):
    with open(tmp_path / "frames.bin", mode) as handle:
        return _write_sonic(sonic, STATION, spans, handle,
                            first_segment_id=first_segment_id, fetch=fetch)


def frames_of(tmp_path, segments):
    total = sum(segment["n_frames"] for segment in segments)
    return np.memmap(tmp_path / "frames.bin", dtype="int16", mode="r",
                     shape=(total, VALUES_PER_FRAME))


# --------------------------------------------------------------- _write_sonic


def test_position_is_the_files_own_offset(tmp_path):
    """Positions come from the file, so they cannot drift from its contents."""
    spans = [(at("2025-08-08 10:00:00"), at("2025-08-08 10:00:12")),
             (at("2025-08-08 11:00:00"), at("2025-08-08 11:00:07"))]
    segments = write(tmp_path, FakeSonic(), spans)

    assert [s["n_frames"] for s in segments] == [12, 7]
    assert [s["position"] for s in segments] == [0, 12]
    assert (tmp_path / "frames.bin").stat().st_size == 19 * VALUES_PER_FRAME * 2


def test_segment_ids_continue_from_the_caller(tmp_path):
    spans = [(at("2025-08-08 10:00:00"), at("2025-08-08 10:00:05"))]
    segments = write(tmp_path, FakeSonic(), spans, first_segment_id=41)
    assert [s["segment_id"] for s in segments] == [41]


def test_positions_resume_when_the_file_is_reopened(tmp_path):
    """A second call appends, and the position follows the file, not a counter."""
    write(tmp_path, FakeSonic(), [(at("2025-08-08 10:00:00"), at("2025-08-08 10:00:10"))])
    later = write(tmp_path, FakeSonic(),
                  [(at("2025-08-08 12:00:00"), at("2025-08-08 12:00:04"))],
                  first_segment_id=1, mode="ab")
    assert later[0]["position"] == 10


def test_a_dropped_second_splits_the_span(tmp_path):
    """Runs are cut where the returned stamps break, not where the span ends.

    One missing second would otherwise shift every later frame of the hour
    against its label, and the audio would still look like audio.
    """
    sonic = FakeSonic(drop_seconds=["2025-08-08 10:00:05"])
    segments = write(tmp_path, sonic,
                     [(at("2025-08-08 10:00:00"), at("2025-08-08 10:00:10"))])

    assert len(segments) == 2
    assert [s["n_frames"] for s in segments] == [5, 4]
    assert segments[0]["start_time"] == pd.Timestamp("2025-08-08 10:00:00", tz="UTC")
    assert segments[0]["end_time"] == pd.Timestamp("2025-08-08 10:00:04", tz="UTC")
    assert segments[1]["start_time"] == pd.Timestamp("2025-08-08 10:00:06", tz="UTC")
    # contiguous in the file even though they are not contiguous in time
    assert [s["position"] for s in segments] == [0, 5]


def test_end_time_is_the_last_frames_own_second(tmp_path):
    segments = write(tmp_path, FakeSonic(),
                     [(at("2025-08-08 10:00:00"), at("2025-08-08 10:00:10"))])
    segment = segments[0]
    assert segment["end_time"] - segment["start_time"] == timedelta(
        seconds=segment["n_frames"] - 1
    )


def test_each_frame_lands_at_its_position(tmp_path):
    spans = [(at("2025-08-08 10:00:00"), at("2025-08-08 10:00:06")),
             (at("2025-08-08 14:00:00"), at("2025-08-08 14:00:03"))]
    segments = write(tmp_path, FakeSonic(), spans)
    frames = frames_of(tmp_path, segments)

    for segment in segments:
        for offset in range(segment["n_frames"]):
            second = segment["start_time"] + pd.Timedelta(seconds=offset)
            row = frames[segment["position"] + offset]
            assert set(np.unique(row)) == {int(second.timestamp()) % 32000}


def test_a_frame_missing_a_series_is_dropped_and_splits_the_run(tmp_path):
    """It cannot be assembled into VALUES_PER_FRAME values, and zero-filling
    the hole would read as silence in that band."""
    sonic = FakeSonic(null_series_at="2025-08-08 10:00:04")
    segments = write(tmp_path, sonic,
                     [(at("2025-08-08 10:00:00"), at("2025-08-08 10:00:08"))])
    # the span is half-open: :00..:07 is 8 frames, and :04 is gone
    assert [s["n_frames"] for s in segments] == [4, 3]
    assert sum(s["n_frames"] for s in segments) == 7


def test_empty_read_writes_nothing(tmp_path):
    segments = write(tmp_path, FakeSonic(empty=True),
                     [(at("2025-08-08 10:00:00"), at("2025-08-08 10:00:10"))])
    assert segments == []
    assert (tmp_path / "frames.bin").stat().st_size == 0


def test_unexpected_series_width_is_refused(tmp_path):
    widths = dict(WIDTHS, lfSpectrogram=800)          # one bin short
    with pytest.raises(ValueError, match="values per frame"):
        write(tmp_path, FakeSonic(widths=widths),
              [(at("2025-08-08 10:00:00"), at("2025-08-08 10:00:03"))])


def test_values_that_would_wrap_int16_are_refused(tmp_path):
    with pytest.raises(ValueError, match="int16"):
        write(tmp_path, FakeSonic(huge=True),
              [(at("2025-08-08 10:00:00"), at("2025-08-08 10:00:03"))])


def test_fetch_flag_chooses_read_or_load(tmp_path):
    """`fetch_sonic=False` must never reach the downloading path."""
    span = [(at("2025-08-08 10:00:00"), at("2025-08-08 10:00:03"))]

    stored = FakeSonic()
    write(tmp_path, stored, span, fetch=False)
    assert stored.load_calls == [] and len(stored.read_calls) == 1

    fetching = FakeSonic()
    write(tmp_path, fetching, span, fetch=True)
    assert fetching.read_calls == [] and len(fetching.load_calls) == 1


# ------------------------------------------------------ _place_rows_in_segments


def segment(segment_id, start, n_frames, position, station=STATION.name):
    return {"segment_id": segment_id, "station": station,
            "start_time": pd.Timestamp(start, tz="UTC"),
            "end_time": pd.Timestamp(start, tz="UTC") + pd.Timedelta(seconds=n_frames - 1),
            "n_frames": n_frames, "position": position}


SEGMENTS = [segment(7, "2025-08-08 10:00:00", 30, 0),
            segment(8, "2025-08-08 14:00:00", 25, 30)]


def rows_at(*texts):
    return pd.DataFrame({"moment": pd.to_datetime(list(texts), utc=True),
                         "station": STATION.name})


@pytest.mark.parametrize(
    "moment, expected, why",
    [("2025-08-08 10:00:19", (7, 19), "offset exactly t-1 is the boundary case"),
     ("2025-08-08 10:00:29", (7, 29), "the segment's last frame"),
     ("2025-08-08 14:00:19", (8, 49), "the second segment: 30 + 19"),
     ("2025-08-08 10:00:10", (None, None), "inside, but history starts before it"),
     ("2025-08-08 12:00:00", (None, None), "in the gap between segments"),
     ("2025-08-08 09:00:00", (None, None), "before every segment"),
     ("2025-08-08 23:00:00", (None, None), "after every segment")],
)
def test_placement_cases(moment, expected, why):
    placed = _place_rows_in_segments(rows_at(moment), SEGMENTS, SPEC)
    row = placed.iloc[0]
    got = (None if pd.isna(row.segment_id) else int(row.segment_id),
           None if pd.isna(row.position) else int(row.position))
    assert got == expected, why


def test_a_gap_row_is_not_placed_against_the_last_segment():
    """-1 is a legal numpy index. Tested apart from the cases above because a
    one-expression version of the guard passes every other case."""
    placed = _place_rows_in_segments(rows_at("2025-08-08 12:00:00"), SEGMENTS, SPEC)
    assert placed["position"].isna().all()
    assert placed["segment_id"].isna().all()


def test_segment_id_is_the_stored_id_not_the_row_number():
    placed = _place_rows_in_segments(rows_at("2025-08-08 14:00:19"), SEGMENTS, SPEC)
    assert int(placed.iloc[0].segment_id) == 8          # not 1


def test_rows_are_annotated_not_filtered():
    """The caller drops the NA rows, so counts stay auditable here."""
    placed = _place_rows_in_segments(
        rows_at("2025-08-08 10:00:19", "2025-08-08 12:00:00"), SEGMENTS, SPEC)
    assert len(placed) == 2
    assert placed["position"].notna().tolist() == [True, False]


def test_positions_are_nullable_integers():
    placed = _place_rows_in_segments(rows_at("2025-08-08 12:00:00"), SEGMENTS, SPEC)
    assert str(placed["position"].dtype) == "Int64"
    assert str(placed["segment_id"].dtype) == "Int32"


def test_two_stations_are_refused():
    rows = rows_at("2025-08-08 10:00:19").assign(station="OTHER")
    with pytest.raises(ValueError, match="one station"):
        _place_rows_in_segments(rows, SEGMENTS, SPEC)


def test_empty_inputs_still_carry_the_columns():
    empty = _place_rows_in_segments(rows_at().iloc[:0], SEGMENTS, SPEC)
    assert {"segment_id", "position"} <= set(empty.columns)

    no_segments = _place_rows_in_segments(rows_at("2025-08-08 10:00:19"), [], SPEC)
    assert len(no_segments) == 1
    assert no_segments["position"].isna().all()


def test_longer_history_rejects_more_rows():
    """The guard scales with t: it is not a fixed margin."""
    short = _place_rows_in_segments(rows_at("2025-08-08 10:00:19"), SEGMENTS, SPEC)
    spec = DatasetSpec(label=LabelSpec(history_seconds=25))
    long = _place_rows_in_segments(rows_at("2025-08-08 10:00:19"), SEGMENTS, spec)
    assert short["position"].notna().all()
    assert long["position"].isna().all()


# ------------------------------------------------------------------ end to end


def test_written_audio_is_what_the_position_points_at(tmp_path):
    """Write, place, then read back the way training does."""
    moments = list(pd.date_range("2025-08-08 10:00:30", periods=15, freq="1s", tz="UTC"))
    rows = pd.DataFrame({"moment": moments, "station": STATION.name})

    spans = _sonic_spans(rows, spec=SPEC)
    segments = write(tmp_path, FakeSonic(), spans)
    placed = _place_rows_in_segments(rows, segments, SPEC).dropna(subset=["position"])
    assert len(placed) == len(moments)           # spans were cut to satisfy the guard

    frames = frames_of(tmp_path, segments)
    for row in placed.itertuples():
        window = frames[int(row.position) - T + 1: int(row.position) + 1]
        assert window.shape == (T, VALUES_PER_FRAME)
        # the last frame is the row's own second, the first is t-1 earlier
        assert window[-1, 0] == int(row.moment.timestamp()) % 32000
        assert window[0, 0] == int(row.moment.timestamp()) % 32000 - (T - 1)


def test_a_dropped_second_costs_the_following_history(tmp_path):
    """Measured consequence of refusing to splice across a gap."""
    moments = list(pd.date_range("2025-08-08 10:00:30", periods=20, freq="1s", tz="UTC"))
    rows = pd.DataFrame({"moment": moments, "station": STATION.name})
    sonic = FakeSonic(drop_seconds=["2025-08-08 10:00:40"])

    segments = write(tmp_path, sonic, _sonic_spans(rows, spec=SPEC))
    placed = _place_rows_in_segments(rows, segments, SPEC)
    kept = placed.dropna(subset=["position"])

    # 10:00:40 itself has no audio; 10:00:41..49 reach back across the split
    assert len(kept) == 10
    assert {str(m)[11:19] for m in placed[placed["position"].isna()]["moment"]} == {
        f"10:00:{s}" for s in range(40, 50)
    }


def test_spans_merge_into_runs():
    """Adjacency is the whole reason the download is affordable."""
    rows = pd.DataFrame({
        "moment": pd.to_datetime(
            [f"2025-08-08 10:00:{s:02d}" for s in range(30, 40)]
            + ["2025-08-08 14:00:00"], utc=True)})
    spans = _sonic_spans(rows, spec=SPEC)
    assert len(spans) == 2
    assert (spans[0][1] - spans[0][0]).total_seconds() == T + 9
    assert (spans[1][1] - spans[1][0]).total_seconds() == T


# ----------------------------------------------------------------- the schemas


def quiet_rows(n=3):
    """A window where nothing flew: the shape that breaks schema inference."""
    return pd.DataFrame({
        "moment": pd.date_range("2025-08-08", periods=n, freq="1s", tz="UTC"),
        "station": STATION.name, "present": False,
        "types": [frozenset()] * n, "icao24": [frozenset()] * n,
        "n_in_ball": np.zeros(n, "int64"), "min_range_m": np.full(n, np.nan),
        "source": "random", "negative_status": "random", "other_aircraft": False,
        "segment_id": np.zeros(n, "int64"), "position": np.arange(n),
        "group_day": [pd.Timestamp("2025-08-08").date()] * n,
        "weather_age_s": np.full(n, np.nan, "float32"),
        **{c: np.full(n, np.nan, "float32")
           for c in ROWS_SCHEMA.names
           if c.startswith(("temperature", "apparent", "relative", "pressure",
                            "surface", "wind", "precipitation", "rain",
                            "snowfall", "cloud", "weather_code", "is_day"))},
    })


def test_quiet_window_does_not_drift_the_schema(tmp_path):
    """An all-empty list column infers list<null>, which ParquetWriter rejects
    mid-build -- hours into a download."""
    table = pa.Table.from_pandas(_writable(quiet_rows()), schema=ROWS_SCHEMA,
                                 preserve_index=False)
    assert table.schema.equals(ROWS_SCHEMA)
    assert table.schema.field("types").type == pa.list_(pa.string())

    with pq.ParquetWriter(tmp_path / "rows.parquet", ROWS_SCHEMA) as writer:
        writer.write_table(table)
        writer.write_table(table)                       # a second row group
    assert pq.read_table(tmp_path / "rows.parquet").num_rows == 6


def test_writable_turns_frozensets_into_lists():
    out = _writable(quiet_rows(1).assign(types=[frozenset({"EC45", "AS50"})]))
    assert out["types"].iloc[0] == ["AS50", "EC45"]     # sorted, so it is stable
    assert out["icao24"].iloc[0] == []


def test_a_row_with_two_types_survives_the_parquet_round_trip(tmp_path):
    """A list<string> cell comes back from parquet as a numpy array, and
    `bool(array)` raises on two or more entries. Both `_writable` and
    `_manifest` used truthiness on these cells, so a single moment with two
    rotorcraft in the ball killed the build after all the audio was written --
    150 rows out of 638,343 on the first full range, and none at all in a
    one-day trial."""
    rows = _writable(
        quiet_rows(2).assign(types=[frozenset({"EC45", "AS50"}), frozenset()],
                             icao24=[frozenset({"abc123", "def456"}), frozenset()])
    )
    with pq.ParquetWriter(tmp_path / "rows.parquet", ROWS_SCHEMA) as writer:
        writer.write_table(pa.Table.from_pandas(rows, schema=ROWS_SCHEMA,
                                                preserve_index=False))
    back = pq.read_table(tmp_path / "rows.parquet").to_pandas()
    assert isinstance(back["types"].iloc[0], np.ndarray), "the trap only exists after a round trip"

    # _writable must be idempotent over round-tripped cells, not just frozensets.
    assert list(_writable(back)["types"].iloc[0]) == ["AS50", "EC45"]
    assert list(_writable(back)["types"].iloc[1]) == []

    counted: dict[str, int] = {}
    for value in back["types"]:
        if value is None:
            continue
        for code in value:
            counted[code] = counted.get(code, 0) + 1
    assert counted == {"AS50": 1, "EC45": 1}


def test_segments_schema_round_trips(tmp_path):
    frame = pd.DataFrame(SEGMENTS)
    table = pa.Table.from_pandas(frame, schema=SEGMENTS_SCHEMA, preserve_index=False)
    with pq.ParquetWriter(tmp_path / "segments.parquet", SEGMENTS_SCHEMA) as writer:
        writer.write_table(table)
    back = pq.read_table(tmp_path / "segments.parquet").to_pandas()
    assert back["segment_id"].tolist() == [7, 8]
    assert back["n_frames"].sum() == 55


# ------------------------------------------------------- the coverage guard


def flights_at(*texts, icao24="abc123", type_code="EC45"):
    return pd.DataFrame({
        "date_time": pd.to_datetime(list(texts), utc=True),
        "icao24": icao24, "icao_type_code": type_code,
        "latitude": STATION.latitude, "longitude": STATION.longitude,
        "geo_altitude_m": 300.0,
    })


def test_a_quiet_prefix_is_not_mistaken_for_a_short_chunk():
    """No aircraft flew in the first hours, which is not the same as not having
    fetched them. Over Geneva that is most night windows."""
    moments = [at("2025-08-08 02:00:00") + timedelta(seconds=i) for i in range(5)]
    flights = flights_at("2025-08-08 02:00:02")       # nothing before 02:00:02

    labelled = label_moments(
        moments, flights=flights, station=STATION, spec=SPEC.label,
        covered_from=moments[0] - timedelta(seconds=SPEC.label.label_lookback_seconds),
        covered_to=moments[-1],
    )
    assert len(labelled) == len(moments)
    assert labelled["present"].any()


def test_a_genuinely_short_chunk_is_still_refused():
    """Without a stated range the inference stands, so old callers keep their
    protection."""
    moments = [at("2025-08-08 02:00:00") + timedelta(seconds=i) for i in range(5)]
    with pytest.raises(ValueError, match="label window needs"):
        label_moments(moments, flights=flights_at("2025-08-08 02:00:02"),
                      station=STATION, spec=SPEC.label)


def test_a_span_missing_a_series_throughout_is_reported(tmp_path, caplog):
    """The failure that cost a 42-day build: before 2025-08-07 only the three
    `lf` series exist, every frame fails assembly, and nothing used to say so."""
    widths = dict(WIDTHS)
    sonic = FakeSonic(widths=widths)
    original = sonic._frame

    def lf_only(start, end):
        frame = original(start, end)
        for series in [s for s in SERIES if s.startswith("vlf")]:
            frame[series] = np.nan
        return frame

    sonic._frame = lf_only
    with caplog.at_level("WARNING"):
        segments = write(tmp_path, sonic,
                         [(at("2025-08-01 10:00:00"), at("2025-08-01 10:00:05"))])

    assert segments == []
    assert (tmp_path / "frames.bin").stat().st_size == 0
    message = caplog.text
    assert "unusable" in message
    assert "vlfSpectrogram" in message and "vlfAzimuth" in message
