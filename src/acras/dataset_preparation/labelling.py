"""Turn flight observations into acoustic labels for a station.

One question, asked per second: *was something we care about close enough to
this station for its sound to be arriving now?*

The answer is not "is an aircraft in the ball at time n". Sound emitted at
distance R arrives R/c seconds later, so the audio frame at n carries emissions
from `n - R/c`: 2.9 s for 1 km, 14.6 s for 5 km. The label window is therefore
shifted back from n, and its width is a consequence of the radius rather than a
free parameter -- see `LabelSpec.window_seconds`.

Labels are always relative to **one** station. Pooling several stations into one
training set means one row per (station, second), each labelled against its own
ball; a label of "near any station" would be noise, since an aircraft 20 km from
a station is inaudible there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd


#: Speed of sound in air at ~15 degC, m/s. Temperature changes it by about
#: 0.6 m/s per degC, which moves the 5 km delay by under a second: not worth
#: reading the weather for, but the reason `window_seconds` rounds up.
SOUND_SPEED_MS = 343.0

#: One degree on a great circle of the mean-radius Earth sphere
#: (2*pi*6371008.8/360). Used for both axes -- latitude directly, longitude
#: scaled by cos(latitude).
#:
#: One constant for both, deliberately: mixing the WGS-84 equatorial figure
#: (111_320) with a mean-sphere one (111_200) leaves a *systematic* 0.11%
#: east-west scale error at every distance, which is larger than the curvature
#: error this approximation is usually blamed for.
METRES_PER_DEGREE = 111_194.9

#: ADS-B emitter category for rotorcraft.
ROTORCRAFT_CATEGORY = "A7"

#: ICAO Doc 8643 type designators for rotorcraft, as actually observed in the
#: Geneva zone and checked against Doc 8643 (rotorcraft are the designators
#: whose description begins H, G or T).
#:
#: This whitelist exists because `aircraft.best_category` is a coalesce, so a
#: single spurious A7 broadcast tags an airframe forever: the A7 set for this
#: zone also contains B77W (Boeing 777-300ER), C212 (CASA C-212) and P68
#: (Partenavia P.68), all fixed-wing. Filtering on the category alone would
#: label a 777 a helicopter.
#:
#: A designator left out of this set is worse than one wrongly included: it is
#: not merely dropped, it becomes `other_aircraft` and is drawn into the
#: *aircraft negative* pool, so a real helicopter teaches the model that its
#: own sound is not a helicopter.
#:
#: Checked 2026-12-06 against the Doc 8643 dataset itself
#: (POST https://doc8643.icao.int/external/aircrafttypes -- 7,262 entries),
#: by `AircraftDescription in {Helicopter, Gyrocopter, Tilt-wing}`, over every
#: designator the backfill has seen. Re-derive with
#: `select distinct icao_type_code from aircraft where best_category = 'A7'`
#: and check each one against that dataset before adding it.
ROTORCRAFT_TYPES = frozenset(
    {
        "A109",  # Leonardo A109
        "A119",  # Leonardo A119 Koala
        "A139",  # Leonardo AW139
        "A169",  # Leonardo AW169
        "ALO3",  # Aerospatiale SA316 Alouette III
        "AS32",  # Airbus AS332 Super Puma
        "AS50",  # Airbus AS350 Ecureuil
        "AS55",  # Airbus AS355 Ecureuil 2
        "B407",  # Bell 407
        "B429",  # Bell 429
        "B505",  # Bell 505 Jet Ranger X
        "CLON",  # AutoGyro Cavalon -- a *gyrocopter*: Doc 8643 calls it
        #          rotorcraft, but the rotor autorotates and the noise is the
        #          pusher propeller, so it carries no engine-driven
        #          blade-passage tone. One airframe, never yet inside 5 km.
        #          Drop it if the type model starts confusing it for a
        #          helicopter.
        "EC20",  # Airbus H120 Colibri
        "EC30",  # Airbus EC130
        "EC35",  # Airbus EC135
        "EC45",  # Airbus EC145 / BK117
        "G2CA",  # Guimbal Cabri G2
        "GAZL",  # Aerospatiale SA342 Gazelle
        "H47",  # Boeing CH-47 Chinook
        "H160",  # Airbus H160
        "KMAX",  # Kaman K-1200 K-Max
        "R44",  # Robinson R44
        "R66",  # Robinson R66
    }
)


@dataclass(frozen=True)
class Station:
    """A listening position. Coordinates are required to label anything."""

    name: str
    latitude: float
    longitude: float

    @classmethod
    def from_registry(cls, stations: "pd.DataFrame", name: str) -> "Station":
        """Build from a `StationsLoader.load()` frame, refusing unlocated rows."""
        match = stations.loc[stations["name"] == name]
        if match.empty:
            raise ValueError(f"Station {name!r} is not in the registry")
        row = match.iloc[0]
        if row["latitude"] is None or row["longitude"] is None:
            raise ValueError(f"Station {name!r} has no coordinates; cannot label")
        if _isnan(row["latitude"]) or _isnan(row["longitude"]):
            raise ValueError(f"Station {name!r} has no coordinates; cannot label")
        return cls(name=name, latitude=float(row["latitude"]), longitude=float(row["longitude"]))


@dataclass(frozen=True)
class LabelSpec:
    """The label's hyperparameters.

    `radius_m` and the window width are **not independent**: the window is the
    spread of emission times whose sound, from anywhere inside the ball, is
    arriving at n. Pass `window_seconds_override` only to break that tie
    deliberately, e.g. to ablate it.

    The three time parameters are `t` (`history_seconds`), `o`
    (`offset_seconds`) and `d` (`window_seconds`), and they must satisfy
    **`t > o + d`**: the label window has to sit inside the audio the model is
    given, or the label depends on sound the model never hears.
    """

    radius_m: float = 5000.0

    #: `t`. How many seconds of sonic history make up one row's input. Plays no
    #: part in labelling -- it is held here because this is the only place the
    #: `t > o + d` relation between the three can be checked.
    history_seconds: int = 60

    #: `o`. Shifts the whole window further into the past. Defaults to 0 so the
    #: near edge stays at n: an aircraft directly overhead has a sub-second
    #: delay, and any positive offset labels those frames negative.
    offset_seconds: int = 0

    window_seconds_override: int | None = None

    #: Airframes count as targets when their ADS-B category is in `categories`
    #: *and* their type designator is in `types`. `types=None` disables the
    #: second test, which re-admits the fixed-wing false positives: don't.
    #:
    #: `categories=None` disables the first test, making *every* airframe a
    #: target. That is how the dataset builder asks "was any aircraft at all
    #: in the ball", which is what the fixed-wing hard negatives are drawn from.
    categories: frozenset[str] | None = frozenset({ROTORCRAFT_CATEGORY})
    types: frozenset[str] | None = ROTORCRAFT_TYPES

    #: Treated as on the ground when no altitude is known anywhere in a track.
    #: Slant range then collapses to horizontal distance, which understates the
    #: true range and so over-labels rather than under-labels.
    assume_ground_altitude: bool = False

    def __post_init__(self) -> None:
        if self.radius_m <= 0:
            raise ValueError("radius_m must be positive")
        if self.offset_seconds < 0:
            raise ValueError("offset_seconds must not be negative; the window looks back, not forward")
        if self.window_seconds_override is not None and self.window_seconds_override <= 0:
            raise ValueError("window_seconds_override must be positive")
        if self.categories is not None and not self.categories:
            raise ValueError("categories must not be empty; pass None to match every airframe")
        if self.history_seconds <= self.label_lookback_seconds:
            raise ValueError(
                f"history_seconds (t={self.history_seconds}) must exceed "
                f"offset + window (o+d={self.label_lookback_seconds}); otherwise the "
                f"label depends on sound outside the model's input window"
            )

    @property
    def window_seconds(self) -> int:
        """`d`: how far back the label window reaches, in seconds.

        `ceil(radius / c)` -- the propagation delay from the far edge of the
        ball, rounded up so the edge is included rather than straddled.
        """
        if self.window_seconds_override is not None:
            return self.window_seconds_override
        return math.ceil(self.radius_m / SOUND_SPEED_MS)

    @property
    def label_lookback_seconds(self) -> int:
        """`o + d`: how far back the **label** reaches. Not `t`.

        This is what a flight chunk must cover, and it is smaller than `t`.
        The sonic input reaches back `t`; the label only needs the flight
        observations between `n - o - d` and `n - o`.
        """
        return self.offset_seconds + self.window_seconds


#: Columns `label_moments` returns, in order.
LABEL_COLUMNS = (
    "moment",
    "station",
    "present",
    "types",
    "n_in_ball",
    "min_range_m",
    "icao24",
)


def label_moments(
    moments: Sequence[datetime],
    *,
    flights: "pd.DataFrame",
    station: Station,
    spec: LabelSpec = LabelSpec(),
    covered_from: datetime | None = None,
    covered_to: datetime | None = None,
) -> "pd.DataFrame":
    """Label each moment from one chunk of flight observations.

    `flights` is a `FlightLoader.read()` frame joined to airframe identity -- it
    must carry `date_time`, `latitude`, `longitude`, `icao24`, `icao_type_code`
    and one of `geo_altitude_m` / `baro_altitude_m`. Feed it a few hours at a
    time: labelling the whole backfill at once would mean holding gigabytes.

    The chunk must cover `[min(moments) - o - d, max(moments) - o]`. A chunk that
    stops short is rejected rather than labelled, because a truncated label
    window silently produces negatives for moments whose evidence was simply not
    passed in -- the same class of error as treating un-fetched time as empty
    sky. Overlap consecutive chunks by `spec.label_lookback_seconds` to satisfy it.

    Pass `covered_from`/`covered_to` -- the range you fetched. Otherwise the
    coverage is inferred from the frame's own first and last rows, which reads
    a quiet night as a short chunk and refuses it.

    Returns one row per moment with `present` (the detection target), `types`
    (a frozenset, the multi-label classification target -- empty when absent),
    `n_in_ball` (distinct airframes, for stratification, not as a filter),
    `min_range_m` (closest approach within the window) and `icao24`.
    """
    import numpy as np
    import pandas as pd

    if not len(moments):
        return _empty_labels()

    origin, span = _moment_grid(moments)
    required_from = origin - timedelta(seconds=spec.label_lookback_seconds)
    required_to = origin + timedelta(seconds=span - 1 - spec.offset_seconds)
    _require_coverage(
        flights,
        required_from,
        required_to,
        spec,
        covered_from=covered_from,
        covered_to=covered_to,
    )

    events = _occupancy_events(flights, station, spec, origin)

    by_type: dict[str, Any] = {}
    by_airframe: dict[str, Any] = {}
    min_range = np.full(span, np.inf, dtype="float64")

    offset, width = spec.offset_seconds, spec.window_seconds
    for second, icao24, type_code, distance in events:
        # Scatter, not gather. The label asks, for a moment n, whether an
        # aircraft was in the ball during [n-o-d, n-o]. Solving that for n
        # gives tau+o <= n <= tau+o+d, so each event marks the d+1 moments
        # that *follow* it -- the plus signs are the definition's minus signs
        # rearranged. Done this way because events are sparse (~200k over the
        # backfill) and moments are dense (up to 46M), so writing a slice per
        # event is far cheaper than searching per moment.
        lo = max(0, second + offset)
        hi = min(span, second + offset + width + 1)
        if lo >= hi:
            continue
        key = type_code or ""
        if key not in by_type:
            by_type[key] = np.zeros(span, dtype=bool)
        if icao24 not in by_airframe:
            by_airframe[icao24] = np.zeros(span, dtype=bool)
        by_type[key][lo:hi] = True
        by_airframe[icao24][lo:hi] = True
        np.minimum(min_range[lo:hi], distance, out=min_range[lo:hi])

    index = np.fromiter(
        (int((m - origin).total_seconds()) for m in moments), dtype="int64", count=len(moments)
    )
    present = (
        np.logical_or.reduce([a for a in by_airframe.values()])
        if by_airframe
        else np.zeros(span, dtype=bool)
    )
    n_in_ball = (
        np.add.reduce([a.astype("int16") for a in by_airframe.values()])
        if by_airframe
        else np.zeros(span, dtype="int16")
    )
    types_at = _types_per_second(by_type, span)
    airframes_at = _types_per_second(by_airframe, span)
    ranges = np.where(np.isinf(min_range), np.nan, min_range)

    return pd.DataFrame(
        {
            "moment": pd.to_datetime(list(moments), utc=True),
            "station": station.name,
            "present": present[index],
            "types": [types_at[i] for i in index],
            "n_in_ball": n_in_ball[index].astype("int16"),
            "min_range_m": ranges[index],
            "icao24": [airframes_at[i] for i in index],
        },
        columns=list(LABEL_COLUMNS),
    )


def label_at(
    moment: datetime,
    *,
    flights: "pd.DataFrame",
    station: Station,
    spec: LabelSpec = LabelSpec(),
) -> dict[str, Any]:
    """`label_moments` for a single moment, as a plain dict."""
    frame = label_moments([moment], flights=flights, station=station, spec=spec)
    return frame.iloc[0].to_dict()


def seconds_between(start: datetime, end: datetime, stride: int = 1) -> list[datetime]:
    """Every `stride`-th second in [start, end), as the moments to label."""
    if stride < 1:
        raise ValueError("stride must be at least 1")
    _require_utc(start, "start")
    _require_utc(end, "end")
    if start >= end:
        raise ValueError("start must be earlier than end")
    total = int((end - start).total_seconds())
    return [start + timedelta(seconds=s) for s in range(0, total, stride)]


def slant_range_m(station: Station, latitude, longitude, altitude_m):
    """Straight-line distance from a station to each point, in metres.

    A ball, not a disc: a helicopter 1 km away at 3000 ft is acoustically far
    more distant than one 1 km away at 100 ft, so altitude is a leg of the
    triangle rather than something to project out.

    This is the **equirectangular approximation**, not haversine: degree
    differences are scaled to metres on the tangent plane at the station and
    combined with Pythagoras. Haversine would instead be
    `2R asin(sqrt(sin^2(dlat/2) + cos(lat1) cos(lat2) sin^2(dlon/2)))`, exact on
    a sphere at any distance but costing six trigonometric calls per row.

    The approximation is only good locally, which is all we need. Measured
    against haversine from ACRAS2-8 (46.31 N): worst case **0.72 m at 5 km**
    (on the diagonal; 1 cm due north or east), rising to 296 m at 100 km. So
    the 5000 m boundary is decided to within 0.014%, for a few vectorised
    arithmetic operations instead of six trigonometric calls on every one of
    tens of millions of observations. It would be the wrong choice for
    continental distances or near the poles.

    Accepts scalars or numpy arrays and returns the same shape.
    """
    import numpy as np

    metres_per_degree_longitude = METRES_PER_DEGREE * math.cos(math.radians(station.latitude))
    dx = (np.asarray(longitude, dtype="float64") - station.longitude) * metres_per_degree_longitude
    dy = (np.asarray(latitude, dtype="float64") - station.latitude) * METRES_PER_DEGREE
    dz = np.asarray(altitude_m, dtype="float64")
    return np.sqrt(dx * dx + dy * dy + dz * dz)


# ------------------------------------------------------------------ internals


def _occupancy_events(
    flights: "pd.DataFrame", station: Station, spec: LabelSpec, origin: datetime
) -> list[tuple[int, str, str, float]]:
    """Target observations inside the ball, as (second_offset, icao24, type, m).

    Seconds are offsets from `origin`, which must be the same origin the caller
    indexes its moment arrays by -- the flight chunk generally starts earlier
    than the first moment, so basing these on the chunk's own first observation
    instead shifts every label by that difference. Offsets may be negative, for
    observations before the first moment that still fall in its label window.

    Returns a list because a chunk holds a few hundred of these at most -- the
    rotorcraft in a few hours over one zone.
    """
    import numpy as np
    import pandas as pd

    required = {"date_time", "latitude", "longitude", "icao24"}
    missing = required - set(flights.columns)
    if missing:
        raise ValueError(f"flights is missing columns: {', '.join(sorted(missing))}")

    frame = flights
    if spec.categories is not None:
        if "best_category" in frame.columns:
            frame = frame[frame["best_category"].isin(spec.categories)]
        elif "category" in frame.columns:
            # Row-level category drops ~45% of a helicopter's track, so this is
            # a fallback for frames that were not joined to airframe identity.
            # Callers that filtered by airframe upstream should add a constant
            # `best_category` column instead of relying on this.
            frame = frame[frame["category"].isin(spec.categories)]
    if spec.types is not None and "icao_type_code" in frame.columns:
        frame = frame[frame["icao_type_code"].isin(spec.types)]
    frame = frame.dropna(subset=["date_time", "latitude", "longitude"])
    if frame.empty:
        return []

    distance = slant_range_m(
        station,
        frame["latitude"].to_numpy(dtype="float64"),
        frame["longitude"].to_numpy(dtype="float64"),
        _track_altitude(frame, spec),
    )

    inside = distance <= spec.radius_m
    if not inside.any():
        return []

    stamps = pd.to_datetime(frame["date_time"], utc=True)
    seconds = (stamps - pd.Timestamp(origin)).dt.total_seconds().to_numpy().astype("int64")
    types = frame.get("icao_type_code")
    type_values = (
        types.fillna("").to_numpy(dtype=object) if types is not None else np.full(len(frame), "", dtype=object)
    )
    icao_values = frame["icao24"].to_numpy(dtype=object)

    return [
        (int(seconds[i]), str(icao_values[i]), str(type_values[i]), float(distance[i]))
        for i in np.flatnonzero(inside)
    ]


def _track_altitude(frame: "pd.DataFrame", spec: LabelSpec):
    """Altitude per observation, interpolated within each airframe's track.

    Altitude is absent on about a quarter of rows. Interpolating along the same
    `icao24` keeps a climbing helicopter at its real height, where falling back
    to zero would pull it toward the station and turn a 5 km-away aircraft into
    a false positive.
    """
    import numpy as np

    geo = frame.get("geo_altitude_m")
    baro = frame.get("baro_altitude_m")
    if geo is None and baro is None:
        if not spec.assume_ground_altitude:
            raise ValueError("flights has no altitude column; pass assume_ground_altitude=True to use 0")
        return np.zeros(len(frame), dtype="float64")

    altitude = geo if geo is not None else baro
    if geo is not None and baro is not None:
        altitude = geo.fillna(baro)
    # A window whose rows all lack altitude (parked aircraft at night) loads
    # as an all-None object column, which `interpolate` refuses.
    altitude = altitude.astype("float64")
    altitude = (
        altitude.groupby(frame["icao24"])
        .transform(lambda s: s.interpolate(limit_direction="both"))
        .astype("float64")
    )
    if altitude.isna().any() and not spec.assume_ground_altitude:
        raise ValueError("some tracks have no altitude at all; pass assume_ground_altitude=True")
    return altitude.fillna(0.0).to_numpy(dtype="float64")


def _moment_grid(moments: Sequence[datetime]) -> tuple[datetime, int]:
    """The second-resolution origin and length covering every moment."""
    for moment in moments:
        _require_utc(moment, "moment")
    lowest, highest = min(moments), max(moments)
    if lowest.microsecond or highest.microsecond:
        raise ValueError("moments must be whole seconds")
    return lowest, int((highest - lowest).total_seconds()) + 1


def _require_coverage(
    flights: "pd.DataFrame",
    required_from: datetime,
    required_to: datetime,
    spec: LabelSpec,
    *,
    covered_from: datetime | None = None,
    covered_to: datetime | None = None,
) -> None:
    """Refuse a chunk that cannot answer the label window for every moment.

    `covered_from`/`covered_to` are the range the caller actually fetched, and
    callers that know it must pass it. A frame's own earliest and latest rows
    are *not* its coverage: a quiet night holds no rows at all, so inferring
    the range from the data reads empty sky as a short chunk and aborts a
    window that was fetched in full. Over Geneva the first hours of a UTC day
    are the quiet ones, so the inference rejected most night windows.

    Without them the inference is kept, for callers that cannot state a range.
    """
    import pandas as pd

    if "date_time" not in flights.columns:
        raise ValueError("flights is missing the date_time column")
    if covered_from is not None and covered_to is not None:
        have_from, have_to = covered_from, covered_to
    elif flights.empty:
        # An empty chunk is only honest if the caller states the range it covers,
        # which a DataFrame cannot carry. Treat it as no targets, not as a gap:
        # `uncovered_ranges` is what guards against un-fetched time upstream.
        return
    else:
        stamps = pd.to_datetime(flights["date_time"], utc=True)
        have_from, have_to = stamps.min(), stamps.max()
    if have_from > required_from:
        raise ValueError(
            f"flight chunk starts at {have_from} but the label window needs "
            f"{required_from} (lookback {spec.label_lookback_seconds}s); overlap chunks by that much"
        )
    if have_to < required_to:
        raise ValueError(
            f"flight chunk ends at {have_to} but the label window needs {required_to}"
        )


def _types_per_second(by_key: Mapping[str, Any], span: int) -> list[frozenset[str]]:
    """Invert per-key boolean arrays into a set of active keys per second."""
    active: list[set[str]] = [set() for _ in range(span)]
    import numpy as np

    for key, flags in by_key.items():
        if not key:
            continue
        for second in np.flatnonzero(flags):
            active[second].add(key)
    return [frozenset(s) for s in active]


def _empty_labels() -> "pd.DataFrame":
    import pandas as pd

    return pd.DataFrame({name: [] for name in LABEL_COLUMNS}, columns=list(LABEL_COLUMNS))


def _require_utc(value: datetime, name: str) -> None:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")


def _isnan(value: Any) -> bool:
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False
