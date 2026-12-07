"""Train / validation / test splits over whole days.

A split is a decision, not a runtime behaviour. It is computed once, written to
`split.json` beside the dataset, and read back by every job -- the laptop and
the cluster, today and in the write-up. A seed is not enough: a library version
bump reshuffles a seeded permutation and silently moves the test set.

What the embargo does and does not fix
--------------------------------------
`embargo_days` closes one specific hole: a sonic span can cross midnight, so a
row in the first `history_seconds` of a day reaches back into the previous
calendar day. Drop that neighbouring day and the hole is shut. It is a small
hole -- at most `history_seconds` rows per boundary, and only where a span
actually spans midnight -- but it is a real one, and it costs a day to close.

It does not fix the larger thing, and nothing here can. Two nearby days
resemble each other well beyond any frame overlap: one weather system lasting
most of a week, the same background noise, the same airframes flying the same
route each morning. That similarity decays over days to weeks, so no embargo
short enough to leave a usable dataset removes it, and `embargo_days` is the
wrong knob to reach for -- there is no gap length that makes two days in the
same week independent.

So it is stated rather than engineered: a day-blocked split measures
generalisation to *new days*, not to a new season or a new site, and the
reported score is optimistic by an unknown amount on both counts. Shuffling
days makes it more optimistic still, because then every part of the split draws
from the same weeks. The chronological split is the one that puts a number on
it: the gap between the chronological and shuffled scores is the size of the
effect, which is worth reporting in the write-up as a finding rather than
hiding as a parameter.
"""

from __future__ import annotations

import json
from datetime import timedelta, date
from pathlib import Path
from typing import TYPE_CHECKING, Any
import numpy as np
import pandas as pd
if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd

#: The three parts, in the order they run in time.
SPLITS = ("train", "val", "test")


def _days(rows: "pd.DataFrame") -> list[str]:
    """Every distinct `group_day` in the rows, as sorted ISO strings."""
    return sorted({str(value) for value in rows["group_day"]})


def make_day_split(
    rows: "pd.DataFrame", *, train: float = 0.70, embargo_days: int = 1, shuffle: bool,  seed=0,val: float = 0.15
) -> dict[str, list[str]]:
    """Split whole days into three contiguous blocks, in time order.

    **Whole days**, because a row is one second and adjacent seconds are nearly
    the same audio. Splitting rows at random puts the same helicopter pass on
    both sides of the fence and reports near-perfect scores that mean nothing.
    Negatives are drawn as contiguous runs, which makes that leak worse.

    **Contiguous and chronological**, because that is the question the model is
    actually asked: given the past, judge the future. Interleaving days lets
    training see every season, weather regime and construction site, so the
    test score measures interpolation between neighbouring days instead of
    generalisation. It also matches how the thing would be deployed.

    Embargoed days are the days that get dropped so the model doesn't inflate val and test set by evaluating something
    that is next to what it has learned
    shuffle shuffles the days (but keeps the order within days)

    The cost is honest and worth stating in the write-up: the test block is one
    season, so a seasonal effect shows up as a train/test gap. `day_folds` gives
    the robustness check that answers it.
    """

    if not 0 < train < 1 or not 0 < val < 1 or train + val >= 1:
        raise ValueError(f"train and val must be positive and sum below 1, got {train} and {val}")
    days = _days(rows)
    if shuffle:
        days = [days[i] for i in np.random.default_rng(seed).permutation(len(days))]

    if len(days) < 3:
        raise ValueError(f"need at least 3 distinct days to split, got {len(days)}")
    first = int(round(train * len(days)))
    second = int(round((train + val) * len(days)))
    # round() can collide on a short range; nudge so no part comes out empty.
    first = min(max(first, 1), len(days) - 2)
    second = min(max(second, first + 1), len(days) - 1)

    dates_to_embargo = _dates_to_embargo(days[:first], embargo_days)

    train_days, val_days, test_days = days[:first], days[first:second], days[second:]

    blocked = {(date.fromisoformat(d) + timedelta(days=k)).isoformat()
               for d in val_days + test_days
               for k in range(-embargo_days, embargo_days + 1)}
    train_days = [d for d in train_days if d not in blocked]
    return {
        "train": sorted(train_days),
        "val": sorted(d for d in val_days),
        "test": sorted(d for d in test_days),
    }


def _dates_to_embargo(training_set_days: list[str], embargo_days: int) -> list[str]:
    """The days immediately after the training block, which must not be evaluated on.

    Date arithmetic rather than list positions: the station has outage days that
    are absent from the dataset entirely, so the next *entry* in the list can be
    several calendar days away and need no embargo at all.
    """
    if embargo_days <= 0 or not training_set_days:
        return []
    last = date.fromisoformat(max(training_set_days))  # max, not [-1]: shuffled days are unsorted
    return [(last + timedelta(days=i)).isoformat() for i in range(1, embargo_days + 1)]



def rows_for(rows: "pd.DataFrame", split: dict[str, list[str]], which: str) -> "pd.DataFrame":
    """The rows belonging to one part of a split."""
    if which not in split:
        raise KeyError(f"{which!r} is not in this split: {sorted(split)}")
    wanted = set(split[which])
    keep = rows["group_day"].astype(str).isin(wanted)
    return rows.loc[keep].reset_index(drop=True)


def check_split(rows: "pd.DataFrame", split: dict[str, list[str]]) -> None:
    """Refuse a split that overlaps, loses days, or leaves a part without positives.

    An empty or all-negative validation part is the failure that wastes a
    cluster job: training runs, every metric is undefined, and the job exits
    with a model nobody can rank.
    """
    seen: set[str] = set()
    for which in SPLITS:
        days = set(split.get(which, ()))
        if not days:
            raise ValueError(f"split part {which!r} is empty")
        if days & seen:
            raise ValueError(f"split part {which!r} shares days with an earlier part: "
                             f"{sorted(days & seen)[:5]}")
        seen |= days
    unknown = seen - set(_days(rows))
    if unknown:
        raise ValueError(f"split names {len(unknown)} day(s) the rows do not have, "
                         f"e.g. {sorted(unknown)[:5]}")
    for which in SPLITS:
        part = rows_for(rows, split, which)
        positives = int(part["present"].sum())
        if positives == 0:
            raise ValueError(f"split part {which!r} has {len(part)} rows and no positives")


def describe_split(rows: "pd.DataFrame", split: dict[str, list[str]]) -> str:
    """A few lines for the log, so a run records the split it actually used."""
    lines = [f"{'part':<6} {'days':>5} {'rows':>9} {'pos':>8} {'rate':>6}  range"]
    for which in SPLITS:
        days = sorted(split.get(which, ()))
        part = rows_for(rows, split, which)
        positives = int(part["present"].sum())
        rate = positives / len(part) if len(part) else 0.0
        span = f"{days[0]} .. {days[-1]}" if days else "-"
        lines.append(
            f"{which:<6} {len(days):>5} {len(part):>9,} {positives:>8,} {rate:>6.1%}  {span}"
        )
    return "\n".join(lines)


def write_split(path: Path, split: dict[str, list[str]], **extra: Any) -> None:
    """Write `split.json`. `extra` records how it was made, for the write-up."""
    payload = {"splits": {k: list(v) for k, v in split.items()}, **extra}
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_split(path: Path) -> dict[str, list[str]]:
    payload = json.loads(Path(path).read_text())
    return {key: list(value) for key, value in payload["splits"].items()}
