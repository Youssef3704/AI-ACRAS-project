"""The figures of the report, written to docs/report/figures/.

    python scripts/make_figures.py

Three figures:
  distance.pdf   AUC by closest distance of the helicopter, per station, alone and pooled.
  learning.pdf   validation AP and best F1 against the share of training days.
  detection.pdf  detection rate against false-alarm seconds per hour (log axis).

The numbers in `distance` and `learning` are copied from the logs of the runs
named below (they are not recomputed). `detection` is computed from the saved
validation scores of the pooled run, which must be in data/runs/ together with
the pooled dataset in data/datasets/ (needs rows.parquet only).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_by_station import load_validation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report" / "figures"
POOLED_DATASET = ROOT / "data" / "datasets" / "detection-pooled-v1"
POOLED_RUN = ROOT / "data" / "runs" / "pooled_vlfspec_60s_job5273697"

# Colour-blind safe (Okabe-Ito). Station = colour, trained alone or pooled = line style.
BLUE, ORANGE, GREEN, RED = "#0072B2", "#E69F00", "#009E73", "#D55E00"
STATION_COLOUR = {"ACRAS1-8": BLUE, "ACRAS2-8": ORANGE}

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.2,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "lines.linewidth": 1.3, "pdf.fonttype": 42,
})

# Validation AUC by closest distance, VLF spectrogram, 60 s, one seed (from the run logs).
# alone: jobs 5267939 (ACRAS2-8) and 5271228 (ACRAS1-8). pooled: job 5273697, scored per station
# with scripts/score_by_station.py.
BANDS = ("0-2 km", "2-3 km", "3-5 km")
AUC_BY_DISTANCE = {
    ("ACRAS1-8", "alone"): (0.992, 0.761, 0.685),
    ("ACRAS1-8", "pooled"): (0.991, 0.757, 0.682),
    ("ACRAS2-8", "alone"): (0.910, 0.675, 0.697),
    ("ACRAS2-8", "pooled"): (0.940, 0.663, 0.685),
}

# Learning curve at ACRAS2-8 (jobs 5267317-25): (best val AP, best val F1) per seed.
LEARNING = {
    25: [(0.337, 0.347), (0.330, 0.342), (0.340, 0.337)],
    50: [(0.405, 0.381), (0.394, 0.370), (0.407, 0.379)],
    100: [(0.404, 0.394), (0.408, 0.395), (0.405, 0.387)],
}


def passes_per_band(rows: pd.DataFrame) -> dict[str, list[int]]:
    """Passes in the validation part of each band, by the closest distance of the pass.

    A pass is a stretch of consecutive positive seconds of one station (gap over 60 s ends it).
    """
    out = {}
    for station, part in rows[rows["present"] == 1].groupby("station"):
        part = part.sort_values("moment")
        seconds = (part["moment"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()
        stretch = np.concatenate([[0], np.cumsum(np.diff(seconds) > 60)])
        closest = part.assign(stretch=stretch).groupby("stretch")["min_range_m"].min().to_numpy()
        out[station] = [int(((closest > lo) & (closest <= hi)).sum()) for lo, hi in ((0, 2000), (2000, 3000), (3000, 5000))]
    return out


def figure_distance(passes: dict[str, list[int]]) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    x = np.arange(len(BANDS))
    for (station, how), values in AUC_BY_DISTANCE.items():
        ax.plot(x, values, color=STATION_COLOUR[station], linestyle="-" if how == "alone" else "--",
                marker="o" if how == "alone" else "s", markersize=3.5, markerfacecolor="white" if how == "pooled" else None,
                label=f"{station}, trained {how}")
    ax.axhline(0.5, color="0.5", linewidth=0.6, linestyle=":")
    ax.text(2.45, 0.505, "chance", ha="right", va="bottom", color="0.4", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n{passes['ACRAS1-8'][i]} / {passes['ACRAS2-8'][i]}" for i, b in enumerate(BANDS)])
    ax.set_xlim(-0.2, 2.45)
    ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("validation AUC")
    ax.set_xlabel("closest distance (passes at ACRAS1-8 / ACRAS2-8)")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "distance.pdf")
    plt.close(fig)


def figure_learning() -> None:
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    xs = sorted(LEARNING)
    for index, (name, colour, marker) in enumerate((("average precision", BLUE, "o"), ("best F1", ORANGE, "s"))):
        for x in xs:
            ax.scatter([x] * 3, [v[index] for v in LEARNING[x]], color=colour, s=7, alpha=0.5, linewidths=0)
        ax.plot(xs, [np.mean([v[index] for v in LEARNING[x]]) for x in xs], color=colour, marker=marker,
                markersize=3.5, label=name)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x}%" for x in xs])
    ax.set_xlim(15, 108)
    ax.set_ylim(0.3, 0.45)
    ax.set_xlabel("share of the training days used (ACRAS2-8)")
    ax.set_ylabel("validation score")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "learning.pdf")
    plt.close(fig)


# The best network of each station, trained on that station alone, and its dataset.
BEST_PER_STATION = {
    "ACRAS1-8": (ROOT / "data" / "datasets" / "detection-acras1-8-v1", ROOT / "data" / "runs" / "acras1-8_vlfspec_60s_job5271228"),
    "ACRAS2-8": (ROOT / "data" / "datasets" / "detection-acras2-8-v3", ROOT / "data" / "runs" / "acras2-8_vlfspec_60s_job5267939"),
}


def figure_detection() -> None:
    """Recall against false alarms per hour, every threshold, on the whole validation set.

    Recall: share of the positive validation seconds scored above the threshold.
    False positives: the number of negative validation seconds above the threshold (a count,
    not a rate). The negatives are the sampled ones of the dataset (near, aircraft, random,
    quiet), not every second of the period.
    """
    bands = ((0, 2000, "0-2 km", GREEN), (2000, 3000, "2-3 km", BLUE), (3000, 5000, "3-5 km", RED))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    handles = {}
    for ax, (station, (dataset, run)) in zip(axes, BEST_PER_STATION.items()):
        rows, logits, labels = load_validation(dataset, run)
        threshold = json.loads((run / "test_metrics.json").read_text())["val_best_f1"]["threshold_logit"]
        negative, positive = logits[labels == 0], logits[labels == 1]
        cut = np.unique(np.quantile(logits, np.linspace(0.0, 1.0, 600)))
        alarms = np.array([(negative > c).sum() for c in cut])  # false positives (seconds)
        ranges = rows["min_range_m"].to_numpy()
        for low, high, name, colour in bands:
            in_band = (labels == 1) & (ranges > low) & (ranges <= high)
            recall = np.array([(logits[in_band] > c).mean() for c in cut])
            handles[name], = ax.plot(alarms, recall, color=colour, linewidth=0.8)
        recall = np.array([(positive > c).mean() for c in cut])
        handles["all distances"], = ax.plot(alarms, recall, color="black", linewidth=1.6)
        handles["threshold chosen on validation"] = ax.scatter(
            [(negative > threshold).sum()], [(positive > threshold).mean()], marker="x", color="black", s=26, zorder=5)
        ax.set_xscale("log")
        ax.set_xlim(left=max(alarms[alarms > 0].min(), 1))
        ax.set_ylim(0, 1)
        ax.set_xlabel("number of false positives (seconds, log scale)")
        ax.set_title(f"{station}, VALIDATION set: {int(len(positive)):,} positive, {len(negative):,} negative seconds", loc="left", fontsize=6.3)
    axes[0].set_ylabel("recall (true positives detected)")
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(pad=0.3, rect=(0, 0.1, 1, 1))
    fig.savefig(OUT / "detection.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, _, _ = load_validation(POOLED_DATASET, POOLED_RUN)
    figure_distance(passes_per_band(rows))
    figure_learning()
    figure_detection()
    print(f"wrote {sorted(p.name for p in OUT.glob('*.pdf'))} in {OUT}")


if __name__ == "__main__":
    main()
