"""The figures of the report, written to docs/report/figures/.

    python scripts/make_figures.py --figures distance learning
    python scripts/make_figures.py --figures detection  # needs original saved scores
    python scripts/make_figures.py --restyle-detection  # optional PyMuPDF, style only

Three figures:
  distance.pdf   AUC by closest distance of the helicopter, per station, alone and pooled.
  learning.pdf   validation AP and best F1 against the share of training days.
  detection.pdf  recall against sampled false-positive seconds (log axis).

Distance and learning use attributed, recorded aggregate results, without
pretending to rerun experiments. Detection requires each standalone run's
saved validation scores and matching dataset indices. When these are absent,
keep the original vector PDF; --restyle-detection changes only its vector
colours/dashes, checking that every curve coordinate and text string survives.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    # Batch rendering must not switch an importing notebook away from inline
    # display: doing so silently removes its later learning-curve output.
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from eda_utils import PALETTE  # noqa: E402

OUT = ROOT / "docs" / "report" / "figures"
POOLED_DATASET = ROOT / "data" / "datasets" / "detection-pooled-v1"
POOLED_RUN = ROOT / "data" / "runs" / "pooled_vlfspec_60s_job5273697"

# Both station curves are neural models; classical-baseline orange is not used.
BLUE, ORANGE, GREEN, RED = (PALETTE[k] for k in ("model", "baseline", "close", "difficult"))
STATION_COLOUR = {"ACRAS1-8": BLUE, "ACRAS2-8": PALETTE["background"]}
REPORTED_STRETCHES = {"ACRAS1-8": [69, 68, 49], "ACRAS2-8": [11, 39, 109]}
# These counts are transcribed from the existing distance.pdf. The original
# main() computed them on POOLED validation, whereas standalone AUCs use each
# station's own split. They are contextual support counts, not identical samples.

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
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


def figure_distance(passes: dict[str, list[int]] | None = None, *, save: bool = True):
    passes = REPORTED_STRETCHES if passes is None else passes
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    x = np.arange(len(BANDS))
    for (station, how), values in AUC_BY_DISTANCE.items():
        ax.plot(x, values, color=STATION_COLOUR[station], linestyle="-" if how == "alone" else "--",
                marker="o" if station == "ACRAS1-8" else "s", markersize=4,
                markerfacecolor="white" if how == "pooled" else STATION_COLOUR[station],
                label=f"{station.removeprefix('ACRAS')}, {how}")
    ax.axhline(0.5, color="0.5", linewidth=0.6, linestyle=":")
    ax.text(2.45, 0.505, "chance", ha="right", va="bottom", color="0.4", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n{passes['ACRAS1-8'][i]} / {passes['ACRAS2-8'][i]}" for i, b in enumerate(BANDS)])
    ax.set_xlim(-0.2, 2.45)
    ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("validation AUC")
    ax.set_xlabel("distance band; pooled stretches at 1-8 / 2-8")
    ax.legend(frameon=False, loc="upper right", ncols=2, columnspacing=.7, handlelength=1.6)
    ax.grid(axis="y", color="0.9", linewidth=.5)
    fig.tight_layout(pad=0.6)
    if save:
        fig.savefig(OUT / "distance.pdf")
        plt.close(fig)
    return fig


def figure_learning(*, save: bool = True):
    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    xs = sorted(LEARNING)
    for index, (name, colour, marker) in enumerate((("AP", BLUE, "o"), ("best F1", PALETTE["background"], "s"))):
        for x in xs:
            ax.scatter([x] * 3, [v[index] for v in LEARNING[x]], color=colour, s=7, alpha=0.5, linewidths=0)
        ax.plot(xs, [np.mean([v[index] for v in LEARNING[x]]) for x in xs], color=colour, marker=marker,
                linestyle="-" if index == 0 else "--",
                markersize=3.5, label=name)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x}%" for x in xs])
    ax.set_xlim(15, 108)
    ax.set_ylim(0.3, 0.45)
    ax.set_xlabel("training days used (ACRAS2-8)")
    ax.set_ylabel("validation score")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", color="0.9", linewidth=.5)
    fig.tight_layout(pad=0.6)
    if save:
        fig.savefig(OUT / "learning.pdf")
        plt.close(fig)
    return fig


# The best network of each station, trained on that station alone, and its dataset.
BEST_PER_STATION = {
    "ACRAS1-8": (ROOT / "data" / "datasets" / "detection-acras1-8-v1", ROOT / "data" / "runs" / "acras1-8_vlfspec_60s_job5271228"),
    "ACRAS2-8": (ROOT / "data" / "datasets" / "detection-acras2-8-v3", ROOT / "data" / "runs" / "acras2-8_vlfspec_60s_job5267939"),
}


def figure_detection() -> None:
    """Recall against sampled false-positive seconds on whole validation sets.

    Recall: share of the positive validation seconds scored above the threshold.
    False positives: the number of negative validation seconds above the threshold (a count,
    not a rate). The negatives are the sampled ones of the dataset (near, aircraft, random,
    quiet), not every second of the period.
    """
    from score_by_station import load_validation

    bands = ((0, 2000, "0-2 km", GREEN, "-"), (2000, 3000, "2-3 km", BLUE, "--"),
             (3000, 5000, "3-5 km", RED, ":"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    handles = {}
    for ax, (station, (dataset, run)) in zip(axes, BEST_PER_STATION.items()):
        rows, logits, labels = load_validation(dataset, run)
        threshold = json.loads((run / "test_metrics.json").read_text())["val_best_f1"]["threshold_logit"]
        negative, positive = logits[labels == 0], logits[labels == 1]
        cut = np.unique(np.quantile(logits, np.linspace(0.0, 1.0, 600)))
        alarms = np.array([(negative > c).sum() for c in cut])  # false positives (seconds)
        ranges = rows["min_range_m"].to_numpy()
        for low, high, name, colour, line_style in bands:
            in_band = (labels == 1) & (ranges > low) & (ranges <= high)
            recall = np.array([(logits[in_band] > c).mean() for c in cut])
            handles[name], = ax.plot(alarms, recall, color=colour, linewidth=1, linestyle=line_style)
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


def restyle_detection(path: Path) -> None:
    """Keep the existing vector curves exact when original scores are absent.

    Optional presentation dependency: PyMuPDF. Only RGB stroke/fill operators
    and band-specific dash styles change; vector geometry and text are checked.
    This is a restyle of the original plot, not a reconstruction of scores.
    """
    import re
    import pymupdf

    colours = {
        (0, 114, 178): (BLUE, "[3 2] 0 d"),
        (0, 158, 115): (GREEN, "[] 0 d"),
        (213, 94, 0): (RED, "[1 2] 0 d"),
        # Allow rerunning the restyle on an already styled PDF.
        tuple(bytes.fromhex(BLUE[1:])): (BLUE, "[3 2] 0 d"),
        tuple(bytes.fromhex(GREEN[1:])): (GREEN, "[] 0 d"),
        tuple(bytes.fromhex(RED[1:])): (RED, "[1 2] 0 d"),
    }
    document = pymupdf.open(path)
    geometry = [[(d["items"], d["rect"], d["type"], d["width"]) for d in page.get_drawings()] for page in document]
    text = [page.get_text() for page in document]
    operator = re.compile(rb"(?<![\w.])([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(RG|rg)\b")
    changes = 0

    def recolour(match):
        nonlocal changes
        rgb = tuple(round(float(match[i]) * 255) for i in (1, 2, 3))
        if rgb not in colours:
            return match[0]
        colour, dash = colours[rgb]
        values = tuple(v / 255 for v in bytes.fromhex(colour[1:]))
        changes += 1
        result = (" ".join(f"{v:.9f}" for v in values) + " " + match[4].decode()).encode()
        if match[4] == b"RG":
            result += b"\n" + dash.encode()
        return result

    for page in document:
        for xref in page.get_contents():
            styled = operator.sub(recolour, document.xref_stream(xref))
            # Matplotlib's legend reuses one graphics state: restore solid
            # black when a coloured band is followed by the all-distance key.
            styled = re.sub(rb"(?<![\d.])0(?:\.0+)?\s+G\b", b"0 G [] 0 d", styled)
            document.update_stream(xref, styled)
    if not changes:
        raise ValueError("No expected band colours found; original PDF was not overwritten")
    temporary = path.with_suffix(".restyled.pdf")
    document.save(temporary, garbage=4, deflate=True)
    document.close()
    with pymupdf.open(temporary) as checked:
        checked_geometry = [[(d["items"], d["rect"], d["type"], d["width"]) for d in page.get_drawings()] for page in checked]
        if geometry != checked_geometry or text != [page.get_text() for page in checked]:
            raise ValueError("Vector coordinates or text changed; original PDF was not overwritten")
    temporary.replace(path)
    print(f"restyled {path.name}: {changes} colour operators; all vector coordinates and text preserved")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", nargs="*", choices=("distance", "learning", "detection"),
                        default=["distance", "learning"], help="default: recorded aggregate figures only")
    parser.add_argument("--restyle-detection", action="store_true", help="restyle existing vector PDF; needs optional PyMuPDF")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in args.figures:
        if name == "detection":
            needed = [p for dataset, run in BEST_PER_STATION.values()
                      for p in (dataset / "rows.parquet", run / "val_scores.npz", run / "split.json", run / "test_metrics.json")]
            missing = [p.name for p in needed if not p.is_file()]
            if missing:
                parser.error("Cannot regenerate detection: missing saved artifacts: " + ", ".join(sorted(set(missing))))
        globals()[f"figure_{name}"]()
        print(f"wrote {name}.pdf from {'saved validation scores' if name == 'detection' else 'recorded summaries'}")
    if args.restyle_detection:
        restyle_detection(OUT / "detection.pdf")


if __name__ == "__main__":
    main()
