"""Verify report aggregates from saved artifacts in a local Git revision.

    python scripts/audit_report_evidence.py --ref a5f9879 \
        --out analysis/verified_run_summaries.json

Read-only Git access: no fetch, checkout, network, training or test-set scoring.
Existing validation predictions are reduced in memory. Only approved aggregate
counts/metrics are written; tracking identifiers, credentials and predictions
are not exported. Checkpoints are read with torch's weights_only=True.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "ACRAS2-8": "acras2-8_vlfspec_60s_job5267939",
    "ACRAS1-8": "acras1-8_vlfspec_60s_job5271228",
    "pooled": "pooled_vlfspec_60s_job5273697",
}


def git_bytes(ref: str, path: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=ROOT)


def audit(ref: str) -> dict:
    import torch

    commit = subprocess.check_output(["git", "rev-parse", f"{ref}^{{commit}}"], cwd=ROOT, text=True).strip()
    output = {
        "source_commit": commit,
        "method": "Validation metrics recomputed from locally committed logits/labels; test metrics read from existing JSON, not rescored. No model inference or training.",
        "runs": {},
    }
    for station, name in RUNS.items():
        prefix = f"data/runs/{name}"
        manifest = json.loads(git_bytes(commit, f"{prefix}/manifest.json"))
        split = json.loads(git_bytes(commit, f"{prefix}/split.json"))
        metrics = json.loads(git_bytes(commit, f"{prefix}/test_metrics.json"))
        checkpoint = torch.load(io.BytesIO(git_bytes(commit, f"{prefix}/best.pt")),
                                map_location="cpu", weights_only=True)
        with np.load(io.BytesIO(git_bytes(commit, f"{prefix}/val_scores.npz")), allow_pickle=False) as saved:
            scores = saved["logits"].astype("float64")
            labels = saved["labels"].astype("int64")
        threshold = float(metrics["val_best_f1"]["threshold_logit"])

        def operating_point(cut: float, inclusive: bool) -> dict:
            predicted = scores >= cut if inclusive else scores > cut
            positive = labels == 1
            tp = int((predicted & positive).sum())
            fp = int((predicted & ~positive).sum())
            fn = int((~predicted & positive).sum())
            return {"threshold_logit": cut, "comparison": ">=" if inclusive else ">",
                    "tp": tp, "fp": fp, "precision": tp/(tp+fp),
                    "recall": tp/(tp+fn), "f1": 2*tp/(2*tp+fp+fn),
                    "fpr": fp/int((~positive).sum())}

        best = operating_point(threshold, True)
        if abs(best["f1"] - metrics["val_best_f1"]["f1"]) > 1e-10:
            raise ValueError(f"Saved best F1 does not match validation scores: {name}")
        val_auc, val_ap = float(roc_auc_score(labels, scores)), float(average_precision_score(labels, scores))
        if abs(val_auc-checkpoint["val"]["auc"]) > 1e-6 or abs(val_ap-checkpoint["val"]["ap"]) > 1e-6:
            raise ValueError(f"Checkpoint validation metrics do not match saved scores: {name}")
        assigned_days = sum(len(days) for days in split["splits"].values())
        unique_days = set().union(*(set(days) for days in split["splits"].values()))
        if len(unique_days) != assigned_days:
            raise ValueError(f"Saved split assigns a day more than once: {name}")
        output["runs"][station] = {
            "run": name, "artifact_path": prefix,
            "dataset": manifest["name"], "period": manifest["range"],
            "counts": manifest["counts"],
            "frames": {"count": manifest["frames"]["shape"][0], "bytes": manifest["frames"]["bytes"]},
            "split": {"days": {part: {"count": len(days), "first": min(days), "last": max(days)}
                                for part, days in split["splits"].items()},
                      "embargo_days": split["embargo_days"], "unassigned_observed_days": manifest["counts"]["group_days"]-assigned_days},
            "validation": {"rows": int(len(labels)), "positive": int(labels.sum()),
                           "negative": int((labels==0).sum()), "auc": val_auc, "ap": val_ap,
                           "best_f1": best,
                           "original_plot_strict_threshold": operating_point(threshold, False),
                           "rounded_threshold": operating_point(round(threshold, 2), True)},
            "test_reported_json": {"auc": metrics["auc"], "ap": metrics["ap"],
                                   "rows": sum(g["rows"] for g in metrics["by_source"].values())},
            "checkpoint": {"epoch": checkpoint["epoch"], "history_seconds": checkpoint["history_seconds"],
                           "parameter_count": sum(t.numel() for t in checkpoint["state_dict"].values())},
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="a5f9879", help="existing local Git revision; never fetched")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/verified_run_summaries.json")
    args = parser.parse_args()
    result = audit(args.ref)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n")
    for station, run in result["runs"].items():
        val = run["validation"]
        print(f"{station}: saved validation AUC {val['auc']:.6f}, AP {val['ap']:.6f}, "
              f"FP {val['best_f1']['fp']:,}; original test metrics read, not rescored")


if __name__ == "__main__":
    main()
