# Exploratory analysis

Read the notebooks in this order:

1. `exploratory.ipynb`: acoustic detectability, source coverage and channel
   availability, plus optional paired real spectra, level changes and peaks.
2. `acras2-8-dataset-inspection.ipynb`: Stage A initial dataset exploration,
   Stage B engineered features/classical baselines, Stage C post-training neural
   comparisons, ROC/PR, environmental conditions, distance and learning curves.

Install the project's existing analysis and training extras:

```bash
python -m pip install -e ".[storage,training,analysis]"
jupyter lab analysis/
```

Both notebooks execute from the repository root or `analysis/`. Their default
configuration requires no credentials and performs no API calls, downloads or
training. Missing local datasets cause measurement cells to print a skip message;
they do not trigger collection or substitute synthetic research data.

The data-source notebook optionally reads an existing local database when
`READ_STORED_DATA` is explicitly enabled. Supply `DATABASE_URL`, `ACRAS_ZONE_ID`
and optionally `ACRAS_DATA_DIR` in the process environment. It uses read-only
database access and loader `.read()` methods, never fetching `.load()` methods.
No API key is needed and `.env` is never read or displayed by the notebooks.

The dataset notebook defaults to `data/datasets/detection-acras2-8-v3`.
Set `ACRAS_EDA_DATASET` to inspect another completed build, including ACRAS1-8
or a pooled dataset. Indices are read through the project's existing readers;
acoustic plots use two history windows or at most 1,000 sampled frames.
Aircraft identifiers are counted internally, not printed as a directory of tracks.
Clear restricted measurement outputs before saving or sharing a local run.

`reported_results.json` distinguishes teammate-reported classical baselines and
historical exploratory summaries from neural validation metrics verified against
existing local Git artifacts. `verified_run_summaries.json` records the latter
audit, run-manifest totals, threshold comparisons and checkpoint metadata.
Validation metrics were recomputed from saved logits; no model was retrained
and existing test JSON was read without rescoring. `eda_utils.py` prefers the validation metrics in
`data/runs/baseline-my-full[-no-weather]/metrics.json` when available, preserving
the source of each row. It never loads baseline test scores or fits models.

The baseline and neural comparisons use different builds, validation subsets
and training filters. Their AP difference is descriptive, not a paired estimate.
Passage proxies split each station/aircraft's positive stretches at gaps over
60 seconds; a positive day is never treated as one helicopter. The per-row
minimum distance can be shared by simultaneous helicopters and is not a full
individual trajectory.


The default execution now includes eleven aggregate figures: two in the source
notebook (historical traffic and frame dimensions) and nine in the dataset
notebook (build balance, sampling pools, type concentration, distance mix,
condition scores, model comparisons, actual neural ROC/PR curves, and the
combined distance/learning analysis). Each figure has its source and an
interpretation. Historical summaries and later post-hoc experiments are labelled
separately; they are not presented as a fabricated chronological record.

The neural ROC/PR cell reads logits and labels directly from local Git objects
at `a5f9879`. It never fetches a remote repository and displays only aggregate
curves. In a source archive without those objects, the cell skips and the
sanitised audit metrics remain readable. Acoustic event plots still require
`manifest.json`, `rows.parquet`, `segments.parquet` and `frames.bin`; an optional
paired LF/VLF comparison is provided in the source notebook, with no synthetic
fallback. It selects a nearest tracked positive and seeded random/quiet negative
at the same station. Colour scales are shared within each series across examples;
mean-level traces, spectral prominence and mean spectra use separate panels.
Stored-level means are descriptive proxies, not calibrated acoustic intensity.
The dataset notebook's optional feature examples also use separate panels for
each feature and statistic, avoiding mixed raw scales.

The shared palette is defined in `eda_utils.PALETTE`: neural blue, classical
orange, close/positive green, difficult-case red and background gray. Labels,
markers and line styles preserve meaning without colour. The paper plotting
script uses the same palette and recorded learning/distance constants.

Reproduce the saved-artifact audit without network or training:

```bash
python scripts/audit_report_evidence.py --ref a5f9879 \
  --out analysis/verified_run_summaries.json
```

This audit resolved the false-positive discrepancy through exact versus rounded
thresholds and corrected ACRAS1-8 validation AUC from the notes' .745 to .742.
It also confirmed 168,032 ACRAS1-8 positive rows across 485 observed days.
The original row indices are still needed to audit each omitted split row,
passage definitions, distance bands and environmental subgroup membership.

Final default execution: 13 source-notebook code cells and 18 dataset-notebook
code cells pass with 11 aggregate figures. Measurement branches skip explicitly
without raw local files; they have not been executed against real frames here.
