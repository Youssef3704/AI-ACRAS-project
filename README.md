# Detecting helicopters near Geneva from ground-station acoustics

CS-433 Machine Learning (ML4Science), EPFL, with IAV and armasuisse Science and
Technology. Authors: Ilias Sokolis, Youssef Ben Salem, Youssef Masmoudi.

For every second of a station's recording, the model predicts whether a tracked
helicopter is within 5 km (slant range) early enough for its sound to be arriving.
Input: the last 60 s of 1 Hz processed acoustics from an ACRAS station plus the
current weather. Labels come from ADS-B flight tracks.

The report is [`docs/report/report.pdf`](docs/report/report.pdf) and the slides
are [`docs/presentation/presentation.pdf`](docs/presentation/presentation.pdf).

**Contents:** [Results](#results) · [Setup](#1-setup) ·
[Saved results](#2-check-the-saved-results-no-data-needed) ·
[Full pipeline](#3-rerun-the-pipeline-end-to-end) ·
[GPU cluster](#4-training-on-the-scitas-gpu-cluster) ·
[Notebooks](#5-exploratory-notebooks) · [Report](#6-build-the-report) ·
[Code map](#7-code-map) · [Tests](#8-tests) ·
[Data collection](#appendix-details-of-data-collection)

## Results

Baselines and networks are scored on the same rows. One seed per model;
validation is used for all choices. See the report for intervals and limits.

| Station | Model | Val AUC | Val AP | Test AUC | Test AP |
|---|---|---|---|---|---|
| ACRAS2-8 | boosting, 42 sound features | 0.653 | 0.355 | 0.661 | 0.356 |
| ACRAS2-8 | CNN-Transformer, VLF spectrogram + weather | 0.697 | 0.398 | 0.701 | 0.368 |
| ACRAS1-8 | boosting, 42 sound features | 0.697 | 0.508 | 0.704 | 0.468 |
| ACRAS1-8 | CNN-Transformer, VLF spectrogram + weather | 0.742 | 0.566 | 0.762 | 0.540 |

AUC is 0.99 within 2 km at ACRAS1-8 (0.91 at ACRAS2-8) and about 0.68 beyond 3 km.

## 1. Setup

Python 3.10 or newer (developed with 3.12.9).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,storage,training,analysis]"
```

Use the editable install: database migrations read the root `sql/` directory.
With an older NVIDIA driver, install a matching PyTorch build first, for example
`pip install torch --index-url https://download.pytorch.org/whl/cu126`.

Libraries, with the versions of the development machine (the cluster versions
were not recorded):

| Library | Version | Used for |
|---|---|---|
| PyTorch [1] | 2.13.0 | the network and its training |
| NumPy | 2.0.1 | arrays, memory-mapped frame storage |
| pandas | 2.2.3 | tables of rows, flights, weather |
| PyArrow | 20.0.0 | Parquet files |
| scikit-learn [2] | 1.6.1 | metrics, logistic regression and boosting baselines |
| SciPy | 1.15.2 | statistics in the analyses |
| Matplotlib | 3.10.0 | figures |
| Requests | 2.34.2 | ACRAS API client |
| psycopg (binary) | 3.3.4 | PostgreSQL access |
| pytest | 9.1.1 | tests |
| Jupyter | 1.1.1 | notebooks |

[1] Paszke et al., *PyTorch: An Imperative Style, High-Performance Deep Learning
Library*, NeurIPS 2019. [2] Pedregosa et al., *Scikit-learn: Machine Learning in
Python*, JMLR 12, 2011.

Other requirements: PostgreSQL 14+ (only to collect data; `docker compose up -d db`
provides one) and, for the report, LaTeX (see section 6).

### Data availability

The ACRAS data is restricted: it needs an API key from the host partners (IAV,
armasuisse) and cannot be redistributed. Datasets (6-9 GB each) and raw
acoustics are therefore not in Git. With a key, steps 1-3 of section 3 rebuild
them from the API. **The trained checkpoints and their scores are in the
repository.**

## 2. Check the saved results (no data needed)

Each folder of `data/runs/` holds `best.pt` (best validation AP), `manifest.json`
(dataset description), `split.json` (days of each split), `test_metrics.json`
and, for the main runs, `val_scores.npz`. The folder name is
`station_inputs_variant_jobNUMBER`.

| Run folder | Model |
|---|---|
| `acras2-8_vlfspec_60s_job5267939` | final, ACRAS2-8 |
| `acras1-8_vlfspec_60s_job5271228` | final, ACRAS1-8 |
| `pooled_vlfspec_60s_job5273697` | both stations |

Print the validation and test scores of a final model:

```bash
python - <<'EOF'
import json, numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

run = "data/runs/acras2-8_vlfspec_60s_job5267939"
val = np.load(f"{run}/val_scores.npz")
print("val  AUC", roc_auc_score(val["labels"], val["logits"]),
      "AP", average_precision_score(val["labels"], val["logits"]))
test = json.load(open(f"{run}/test_metrics.json"))
print("test AUC", test["auc"], "AP", test["ap"])
EOF
```

## 3. Rerun the pipeline end to end

The commands below are for ACRAS2-8 (`detection-acras2-8-v3`). For ACRAS1-8, use
`--station ACRAS1-8` and the name `detection-acras1-8-v1`.

### Step 1: configure and collect the raw data

```bash
cp -n .env.example .env          # then set ACRAS_API_KEY, ACRAS_ZONE_ID, DATABASE_URL
set -a; source .env; set +a      # the code does not read .env itself
docker compose up -d db          # or use any PostgreSQL 14+ server
python scripts/download_data.py --source all \
  --start 2025-08-07T00:00:00Z --end 2026-12-07T00:00:00Z \
  --zone-id "$ACRAS_ZONE_ID" --station-name ACRAS2-8 --execute
```

Never commit `.env`. Flights, weather and acoustics go into PostgreSQL and
Parquet files under `data/sonic/`. Downloading the audio takes hours; to fetch
only the audio the dataset needs, use `--source flight` and `--source meteo`
here and let step 2 fetch the rest with `--fetch-sonic`. Details are in the
[appendix](#appendix-details-of-data-collection).

### Step 2: build the detection dataset

```bash
python scripts/build_dataset.py --name detection-acras2-8-v3 \
  --zone "$ACRAS_ZONE_ID" --station ACRAS2-8 \
  --start 2025-08-07T00:00:00Z --end 2026-12-07T00:00:00Z \
  --execute --fetch-sonic         # without these two flags: prints the plan only
python scripts/check_dataset.py data/datasets/detection-acras2-8-v3
```

Several `--station` flags give a pooled dataset. Memory use is bounded: one
station and one 4 h block at a time, each frame stored once in `frames.bin`, rows
indexed by `rows.parquet` and `segments.parquet`. The labelling and sampling
parameters (5 km radius, 15 s label window, 60 s history, about 5 negatives per
positive, 30 s guard) are the defaults of `DatasetSpec` and are recorded in the
dataset's `manifest.json`.

### Step 3: flag helicopters just outside the radius

```bash
python scripts/flag_distant_helicopters.py data/datasets/detection-acras2-8-v3
```

Writes `ring.parquet`: negatives with a helicopter within 8 km. They are dropped
from training only; validation and test keep them.

### Step 4: split by days and normalise

```bash
python scripts/prepare_training.py data/datasets/detection-acras2-8-v3
```

Chronological whole-day split (70% / 15% / 15%, one day embargo) and mean and
standard deviation of the training days only, written as `split.json` and
`normalization.npz` beside the dataset.

### Step 5: train and evaluate the network

```bash
python scripts/train.py data/datasets/detection-acras2-8-v3 \
  --series vlfSpectrogram --weight-decay 1.0 --patience 8 --seed 0 --out data/runs/my-run
```

This is the configuration of the final models: VLF spectrogram plus weather,
AdamW, learning rate 3e-4, weight decay 1.0, batch 64, early stopping on
validation AP. The best checkpoint is saved and the test split is scored once at
the end (`test_metrics.json`). A GPU is needed in practice (section 4). To check
the wiring first, add `--max-train-rows 256 --epochs 30 --no-early-stop`; the
loss should go to about 0.

The ablations of the report are options of the same script (`--series`,
`--history`, `--train-days-fraction`, `--train-stride`,
`--train-negatives-fraction`, `--windy-negative-weight`, `--pooled-bins`,
`--max-range`); `--help` lists them all.

The original job logs, which hold the exact command lines, are not in the
repository. The command above is reconstructed from the working notes and has not
been rerun from scratch: expect scores close to, not identical to, the table.

### Step 6: baselines and intervals

```bash
# logistic regression and boosting on the same split; --test also scores the test days
python scripts/baseline.py data/datasets/detection-acras2-8-v3 --test --no-weather \
    --out data/runs/baseline-acras2-8-v3-noweather
python scripts/baseline.py data/datasets/detection-acras2-8-v3 --test \
    --out data/runs/baseline-acras2-8-v3          # same, with weather

# 95% day-level bootstrap intervals, network against baselines
python scripts/uncertainty.py data/datasets/detection-acras2-8-v3 \
    data/runs/acras2-8_vlfspec_60s_job5267939 data/runs/baseline-acras2-8-v3-noweather
```

### Step 7: further analyses and figures

```bash
python scripts/recall_by_distance.py data/datasets/detection-acras2-8-v3 data/runs/my-run/best.pt
python scripts/score_by_station.py data/datasets/detection-pooled-v1 data/runs/RUN
python scripts/smooth_scores.py data/datasets/detection-pooled-v1 data/runs/RUN
python scripts/low_frequency_noise.py data/datasets/detection-acras2-8-v3
python scripts/make_figures.py --figures distance learning
```

`make_figures.py` draws from the numbers in `analysis/reported_results.json`; it
neither reads data nor trains. `--restyle-detection` additionally needs PyMuPDF.

## 4. Training on the SCITAS GPU cluster

`cluster/` sends the code and a built dataset to Kuma and runs `scripts/train.py`
as a job. It needs your EPFL username (`GASPAR`), the EPFL network or VPN, and
`rsync`.

```bash
# on your computer, from the repository root
bash cluster/push.sh GASPAR@kuma.hpc.epfl.ch data/datasets/detection-acras2-8-v3

# on Kuma
ssh GASPAR@kuma.hpc.epfl.ch
cd ~/acras/code
bash cluster/setup.sh                  # first time only; ends with "ready:"
sbatch --time=00:30:00 cluster/kuma.sbatch detection-acras2-8-v3 \
    --epochs 1 --max-train-rows 5000 --max-eval-rows 2000       # quick test
sbatch cluster/kuma.sbatch detection-acras2-8-v3 \
    --series vlfSpectrogram --weight-decay 1.0 --patience 8 --seed 0
squeue --me                            # PD = waiting, R = running
tail -F logs/acras-train-NUMBER.out    # appears once the job starts

# on your computer, when the job has ended
rsync -azP GASPAR@kuma.hpc.epfl.ch:acras/runs/ data/runs/
```

Each job writes `acras-train-NUMBER/` with `best.pt`, `test_metrics.json`, the
split, the dataset manifest and the code version.

- After changing the code, push again without the dataset, while no job is
  waiting or running (a job reads the code when it starts).
- A job stops after 12 h (`sbatch --time=24:00:00` to change it). `best.pt` is
  saved at each improvement; the test scores are then missing.
- Kuma is billed, about CHF 0.21 per hour for the L40S GPU used here.
- `cluster/jed.sbatch` only tests the chain on Jed, which has no GPU.

| Problem | Meaning |
|---|---|
| host not resolved, or connection times out | the VPN is off |
| `.../acras/code`: no such directory | you are still on your computer |
| `Invalid qos specification` | list your queues: `sacctmgr show assoc user=$USER format=account%15,partition%15,qos%60` |
| `GPU: NOT AVAILABLE` | the job stops on purpose rather than train on the CPU |
| `No dataset at ...` | give the dataset folder's name, not its path |

## 5. Exploratory notebooks

```bash
jupyter lab analysis/
```

1. `exploratory.ipynb`: source coverage, channel availability, traffic counts.
2. `acras2-8-dataset-inspection.ipynb`: dataset balance, distance mix, features,
   baselines and analysis of the trained model.

They need no credentials, make no API calls and train nothing. Cells that need a
local dataset print a message and skip when it is missing; set
`ACRAS_EDA_DATASET` to inspect another build. Reading the local database is off
unless `READ_STORED_DATA` is set in the first notebook. Recorded report numbers
are in `analysis/reported_results.json` and run totals in
`analysis/verified_run_summaries.json`. Clear outputs that show restricted
measurements before sharing a notebook.

## 6. Build the report

```bash
sudo apt install texlive-latex-recommended texlive-latex-extra texlive-publishers \
    texlive-fonts-recommended latexmk
cd docs/report && latexmk -pdf -bibtex report.tex
cd ../presentation && latexmk -pdf presentation.tex   # slides; also need beamer and pgfplots
```

## 7. Code map

```text
src/acras/
  api.py, config.py, db.py       API client, settings, PostgreSQL access
  extractors/                    download flights, weather, acoustics, references
  loaders/                       read what was downloaded back as tables
  storage/parquet.py             immutable hourly acoustic Parquet files
  dataset_preparation/           labelling, negative sampling, bounded-memory builder
  training/                      dataset, model, training loop, normalisation, splits
scripts/
  download_data.py               collect raw data
  build_dataset.py               build a detection dataset
  check_dataset.py               sanity-check it
  flag_distant_helicopters.py    mark ambiguous negatives (ring)
  prepare_training.py            split by days and normalise
  train.py                       train and evaluate the network
  baseline.py                    logistic regression and boosting baselines
  uncertainty.py                 day-level bootstrap intervals
  recall_by_distance.py, score_by_station.py, smooth_scores.py,
  low_frequency_noise.py         analyses of the report
  make_figures.py                figures of the report
cluster/                         SCITAS job scripts
analysis/                        exploratory notebooks
docs/report/, docs/presentation/ report and slides (LaTeX and PDF)
docs/report_notes.md             working notes with every experiment
data/runs/                       trained checkpoints and their results
data/datasets/, data/sonic/      datasets and raw acoustics (not in Git)
sql/, tests/, compose.yaml       database schema, tests, local PostgreSQL
```

## 8. Tests

```bash
python -m pytest -q
```

The tests use synthetic data. Database tests are optional and need a disposable
database: `ACRAS_TEST_DATABASE_URL="$DATABASE_URL" python -m pytest tests/test_database.py -q`.

## Appendix: details of data collection

Acoustic extraction takes station names (`--station-name`, repeatable) and
tracks each independently; flights and weather are collected per zone, and every
zone must contain a selected station. `--dry-run` previews a download without
credentials or a database. Use `--source flight`, `meteo` or `sonic` for one
source. Successful intervals are skipped on the next run and failed ones are
retried (`--no-resume` fetches everything again); failures give a nonzero exit
status. An empty weather response is neither a failure nor zero-valued weather.

| Source | Location parameter | API maximum | Window used |
|---|---|---|---|
| Flight | zoneId | 1 hour | 1 hour |
| Weather | zoneId | 1 day | 6 hours |
| Acoustic | stationName | 1 hour | 10 minutes |

Bounds include a time zone and use whole seconds; windows are `[start, end)` and
timestamps are stored in UTC. Each station, series and hour has one current
Parquet file under `data/sonic/<station>/<series>/<year>/<month>/<day>/<hour>/`.
New batches are merged, sorted and deduplicated, and conflicting values fail
instead of overwriting. A new file is installed before its database entry
commits, so a failed transaction leaves the previous file in place. Raw
waveforms are not stored: they exist only in the live replay.
