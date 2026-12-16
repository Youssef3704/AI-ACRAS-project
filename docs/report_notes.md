# ACRAS helicopter detection: working notes for the report

Session of 9–10 December 2026. These are notes, not report text. Numbers are
copied from the run logs and analysis scripts of that session; anything marked
*untested* or *inferred* was not measured.

## 1. Task and data

- Binary detection, per second: is a helicopter within 5 km (slant range) of
  station ACRAS2-8 early enough for its sound to be arriving? Label window 15 s
  (5 km / 343 m/s), model input 60 s of 1 Hz frames.
- Inputs per second: `lfSpectrogram` (801 bins, 40–800 Hz), `lfAzimuth` (180),
  `lfElevation` (45), `vlfSpectrogram` (200 bins, 0–40 Hz), plus weather.
- Dataset `detection-acras2-8-v3`, 7 Aug 2025 to 7 Dec 2026: 687,543 rows,
  110,499 positive (16.1%), 2,102,161 frames (6.1 GB).
- Chronological split by whole days (1 day embargo):

| Split | Rows | Share positive | Days |
|---|---|---|---|
| train | 447,473 | 15.8% | Aug 2025 – 20 Jul 2026 |
| val | 143,285 | 17.1% | 22 Jul – 26 Sep 2026 |
| test | 93,799 | 15.7% | 27 Sep – Dec 2026 |

- Rows are highly redundant (neighbours share 59 of 60 s). Positive rows form
  only about 526 separate stretches in train and 150 in val (gap > 60 s).
- Closest distance of positive rows: under 1.5 km 1.0%, 1.5–2 km 3.3%, 2–3 km
  16.1%, 3–4 km 35.3%, 4–5 km 44.4%.
- Close passes (under 2 km):

| Split | Rows | Passes | Helicopters | Rows from top 3 helicopters |
|---|---|---|---|---|
| train | 3,504 | 65 | 14 | 82% |
| val | 680 | 13 | 4 (EC45, AS55) | 94% |
| test | 549 | 12 | 6 | 79% |

## 2. Training on SCITAS (Kuma)

Full procedure: section 4 of the root `README.md`. Problems met and fixed:

- The course account may only use QOS `academic` (`normal` and `debug` are refused).
- Default PyTorch (CUDA 13.2) did not see the GPU, whose driver stops at 12.6:
  `setup.sh` installs the `cu126` build.
- `push.sh` asked for the password three times: it now reuses one connection.
- Jobs copy the dataset from `/home` to `/scratch`; results stay in `~/acras/runs`.

## 3. Models

- Per-series 1D convolutions over frequency, projection to one token per second,
  transformer encoder, pooling over the label window, weather as a multiplicative
  gate, linear head. Loss: BCE with `pos_weight`; AdamW, lr 3e-4, gradient clip 1.
- Large: channels 32-64-64, width 192, 3 layers, dropout 0.1: 1,210,049 parameters
  (transformer 891,072).
- Small: channels 16-32-32, width 64, 1 layer, dropout 0.3: 101,313 parameters
  (transformer 33,472).

## 4. Experiments

Validation AP is the selection metric. Guessing gives AP ≈ 0.17 (5 km task).
Each row is a single run with seed 0.

| Run | Change | Best val AP | Val AUC | Test AP / AUC | Observation |
|---|---|---|---|---|---|
| 5251764 | large, weather, decay 0.01 | 0.384 (ep 1) | 0.676 | – | train loss 0.78→0.09, val loss 2.1→11.4 |
| 5252372 | large, no weather | 0.378 (ep 1) | 0.657 | 0.380 / 0.663 | same overfitting: weather is not the cause |
| 5252872 | small model | 0.389 (ep 1) | 0.667 | – | slower overfitting, same score |
| 5264883 | small, 5–8 km negatives removed from train | 0.369 | 0.650 | – | no gain |
| 5265028 | + weight decay 1.0 | **0.404** (ep 2) | 0.692 | 0.362 / 0.706 | overfitting gone, slight underfitting |
| (not noted) | weight decay 0.3 | 0.394 (ep 2) | 0.673 | – | overfits again (val AP 0.31 at ep 5) |
| 5266148 | decay 1.0, **max pooling and batch 256** | 0.394 (ep 7) | 0.667 | 0.388 / 0.692 | stable; two changes at once |

Conclusion so far: model size, weather, label cleaning, regularisation and pooling
all land around val AP 0.37–0.40. Differences of 0.01–0.04 are within the
epoch-to-epoch noise.

### Overfitting at the start, and weight decay

**Symptom (run 5251764, large model, AdamW decay 0.01, ACRAS2-8).** Train loss
fell from 0.78 to 0.09 while val loss rose from 2.1 to 11.4. The best val AP came
at epoch 1 (0.384) and every later epoch was worse: the model memorised the
training seconds. Neighbouring rows share 59 of their 60 seconds of audio and
every pass gives hundreds of near-identical rows, so memorising is easy.

**What did not fix it:**
- Removing weather (5252372): same curve, so the weather gate is not the cause.
- A smaller model, 101,313 parameters instead of 1,210,049 (5252872): overfit
  more slowly, same best score.
- Dropping 5–8 km negatives from train (5264883): no gain.

**What fixed it: weight decay 1.0** (5265028, small model). Overfitting stopped,
best val AP 0.404 at epoch 2, val AUC 0.692. Decay 0.3 was not enough: it
overfit again (val AP 0.31 by epoch 5). 1.0 is 100 times the AdamW default used
at first.

**Why it works here.** AdamW multiplies every weight by `1 − lr × decay` at each
step: 3 × 10⁻⁶ at decay 0.01, 3 × 10⁻⁴ at decay 1.0. Over the roughly 6,700
steps of an epoch (batch 64) that is about 0.13 of the original size if the
gradients were zero, against 0.98 at decay 0.01. Weights stay small unless the
gradient keeps asking for them, which stops the model storing individual
seconds. This is arithmetic from the update rule, not something measured.

**Side effects.**
- Slight underfitting: train loss stays at about 0.72–0.74 and does not go to 0.
- It depends on the number of steps. Batch 256 means a quarter of the steps,
  so a quarter of the decay per epoch: the 3 km run with batch 256 (5266126)
  overfit more than batch 64 (5265709).
- Every later run uses `--weight-decay 1.0 --patience 8`.
- After this, the score no longer changed with model size, inputs, history,
  negatives, or pooling (all within about 0.01–0.02 AP): overfitting was the
  early problem, and the limit afterwards is elsewhere.

Not tested: decay between 0.3 and 1.0, or above 1.0 (`--lr 1e-4 --weight-decay 3.0`
keeps the decay per step and was never run).

### 3 km variant (`--max-range 3000`)

Positives farther than 3 km are left out of all splits (not relabelled). Train
positives drop from ~70,800 to ~11,400, `pos_weight` ≈ 32, share positive in val
≈ 6%. AP is not comparable with the 5 km task.

| Run | Batch | Best val AP | Val AUC | Observation |
|---|---|---|---|---|
| 5265709 | 64 | 0.242 | ~0.65 | val loss 3–6, flat AP |
| 5266126 | 256 | 0.230 | ~0.66 | overfits more: fewer steps means less decay per epoch |

The comparison on `0-3 km` AUC is **still missing** for 5266126. The 5 km model
5266148 scores: 0–2 km 0.919, 2–3 km 0.644, 0–3 km 0.669, 3–5 km 0.666.

### Baseline: logistic regression on 10 band levels

`python -m acras.training.logistic_regression_baseline <dataset>`

| Window | Val AUC | Val AP |
|---|---|---|
| 16 s | 0.575 | 0.218 |
| 60 s | 0.588 | 0.232 |

Best F1 over thresholds on val: 0.301 (16 s), 0.308 (60 s); flagging every row
gives 0.292. The network reaches 0.39. It also gets weather, which the baseline
does not.

The network (AP 0.40) learns clearly more than band loudness.

### Smoothing over time (`scripts/smooth_scores.py`, pooled run 5273697)

Replace each row's score by the mean logit (or the share of seconds above a
cutoff) of the last N seconds of the same station, from the saved validation
scores. Only rows with 15 whole seconds of history are judged, for every N, so
that N = 1 (no smoothing) is scored on the same rows. Threshold tuned on the
earlier half of the validation days, all numbers from the later half (106,020
rows). Negatives come in blocks of about 20 s, so N above 15 is not possible.

| Window (mean logit) | AUC | AP | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 1 s (none) | 0.683 | 0.611 | 0.725 | 0.698 | 0.340 | 0.458 |
| 5 s | 0.685 | 0.612 | 0.726 | 0.702 | 0.341 | 0.459 |
| 10 s | 0.686 | 0.615 | 0.727 | 0.704 | 0.344 | 0.462 |
| 15 s | 0.688 | 0.617 | 0.727 | 0.697 | 0.354 | 0.470 |

Voting on the share of seconds above a cutoff does slightly more (AUC 0.627 to
0.645 at 15 s) but stays below the plain mean. **Smoothing gives almost
nothing.** Likely reason (not tested): each score already reads 60 s of audio,
and neighbouring rows share 59 of them, so their scores are already close.
Not done: per-pass detection and false alarms per hour (needs continuous
audio); test scores are not saved by `train.py`.

### Recall by distance (run 5252872, val, threshold 0.5, 19.3% false alarms)

| Closest distance | Rows | Recall | Recall at 10% false alarms | AUC |
|---|---|---|---|---|
| 0–2 km | 680 | 87.1% | 74.7% | 0.933 |
| 2–3 km | 6,774 | 42.1% | 30.1% | 0.666 |
| 3–4 km | 7,337 | 40.7% | 30.0% | 0.656 |
| 4–5 km | 9,689 | 43.0% | 32.0% | 0.657 |

A step rather than a steady decline. Why 2–5 km is flat is unknown. The close
band rests on 13 passes by 4 helicopters: say "detected well in a small,
EC45-dominated sample", **not** "reliable under 2 km".

## 5. Data and pipeline checks

- 160 of 160 sampled series-frames in `frames.bin` are identical to the
  downloaded Parquet files.
- Normalised inputs have mean ≈ 0 and std ≈ 1 on all splits. Outlier: rain and
  precipitation reach 33–39 standard deviations (mostly zero, rare large values).
- Audio and flight clocks agree: over 86 passes under 2 km, the 300–700 Hz level
  is +17.5 dB at closest approach; peak at -1 s (about +5 s expected from sound
  travel, *untested* explanation: delayed flight timestamps).
- The labeller at 5 km reproduces 100% of dataset positives.
- No bug found in what was checked; this does not prove there is none.

### VLF direction

`vlfAzimuth` and `vlfElevation` are all zeros for ACRAS2-8 in the historical API
(8 dates, Aug 2025 – Dec 2026) and in the live replay (2 passes). They are
populated for ACRAS1-8 (5 dates). The model drops them for 2-8; it does use the
VLF spectrogram and the LF direction.

### Helicopters just outside the radius

`scripts/flag_distant_helicopters.py` marks negatives with a helicopter within
8 km (`ring.parquet`): 24,203 of 577,044 negatives (4.2%), mostly in the `near`
pool (9.9%). Removed from training only (16,170 rows).

One listening test: an EC45 at 6.3–7.8 km (8 Oct 2026) was 8–9 dB louder than a
no-aircraft clip 20 minutes earlier, with tones at 390, 486 and 612 Hz. A single
example, suggesting audibility beyond 5 km.

### Background noise (`scripts/low_frequency_noise.py`)

- 40–300 Hz: 32% of random background rows are louder than the median helicopter
  row (aircraft rows 67%, quiet days 19%).
- Strong daily cycle: 3–7% loud between 00 and 06 h, 23–41% between 06 and 20 h.
- Loud non-helicopter rows point to 60–80° more often (34%) than quiet ones (21%).
- Trains (Tannay station) are a hypothesis only, **not** shown.

### Listening to the raw signal

Raw audio is not on `/sonic-data/historic`: it comes from the live WebSocket
(`/api/live`, `REPLAY` on channel `RAW`, 60 s per request, 8 channels at 1600 Hz).
Local clips in `data/audio/` (not in Git): a close EC45 pass (643 m, 10 Sep
2026), the 6 km EC45 clip and its control.

## 6. Comparison with jet detection

Classmates report F1 ≈ 0.8 for jets. Their setup is unknown: ask for the split,
share of positives, distance, kind of negatives, how the threshold was chosen,
and AUC. Likely reasons jets are easier (*inferred*): louder, higher, regular
routes near Geneva airport, far more passes.

Our F1 at threshold 0.5 on test (run 5266148): precision 0.38, recall 0.33,
F1 ≈ 0.35. Best F1 over thresholds is now printed by `train.py` (not yet run on
a full model).

### Traffic near ACRAS2-8, 7 Dec 2025 – 7 Dec 2026 (from the flight table)

A pass is one aircraft inside the slant range, split after a gap over 5 minutes.
Airliners are ADS-B categories A3–A5, small aircraft A1–A2.

| Group | Passes ≤5 km | Per day | Aircraft | Passes ≤2 km |
|---|---|---|---|---|
| Helicopters | 639 | 1.8 | 61 | 76 |
| Airliners | 70,189 | 192 | 4,107 | 37,246 |
| Small aircraft | 16,580 | 45 | 1,765 | 8,430 |

Classmates' setup for jets (as relayed): 30 s windows, plane predicted in the
last 6 s, non-overlapping training windows, first version 12 days, about 15,000
of 70,000 windows positive. Split and radius unknown.

### Overlap at 3–5 km (loudness only)

At 300–700 Hz, helicopter seconds at 3–5 km average +7.3 dB over random/quiet
background, whose spread is ±9.3 dB: single-band AUC 0.65 (network: about 0.66).
Subtracting the quietest part of the row's own 60 s makes it worse (0.57–0.61).

### Learning curve (jobs 5267317–25, final)

2-8, small model, max pooling, decay 1.0, patience 8, 5 km. Best val AP / best-F1:

| Train days | Seed 0 | Seed 1 | Seed 2 | Mean AP | Mean F1 |
|---|---|---|---|---|---|
| 25% | 0.337 / 0.347 | 0.330 / 0.342 | 0.340 / 0.337 | 0.336 | 0.342 |
| 50% | 0.405 / 0.381 | 0.394 / 0.370 | 0.407 / 0.379 | 0.402 | 0.377 |
| 100% | 0.404 / 0.394 | 0.408 / 0.395 | 0.405 / 0.387 | 0.406 | 0.392 |

AP levels off at 50% (+0.004 afterwards); F1 still gains 0.015, in all seeds.
At 100% the days are the same for all seeds, so their spread there is only
initialisation and shuffling. More days of the same station are unlikely to help
much; this says nothing about other stations or other inputs.

### Input ablations (`--series`, `--history`)

Single seed each; compare with four inputs at 60 s (mean val AP 0.406).

| Run | Inputs | Best val AP | Status |
|---|---|---|---|
| 5267939 | VLF spectrogram, 60 s | ≥ 0.398 | finished |
| 5268342 | VLF spectrogram, 30 s | about 0.36 (full log not seen) | finished |
| 5267938 | LF spectrogram, 60 s | 0.292 at epoch 17 | unfinished |

5267939: best val F1 0.387; test AUC 0.701, AP 0.368. Val AUC by closest
distance: 0–2 km 0.910, 2–3 km 0.675, 0–3 km 0.696, 3–5 km 0.697. About the same
profile as the four-input model: the VLF band alone carries most of what the
model uses. The close-range jump suggests it responds to the helicopter; whether
part of the far-range score comes from wind or traffic by time of day is
*untested*.

30 s against 60 s (VLF only, one seed each):

| | 60 s | 30 s |
|---|---|---|
| Val best F1 | 0.387 | 0.358 |
| Val AUC 0–2 / 2–3 / 3–5 km | 0.910 / 0.675 / 0.697 | 0.906 / 0.673 / 0.662 |
| Test AUC / AP | 0.701 / 0.368 | 0.695 / 0.364 |

On val the longer history helps, mostly at 3–5 km; on test the difference is
very small, so the gain is not firmly established.

False alarm clips (six strongest, `data/audio/false_alarms/`, local only): no
aircraft logged for four; a GLEX at 2.4 km and an A320 at 14.7 km for the others.
Wind was light in most. Not yet listened to.

Planned: both spectrograms, four inputs with 30 s, VLF with 45 s.

### False alarm analysis (run 5267939, VLF spectrogram + weather, val)

Threshold at best F1 (logit -0.17): false-alarm rate 16.5%, recall 43.1%, 65% of
alarms are false. 19,594 false-alarm seconds in 1,527 episodes (median 8 s).

| Condition | False-alarm rate | Recall | AUC within group |
|---|---|---|---|
| quietest fifth (VLF level, last 16 s) | 14.4% | 55.3% | 0.782 |
| loudest fifth | 17.7% | 33.1% | 0.626 |
| calm third (wind) | 15.5% | 46.2% | 0.742 |
| windy third | 20.6% | 41.8% | 0.641 |
| 06–09 | 13.5% | 31.6% | 0.715 |
| 09–12 | 22.1% | 48.3% | 0.692 |
| 17–20 | 16.6% | 38.2% | 0.657 |
| 00–06 (small: 4,783 rows) | 6.0% | 95.8% | 0.988 |

- **Noise hurts mostly detection:** in loud seconds the model separates much worse,
  but raises only slightly more false alarms. (Loudness includes the helicopter
  itself, so this is not a clean measure of background.)
- **Wind** is the clearest measured factor.
- **Traffic or trains: not supported, not ruled out.** No rush-hour peak, and the
  loudest LF direction of false alarms is close to that of correct negatives
  (120–150°: 19.7% vs 16.0%). VLF has no direction at 2-8.
- Distant helicopters explain little: 5.8% of false alarms have one at 5–8 km
  (4.4% of correct negatives). Another aircraft is around in 32.4% (29.4%).
- Time of day does not explain the score: hour alone gives val AUC 0.516; model
  AUC on 08–19 h rows only is 0.653.
- The six strongest false alarms (one per day) are at or below median VLF level.
  Not listened to; helicopters without ADS-B are possible.

Note: "VLF only" runs still receive the weather variables.

### History and negatives results (VLF only, one seed each)

| Run | Setting | Val best F1 | Val AUC 0–2 / 2–3 / 3–5 km | Test AUC / AP |
|---|---|---|---|---|
| 5268342 | 30 s | 0.358 | 0.906 / 0.673 / 0.662 | 0.695 / 0.364 |
| 5269096 | 45 s | 0.382 | 0.900 / 0.644 / 0.681 | 0.699 / 0.371 |
| 5267939 | 60 s, all negatives | 0.387 | 0.910 / 0.675 / 0.697 | 0.701 / 0.368 |
| 5269280 | 60 s, half the negatives | 0.390 | 0.931 / 0.698 / 0.681 | 0.701 / 0.376 |

- History: 45 s is about as good as 60 s; test barely changes from 30 s up. No
  reason to rebuild for 120 s.
- Negatives: half of them do as well (best val AP 0.401, at the last allowed
  epoch, 20). More negatives of the same kind are unlikely to help.
- Windy weighting (5269281): finished. Overall unchanged (val best F1 0.392,
  AUC 0.691, AP 0.398; test AUC 0.704, AP 0.378). **No gain in wind:**

| Val wind third | AUC normal → weighted | False-alarm rate | Recall |
|---|---|---|---|
| calm | 0.742 → 0.745 | 15.4% → 16.4% | 46.1% → 50.2% |
| middle | 0.716 → 0.698 | 12.9% → 10.1% | 41.2% → 34.9% |
| windy | 0.641 → 0.623 | 20.4% → 7.7% | 41.6% → 27.9% |

  Windy AUC change, 95% range over resampled days: -0.061 to +0.016. The model
  learnt to say "helicopter" less often when windy, not to separate better.
  Consistent with wind hiding the sound (*inferred*).

### Negatives experiments: definitions

`--train-negatives-fraction 0.5` (does the number of negatives matter?) and
`--windy-negative-weight 3` (train negatives with wind above the train two-thirds
quantile, 11.5 km/h, repeated 3 times). Both training only; compare with VLF-only
60 s, run 5267939, overall and in the windy third (AUC 0.641 there).

### Station ACRAS1-8 (dataset `detection-acras1-8-v1`)

1,030,646 rows, 16.3% positive, ring filter on (20,412 train negatives dropped).
One seed each; VLF spectrogram, 60 s.

| | 2-8 (5267939) | 1-8 (5271228) | 1-8 + VLF direction (5271229) |
|---|---|---|---|
| Val best AP | 0.398 | 0.566 | 0.578 |
| Val best F1 (P / R) | 0.387 | 0.528 (0.71 / 0.42) | 0.530 (0.75 / 0.41) |
| Val AUC 0–2 km | 0.910 | 0.992 | 0.993 |
| Val AUC 2–3 km | 0.675 | 0.761 | 0.770 |
| Val AUC 3–5 km | 0.697 | 0.685 | 0.681 |
| Test AUC / AP | 0.701 / 0.368 | 0.762 / 0.540 | 0.758 / 0.557 |

- 1-8 is much better under 3 km and the same at 3–5 km.
- VLF direction adds nothing clear (differences within one-seed noise).
- 1-8 has far more close passes, so the close-range result is much better
  supported there:

| ≤2 km (train / val / test) | passes | helicopters | share of positives (val) |
|---|---|---|---|
| 1-8 | 254 / 69 / 37 | 40 / 15 / 12 | 11.8% |
| 2-8 | 65 / 13 / 12 | 14 / 4 / 6 | 2.8% |

  Why 2–3 km is also better at 1-8 (site noise, geography, flight paths) is not
  known. The stations are scored on their own validation rows.

### Finer frequency pooling (`--pooled-bins 16`), station 1-8, one seed

Hypothesis: 4 regions (10 Hz each for VLF) lose the rotor harmonic spacing.

| VLF spectrogram | 4 bins (5271228) | 16 bins |
|---|---|---|
| Val best AP | 0.566 | 0.572 |
| Val best F1 | 0.528 | 0.535 |
| Val AUC 0–2 / 2–3 / 3–5 km | 0.992 / 0.761 / 0.685 | 0.994 / 0.747 / 0.685 |
| Test AUC / AP | 0.762 / 0.540 | 0.762 / 0.554 |

No clear gain (all within one-seed noise). Train loss went lower (0.700 against
about 0.72) with no better validation score. Hypothesis not supported.

### Training rows 60 s apart (`--train-stride 60`, job 5282798), station 1-8, one seed

VLF spectrogram and weather, 4 pooled bins, decay 1.0, patience 20. Code version
`5d84bb3-dirty`. With a 60 s history, no two kept training rows share a frame.
Validation and test are unchanged.

Kept 26,759 of 629,237 training rows (4.3%), 2,109 positive (7.9%, against about
16% before: thinning also changed the class balance, and `pos_weight` follows it).

| | Stride 1 (5271228) | Stride 60 (5282798) |
|---|---|---|
| Val best AP | 0.566 | 0.564 (epoch 9) |
| Val best F1 (P / R) | 0.528 (0.71 / 0.42) | 0.520 (0.65 / 0.44) |
| Val AUC 0–2 / 2–3 / 3–5 km | 0.992 / 0.761 / 0.685 | 0.993 / 0.781 / 0.676 |
| Test AUC / AP | 0.762 / 0.540 | 0.747 / 0.518 |

- Validation is about the same: overlapping rows seem to add little (*inferred*,
  one seed each).
- Test is slightly lower (AP −0.022); not known whether that is noise.
- About 420 steps per epoch, against about 9,800: further experiments are much
  cheaper.
- Train loss stays near 0.89 (about 0.72 before). Not comparable as it is, since
  `pos_weight` differs.
- Not done: seeds 1 and 2.

### Pooled two-station run (job 5273697), VLF spectrogram, 4 bins

Val best AP 0.508, F1 0.471; val AUC 0–2 / 2–3 / 3–5 km 0.985 / 0.738 / 0.687;
test AUC 0.735, AP 0.477. Mixed over both stations, so not comparable with the
single-station runs. Split by station with `scripts/score_by_station.py`
(val days differ slightly from the single-station splits, so approximate):

| Val, VLF spectrogram | Alone | Pooled model |
|---|---|---|
| 1-8 AUC / AP / best F1 | 0.745 / 0.566 / 0.528 | 0.738 / 0.557 / 0.527 |
| 2-8 AUC / AP / best F1 | 0.697 / 0.398 / 0.387 | 0.685 / 0.395 / 0.393 |

Pooling neither helped nor hurt either station.

### Validation AUC differs between two halves of the same validation days

Pooled run 5273697, unsmoothed scores. Validation days cut in two: earlier half
14 Jul–18 Aug, later half 19 Aug–24 Sep.

| | Earlier | Later |
|---|---|---|
| AUC, all rows | 0.784 | 0.698 |
| AUC, ACRAS1-8 / ACRAS2-8 | 0.806 / 0.727 | 0.709 / 0.672 |
| Mean wind (km/h) | 9.4 | 8.3 |
| Rows in the windiest third | 41% | 27% |
| AUC, calm / middle / windy | 0.816 / 0.824 / 0.709 | 0.730 / 0.715 / 0.632 |
| Mean temperature (°C) | 27.3 | 21.6 |
| Ambient level of negatives, 0–40 Hz (1-8 / 2-8, raw dB) | −72.0 / −54.0 | −68.9 / −52.6 |
| Ambient level of negatives, 40–800 Hz (1-8 / 2-8, raw dB) | −99.3 / −83.9 | −97.2 / −82.7 |
| Share of positives within 2 / 2–3 / 3–5 km | 12.7 / 21.7 / 65.6% | 5.3 / 30.4 / 64.3% |
| AUC within 2 / 2–3 / 3–5 km | 0.979 / 0.842 / 0.727 | 0.991 / 0.709 / 0.670 |

- The later half is calmer, not windier, and AUC falls by about 0.09 in every
  wind group, so wind mix does not explain the gap.
- The later half is 1–3 dB louder in the background, a small effect.
- The later half has fewer positives within 2 km (5.3% against 12.7%), the easy
  ones, and does worse at 2–5 km. How much is a harder mix and how much is a
  worse detector on those days cannot be separated here. The later half holds
  few passes.
- Consequence: differences of about 0.01 between runs are small next to a
  difference of 0.09 between two stretches of one validation set. Report both
  halves, not one number.
- Same reason the smoothing table (later half, rows with 15 s of history) shows
  0.683 for the unsmoothed model while the whole validation set gives 0.724.

## 7. Limits to state in the report

- One station; helicopters without ADS-B are invisible to the labels.
- Few independent passes; most positives are faint (80% beyond 3 km).
- Single seed per run; epoch-to-epoch swings of up to 0.04 in AP.
- The test set was scored after every completed run. Settings were chosen on
  validation, but test is no longer fully unseen: say so.
- Best-F1 threshold is chosen and measured on validation: slightly optimistic.
- Scores are per second, not per pass. Per-pass detection and false alarms per
  hour would be more meaningful to a user (*not yet measured*).

## 8. Open experiments

1. **Learning curve** (`--train-days-fraction` 0.25, 0.5, 1.0; seeds 0, 1, 2):
   still rising means more data should help; flat means signal or inputs limit.
2. `0-3 km` AUC table of the 3 km run.
3. Max pooling vs mean at the same batch size; attention pooling.
4. `--lr 1e-4 --weight-decay 3.0` (same decay per step, smaller steps).
5. ACRAS1-8: done (with and without VLF direction); pooling both stations done
   with one shared normalisation (per-station normalisation not tried; the ring
   script now handles several stations).
6. Level changes within the 60 s window as extra inputs.
7. Mixing real close passes into real background (training days only).
8. Weather: clip or log-transform rain; keep only sound-related variables.

## 9. State of the code

- Everything described here is committed on GitHub (`main` and `training-fixes`),
  including the report draft in `docs/report/`. Datasets and audio clips are not
  in Git.
- Seven runs are in `data/runs/`, named `station_inputs_variant_jobNUMBER` (the
  job number is the one used in these notes). Other runs, including 5282798
  (stride 60), are not there.
- Runs show code version `…-dirty`, so they cannot be told apart by commit:
  use the options line at the top of each log.

## 10. Definitions

- **AUC (ROC):** chance that a random helicopter second scores above a random
  other second. Guessing 0.5.
- **AP:** average of the precision taken at each true helicopter row, walking
  down the ranked list. Guessing = share of positives.
- **F1:** harmonic mean of precision and recall at one threshold.
- **Weight decay (AdamW):** shrinks weights by `lr × decay` at every step; acts
  like ridge regularisation.

## 11. Report plan and requests of 12 Dec 2026

### Order of writing (4 pages, deadline 17 Dec 2026, 16:00)

1. **Introduction** (about 0.5 page): who needs helicopter detection near Geneva
   airport and why (noise monitoring, ACRAS network), what the task is (is a
   helicopter within 5 km in the last 15 s), why it is hard (hundreds of airliners a
   day, wind, traffic), what we did. No results yet (Ilias's choice); one
   sentence on the main finding can be added at the end.
2. Data section: written for ACRAS2-8 only; update for both stations and shrink
   to about 1.2 pages.
3. Models and methods (about 0.75 page): network, baselines, training, selection on
   validation, threshold on validation. Architecture figure once final.
4. Results (about 1 page): table by distance, by station, learning curve,
   ablations in one compact table, the detection against false-alarm figure.
5. Discussion and limits (about 0.4 page).
6. Ethical risks, 200–400 words (graded, not counted in the 4 pages).
7. Abstract last. Appendix: use of AI tools (mandatory), extra tables.

### Why we could not go further (wording for the discussion)

To be written as a suspicion, not a proven cause. For:
- Learning curve at ACRAS2-8 is flat from 50% to 100% of the training days
  (AP 0.402 to 0.406).
- Pooling two stations changed neither station's score.
- Few distinct helicopters: passes within 2 km in validation come from 4 aircraft
  at 2-8 (13 passes) and 15 at 1-8 (69 passes); the top 3 aircraft make 53–94% of
  the close positives. The fleet is EC45-dominated.
- The two stations see largely the same aircraft: 62 of the 68 helicopters
  seen at 2-8 also appear at 1-8 (positives, whole period); 1-8 adds 26 more.
  Within 2 km: 14 of 19 at 2-8 also at 1-8.
Against, or not separable from it:
- Pooling added those 26 new helicopters (38% more than 2-8 had) and several
  times the passes, and did not raise either station's score. See the next
  subsection.
- At close range the model is already near-perfect (AUC 0.99); the loss is at
  3–5 km, which may simply be a signal-to-noise limit more helicopters would not fix.
- Labels come from ADS-B: helicopters without it are labelled negative.
- Validation AUC moves by 0.09 between two halves of the same validation set.
Wording: "we attribute this, with caution, to the limited diversity of the
helicopters and passes in the data; our experiments cannot separate this from a
signal-to-noise limit at long range."

### What pooling ACRAS1-8 into ACRAS2-8 did (and did not) show

Correction of a claim made on 12 Dec ("pooling gave 0.05 better AUC"): the
numbers do not show a gain.

| VLF spectrogram, validation | Trained alone | Trained pooled |
|---|---|---|
| ACRAS2-8 AUC / AP / best F1 | 0.697 / 0.398 / 0.387 | 0.685 / 0.395 / 0.393 |
| ACRAS1-8 AUC / AP / best F1 | 0.745 / 0.566 / 0.528 | 0.738 / 0.557 / 0.527 |

- The 0.05 is the difference between the *stations* (0.745 against 0.697 trained
  alone), not a gain from pooling. The pooled model's overall AUC (0.724) lies
  between the two because it mixes them.
- Per station, pooling changed nothing (differences of −0.01 are within the
  run-to-run noise we see).
- Learning curve at 2-8 (0.25, 0.5, 1.0 of the training days, three seeds): mean
  AP 0.336, 0.402, 0.406. The model learned what it could from that station's
  data by half of the days.
- Both experiments agree on one thing: **more data of the kind we have does not
  help**: doubling the days at 2-8 did nothing past 50%, and pooling in 1-8, with
  26 helicopters 2-8 never recorded, did nothing for 2-8.
- That weakens the diversity explanation instead of supporting it. The
  remaining readings: the limit is the signal at long range (3–5 km AUC is 0.68
  at both stations, whatever the training set), or the label noise, or the
  helicopters at 1-8 are too like those at 2-8 in the ways the model uses.
  "The model wants more variability" is a hypothesis we did not confirm. A fair
  statement: "more of the same data, and data from a second station, did not
  improve the score; we could not test truly different conditions."

### Figure: AUC by distance (asked for, to show the probable limits)

Show AUC against closest distance of the helicopter, one curve per station
(and the pooled model), with the number of passes and aircraft behind every
point, because the close bands rest on few passes (see the table in section 6,
station ACRAS1-8). Current numbers (val, VLF spectrogram, one seed):

| Distance | 2-8 | 1-8 | Pooled, 1-8 / 2-8 |
|---|---|---|---|
| 0–2 km | 0.910 | 0.992 | 0.991 / 0.940 |
| 2–3 km | 0.675 | 0.761 | 0.757 / 0.663 |
| 3–5 km | 0.697 | 0.685 | 0.682 / 0.685 |

To do: finer bands (0–1, 1–2, 2–3, 3–4, 4–5 km) and an interval by resampling
whole days or passes, not rows. Script: extend `scripts/score_by_station.py`.

### Figure asked for by the supervisor (photo of a hand drawing, 10 Dec)

Detection rate [%] on the y axis (ticks 25, 50, 75, 100), false-alarm rate on a
**logarithmic x axis** (ticks 1, 10, 100, 1000), one red curve that rises steeply
and then flattens, and a cross marking the chosen operating point (about 75%
detection at the first few false alarms). The unit of the x axis is cut off in the
photo: **ask which unit (per hour? per day?)** and whether detection is counted per
second or per pass.

How to make it with our data:
- It is an ROC curve whose x axis is false alarms per unit of time instead of a
  rate, drawn on a log scale.
- Detection: recall on validation positives, per second (what we have). Per pass
  (a pass counts as detected if any second is flagged) needs the passes rebuilt
  from consecutive positive rows.
- False alarms per hour: the `random` and `quiet` negatives are ordinary background
  (the builder keeps a 30 s guard around helicopters), so their share flagged,
  times 3,600 s, is an estimate of false-alarm *seconds* per hour. It overstates
  separate events, because one alarm lasts several seconds; counting events needs
  continuous audio. Say so in the caption.
- One curve per distance band (0–2, 2–3, 3–5 km) would show the limits directly
  and answers both requests with one figure.
- Mark the operating point (threshold chosen on validation) with a cross.

### Ethics section: what lecture 10a (Ethics and Fairness in ML, N. Flammarion,
17 Nov 2026) gives us

Lecture content: the ML loop (world, measurement, data, model, individuals,
feedback); no fairness through unawareness (redundant encodings); discrimination
as unjustified differentiation, specific to a domain and to a group; most ML
applications are about people, and data encode existing disparities; the
Street Bump example of an application that is not about people; measurement is
not neutral and data provenance matters; sample-size disparity (an average
error criterion hides bad performance on a minority group); the criteria
independence, separation (equal error rates) and sufficiency (calibration by
group), which exclude each other except in degenerate cases.

Our project does not classify people, and the section should say so plainly
instead of dismissing the topic. What carries over:
- **Subgroup performance hidden by an average** (sample-size disparity): the
  score differs by station (AUC 0.74 against 0.69), by distance (0.99 against
  0.68), by wind and by period. We report them separately. Check the lecture's
  criteria across stations: error rates at one threshold (separation) and whether
  a score means the same probability at both stations (calibration by group,
  sufficiency). **Can be computed from the saved validation scores.**
- **Measurement and provenance:** labels come from ADS-B, so helicopters without it
  (as far as we can tell, some police, medical and military flights) are always
  labelled absent: the detector is least tested on exactly those operators. To be
  checked with the host lab.
- **Dual use and misuse:** a detector of identified aircraft near homes can serve
  noise enforcement or complaints, or the monitoring of particular operators
  (medical, police). False alarms (65% of alarms at the chosen threshold) mean a
  detection is not evidence; it must not be used alone.
- **Feedback loop** (from the lecture): decisions based on detections change flight
  behaviour, which changes later data.
- **Privacy:** the microphone network records near homes. What we use are 1 Hz
  spectra and arrival directions, from which speech cannot be recovered; the few
  raw clips we kept (to listen) stay out of the repository. To confirm with the
  host lab what the stations store.
- **Data access:** ACRAS data is not public; ask the host lab before sharing it.
- Environmental side: training used cluster GPU hours (number to state).

Write about 300 words; the lecture is a reference to cite (and the Barocas, Hardt
and Narayanan book it is based on).

### Tools to compile (Ubuntu 24.04)

`sudo apt install texlive-latex-recommended texlive-latex-extra texlive-publishers texlive-fonts-recommended latexmk`
(IEEEtran is in `texlive-publishers`). Compile with
`cd docs/report && latexmk -pdf report.tex`. Alternative with nothing to install: Overleaf.

### Why we do not classify the helicopter type

A model that also names the type (EC45, AS50, ...) would not give satisfying
results: there are too few examples of each type. Counts from the pooled dataset
(`detection-pooled-v1`, both stations, positive rows, types as given by the
ADS-B type code; a "pass" is one stretch of consecutive seconds of one aircraft
at one station, split at gaps over 60 s, so approximate):

| Type | Positive rows | Share | Distinct aircraft | Passes |
|---|---|---|---|---|
| EC45 | 136,949 | 49% | 21 | 892 |
| AS50 | 49,642 | 18% | 27 | 315 |
| B429 | 31,994 | 11% | 7 | 197 |
| A109 | 16,150 | 6% | 4 | 86 |
| A139 | 6,729 | 2% | 3 | 56 |
| G2CA | 6,554 | 2% | 1 | 47 |
| B407 | 6,444 | 2% | 4 | 42 |
| AS32 | 6,208 | 2% | 13 | 53 |
| R66, EC35, EC30, B505 | 3,115–5,521 each | 1–2% | 2–5 | 20–37 |
| A119, AS55, H47, GAZL | 57–716 each | under 1% | 1–2 | 1–5 |

16 types and 94 aircraft in all. One type holds half of the positive rows and
three hold 78%. Thirteen types have fewer than 100 passes, and eight have fewer
than 40. G2CA is a single aircraft, so a model could only learn that
aircraft, not the type.

Consequences to state:
- With so few distinct aircraft per type, a type classifier would learn to
  recognise individual aircraft, not types, and could not be told apart from
  that on a split by days.
- Even the detection task is carried mostly by EC45 and AS50.
- The binary detector is trained on all types together, which is the only use
  these counts allow. Not checked here: which types appear in validation and
  test, and how the detector's score differs by type (the second would be an
  analysis worth doing if there is time, with the same small-numbers warning).
- A type model would need many more passes of each type, which the ADS-B-labelled
  traffic around Geneva does not provide.

## Saved-artifact audit corrections — 14 December 2026

Local commit `a5f9879` contains run manifests, checkpoints, splits, validation
scores and existing test metrics, although those directories are absent from
the active `baseline` worktree. Aggregates were recorded in
`analysis/verified_run_summaries.json`.

## Baselines on the network's own split, with intervals — 15 December 2026

`scripts/baseline.py --test` on `detection-acras2-8-v3` and `detection-acras1-8-v1`,
with and without `--no-weather`; `scripts/uncertainty.py` rescored the test days
from `best.pt` (it reproduces the saved test AUC .701 and AP .368 at 2-8) and
resampled whole days 1000 times. Network minus boosting, AP, 95% interval:

| | Val | Test |
|---|---|---|
| 2-8, boosting sound only | +.043 [+.018, +.069] | +.012 [−.020, +.050] |
| 2-8, boosting + weather | +.079 [+.033, +.130] | +.012 [−.024, +.055] |
| 1-8, boosting sound only | +.058 [+.032, +.087] | +.073 [+.034, +.105] |
| 1-8, boosting + weather | +.066 [+.041, +.093] | +.091 [+.053, +.124] |

At 2-8 the test AP gain is not distinguishable from zero; the AUC gain is
(+.039 [+.010, +.071], sound only). Not covered: training-seed variance of the
final VLF model (one seed each; the four-series learning curve gives 0.404-0.408).

- Run 5271228 (ACRAS1-8): saved validation AUC is **0.742371**, not the 0.745
  quoted in the earlier station/pooling summaries; AP 0.566485 and best F1
  0.528390 are confirmed. Use 0.742 for this standalone run. The station-specific
  pooled values still require row indices for independent reconstruction.
- Run 5267939 (ACRAS2-8): both false-positive counts are reproduced on the
  same saved scores. The exact selected threshold −0.1667478084564209 gives
  **19,411** negative seconds, while rounded −0.17 gives **19,594**. These are
  seconds, not separate alarm events. The figure's strict `>` versus the
  best-F1 calculation's `>=` changes one true positive at the exact threshold,
  with no change in false positives.
- The ACRAS1-8 manifest confirms 1,030,646 rows, 168,032 positives, 485 observed
  days and 3,174,876 frames. ACRAS2-8 counts are confirmed against its manifest.
  Its split assigns 311 + 67 + 67 = 445 of 446 observed days, consistent with
  one embargoed training day. Exact assignment of the reported 2,986 omitted
  rows still requires the missing row index.
- Original experiment notes above are retained as a historical record. New
  report and notebook tables use the audited standalone metrics and clearly
  distinguish source-file verification from summary-only evidence.
