# Speaker notes, about 13 minutes (slide numbers = PDF pages)

Build: `cd docs/presentation && latexmk -pdf presentation.tex`

| Slides | Topic | Time |
|---|---|---|
| 1-2 | Title, the task | 1:15 |
| 4-7 | Act 1A: dataset and methodology | 4:00 |
| 9 | Act 1B: architecture (the schema) | 2:00 |
| 11-16 | Act 2: baseline, experiments, findings | 5:00 |
| 17 | Take-aways | 0:45 |

**2. Task.** One question per second: helicopter within 5 km? 190 airliner passes a day against fewer than 2 helicopter passes. No labelled dataset existed, so we built one from ADS-B.

**4. Collection.** Extractors with retries and a manifest; PostgreSQL plus immutable hourly Parquet. Loaders only fetch what the manifest says is missing, so a crash or a rerun costs nothing.

**5. Labelling.** Sound takes up to 15 s to cover 5 km, so a second is positive if a helicopter was inside 5 km at any time in the last 15 s. The model reads the last 60 s. Caveat: tracked helicopters only.

**6. Negatives and split.** About 5 negatives per positive, mixed (near, other aircraft, random, quiet days). Neighbouring rows share 59 of 60 seconds, so we split by whole days, chronologically, and normalise with train statistics only.

**7. Constant memory (key point).** Storing 60 frames per row would take about 120 GB. Frames are stored once in `frames.bin` (6.1 GB) and a row is only an index into it. The builder works on one 4 h block at a time and discards the audio buffers after each block, so RAM does not grow with the dataset.

**9. Architecture.** Walk left to right and top to bottom. One conv trunk per series, shared over the 60 seconds, so each second becomes a 64-d token. One transformer layer lets seconds see each other. Max over the 16 label-window tokens. Weather gates that vector (multiplicative). Final model: VLF spectrogram only, 57k parameters.

**11. Baselines.** Always positive: AP 0.17. Loudness alone: AP 0.20. 42 features plus boosting: AP 0.36. The network: AP 0.40, on the same rows. Honest note: the gain over boosting is clear on ACRAS1-8 test (+0.07) but not on ACRAS2-8 test (+0.01, interval -0.02 to +0.05).

**12. Overfitting.** Train loss 0.78 to 0.09, val loss 2.1 to 11.4, best epoch 1. Smaller model, no weather, fewer negatives did not help. Weight decay 1.0 (100x the default) did.

**13. Same band.** Everything after weight decay lands in 0.37-0.41 AP, which is inside the epoch-to-epoch noise. Differences of 0.01 are not results.

**14. VLF.** 0-40 Hz alone gives AP 0.398 against 0.406 for all four series (3 seeds). LF alone: 0.29 (stopped early). The extra inputs add parameters, not score.

**15. More data.** Three experiments, one conclusion: 2x the days (+0.004 AP past 50%), a second station with 26 new helicopters (0.398 to 0.395 and 0.566 to 0.557), 4% of the rows (0.566 to 0.564).

**16. Noise.** AUC 0.99 within 2 km at ACRAS1-8 (0.91 at ACRAS2-8), about 0.68 beyond 3 km at both stations. At 3-5 km a helicopter is +7 dB over a background with a spread of +/-9 dB. In the quietest fifth AUC is 0.78, in the loudest 0.63.

**Likely questions.** Why not raw audio? (not in the historical store; live replay only.) Per-pass or per-hour numbers? (not measured; needs continuous audio.) Is 0.99 reliable? (13 passes / 4 helicopters at 2-8; 69 / 15 at 1-8.) Helicopter type? (backup slide.) Is the test set clean? (no: inspected after every run; backup slide.)
