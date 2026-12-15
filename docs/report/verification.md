# Final report and EDA revision: verification

Checked on 14 December 2026. No training, model inference, ACRAS data collection,
remote Git fetch, commit or push was performed. Core dataset, labelling and
training algorithms are unchanged. Existing local validation predictions were
reduced to aggregate metrics; no raw acoustic samples, aircraft identifiers or
individual prediction rows were added to the deliverables.

## Layout and figure rendering

- **Starting local PDF: 7 pages**, already containing real vector figures and
  resolved citations. The nine-page version described in the review was not
  available; its Overleaf configuration cannot be inspected from this workspace.
- **Final PDF: 6 pages**, with the main report on pages 1–4. Ethics, references
  and Additional Experiments continue on page 5; the remaining appendix and AI
  disclosure finish on page 6. Ethics is 300 words. No almost-empty float pages
  remain. The only explicit page break separates the four-page main report from
  the excluded material.
- A controlled compile of the starting source with `graphicx[draft]` reproduced
  filename rectangles for `detection.pdf`, `distance.pdf` and `learning.pdf`.
  This verifies the failure mode, not the inaccessible Overleaf setting.
- The class and graphics now explicitly use final mode, with `Gin` draft reset
  at document start. A second controlled compile injecting a global graphics
  draft option still produced six pages with real vector figures. The original vector PDFs exist and are readable. The
  complete BibTeX sequence resolves all three citations.
- Detection occupies the top of page 4, with distance and learning below it and
  scientific discussion alongside. All three major figures are in the main
  report and discussed in Results. The cross-station network/reference table is now in Results on page 3;
  detailed ablations and build diagrams retain their labels in the appendix.
- IEEE 10-point body text, standard margins, authors, title, section hierarchy,
  equations and original labels are preserved. No negative spacing or smaller
  body font was introduced. Captions and ablation/parameter labels were shortened.
- The palette uses model blue `#2457A6`, baseline orange `#E58A35`, close/positive
  green `#19866B`, difficult-case red `#C34E55` and neutral gray. Body prose stays
  black. Markers and solid/dashed/dotted lines also identify curves in grayscale.
  Classical table labels remain black with a small orange key; an approximate
  cross-dataset comparison is not highlighted as a controlled best result.

`distance.pdf` and `learning.pdf` were regenerated from unchanged recorded
constants. The support counts are explicitly labelled as **pooled-validation
station stretches**, not individual aircraft passes on each standalone split.
The detection PDF was restyled directly as vector content because dataset row
indices are unavailable. Restyling checks identical text, drawing coordinates,
path types and widths; no curve values were inferred, rasterised or modified.
Its distance-band dash styles and palette are updated, including legend keys.

## Newly located primary evidence

The active `baseline` branch does not contain the saved run directories, but
local commit `a5f9879` does. Earlier notes that all original run artifacts were
unavailable were too broad. The final revision reads these existing Git objects
without checking out another branch or fetching anything.

`python scripts/audit_report_evidence.py --ref a5f9879 --out
analysis/verified_run_summaries.json` reads the selected manifests, splits,
checkpoints, `val_scores.npz` and existing `test_metrics.json`. The JSON output
contains only whitelisted aggregates and provenance. Checkpoints use
`torch.load(..., weights_only=True, map_location='cpu')`. No model is executed.

| Selected run | Validation AUC | Validation AP | Best validation F1 | Existing test AUC / AP |
|---|---:|---:|---:|---:|
| ACRAS2-8, 5267939 | .696574 | .398351 | .386598 | .700542 / .368353 |
| ACRAS1-8, 5271228 | **.742371** | .566485 | .528390 | .761706 / .540359 |
| Pooled, 5273697 | .724500 | .507670 | .470787 | .735080 / .476964 |

Validation AUC/AP and threshold metrics are recomputed from saved logits and
labels and agree with the checkpoint summaries within floating-point precision.
Existing test AUC/AP are **read from JSON, not rescored**. The pooled overall
scores are not compared with one station as evidence of a pooling gain.

### Corrections established by these artifacts

1. **ACRAS1-8 AUC:** .742371, rather than the notes' .745. Report text, original
   reference table, standalone/pooling comparison and notebook summaries now use
   .742 for the selected standalone run. Its AP and F1 are unchanged.
2. **False-positive seconds at ACRAS2-8:** exact saved threshold
   `-0.1667478084564209` gives **19,411**; rounded threshold `-0.17` gives
   **19,594** on the same validation scores. This reproduces both published
   counts and resolves the discrepancy as threshold rounding.
3. The original figure uses `score > threshold`; validation best-F1 calculations
   use `score >= threshold`. At the exact saved threshold, this changes one true
   positive (10,516 versus 10,517), not the 19,411 false positives. The inherited
   plot geometry is retained; this tiny convention difference is documented.
4. **ACRAS1-8 manifest:** 1,030,646 examples, 168,032 positives, 485 observed
   days, 3,174,876 frames and 9,213,490,152 acoustic bytes. ACRAS2-8 confirms
   687,543 examples, 110,499 positives, 446 days, 2,102,161 frames and
   6,100,471,222 bytes. The paper reports decimal GB, not GiB.
5. Both selected checkpoints contain **57,249 parameters**; best epochs are
   8 at ACRAS2-8 and 2 at ACRAS1-8. The current four-series constructor still
   has 101,313 parameters. Checkpoints do not establish all historical optimiser
   or batch/patience overrides.
6. The pooled manifest verifies 278,531 positive rows and 16 type codes, including
   the plotted top-eight type row counts. Distinct-airframe/pass counts still
   come from working notes, because row-level tracking indices are absent.

### Split and passage counts: what can and cannot be established

The ACRAS2-8 manifest records 446 observed days; its saved split lists
311 training, 67 validation and 67 test days, totaling 445. One observed day
is omitted. The boundary ends training on 20 July and begins validation on
22 July 2026, consistent with the one-day training embargo. This is verified
metadata, not a newly chosen split.

The published split row counts sum to 684,557, 2,986 below the full manifest.
Validation size 143,285 is verified from saved labels; test size 93,799 is
verified from JSON pool counts. The training count 447,473 is still from the
notes. Without `rows.parquet`, it is not possible to independently assign all
2,986 rows to a particular date or prove their exact exclusion reason. The
report distinguishes the confirmed day omission from that remaining row audit.
The saved dates and current splitter do not impose a validation–test embargo.

The original figure generator computed support counts from the **pooled**
validation split and merged station-level positive stretches at gaps over
60 seconds. The 13 close passes in the notes are aircraft-specific counts on
standalone validation. Thus definitions and samples are demonstrably different;
11 and 13 must not be described as contradictory counts of identical events.
Without row indices, these passage totals cannot be independently reconstructed.

## Evidence still based on summaries

| Classical method, independent ACRAS2-8 rebuild | AP | AUC |
|---|---:|---:|
| Loudness-only logistic | .206 | .562 |
| Logistic, 42 acoustic features | .309 | .633 |
| Histogram boosting, 42 features | .342 | .645 |
| Histogram boosting + weather | .311 | .628 |

These four results and the rebuild's 692,122 total / 150,597 validation rows
remain teammate-reported. Its original metric files are absent from the active
worktree and searched local Git history. Its test set remains unused. The
nominal `.398351 - .342 ≈ .056` AP margin is approximate: validation samples,
periods and training ring filters differ. The reported 64/68-day overlap is
consistent with the provided rebuild dates and saved original validation dates,
but does not establish identical rows.

The old ten-band logistic baseline at ACRAS2-8 remains note-derived: 16-frame
mean, AP .218, AUC .575 and best F1 .301. ACRAS1-8 historical logistic values
retain their original two-decimal precision. No unsupported extra digits were
added to these historical measurements.

Distance-band AUCs, station-specific pooled scores, condition-stratified AUCs,
smoothing results, traffic and fleet identity/pass statistics still require
row-level metadata or original analysis logs for independent reconstruction.
Their sources are explicitly recorded in `reported_results.json`. Positive row
counts by type and full-build pool totals are verified against run manifests.
Three-seed AP means .336/.402/.406 and F1 means .342/.377/.392 were checked
arithmetically against the nine learning-curve constants; no training was rerun.

## Method and scientific integrity checks

- The inclusive label interval covers 16 sampled instants over 15 elapsed seconds.
  The earlier-history interval has 44 instants by default. Feature construction
  is 21 quantities × current mean/change = 42 acoustic inputs, with 13 optional
  weather variables. Formula bounds match `scripts/baseline.py`.
- BCE uses mean reduction and the post-filter training negative/positive ratio
  as `pos_weight`. The network's VLF-only acoustic configuration still receives
  weather; it is not described as weather-free.
- `slant_range_m` uses supplied altitude directly, without subtracting station
  elevation. The implementation is stated accurately; its vertical reference
  needs partner confirmation. No labels or experiments were retrospectively changed.
- AUC and AP are not detection percentages. Distance AUC and threshold recall
  are distinguished. Best validation F1 is optimistic; repeated development test
  inspection limits claims of an untouched final holdout.
- Distant detection, wind, loudness and data diversity are discussed as observed
  associations or hypotheses, not experimentally isolated causal explanations.
- Bibliography entries were checked against the author-hosted 2016 infrasonic
  reprint, the NeurIPS 2017 Transformer paper and ICLR 2019 AdamW paper. No DOI,
  publication detail, experiment, confidence interval or author role was invented.

## Notebook changes and execution

Both original notebooks retain their source/dataset investigation structure.
They now display **11 aggregate plots** by default:

- Source notebook: recorded annual traffic (passes and distinct aircraft) and
  code-defined frame dimensions, plus channel-availability/cadence tables.
- Dataset notebook: build/class balance, negative sampling pools, type row counts
  versus airframe counts, full-build distance mix, post-hoc condition scores,
  baseline comparisons, actual neural ROC/PR curves from saved local Git scores,
  boosting recall by distance, and a combined neural distance/learning-curve figure.

Every graphic has provenance and an interpretation explaining observation,
implication and limits. Five-minute flight-track passes are not conflated with
60-second labelled-stretch proxies. Full-build distance percentages retain the
notes' rounding (sum 100.1%), not a fabricated exact distribution. Later error
and neural analyses are explicitly labelled post-hoc rather than falsely
presented as having preceded model development.

A presentation bug was fixed in `make_figures.py`: importing it used to force
Matplotlib to the non-interactive Agg backend and silently suppress the later
notebook learning plot. Agg is now selected only for command-line rendering;
notebook imports preserve inline display. No model or data algorithm changed.

Notebook structure was validated with nbformat and code cells parsed with AST.
Default nbclient execution passed: **13 code cells** in the source notebook and
**18 code cells** in the dataset notebook. Live database and real acoustic cells
were skipped because raw indices/waveforms are absent. The source notebook
includes an optional paired positive/background LF/VLF comparison with
level and spectral-prominence traces; neither notebook invents
spectrograms or displays restricted observations when files are missing.

## Remaining confirmations

- Original baseline metric files and precise row/split identities for controlled
  classical–neural comparisons; no new baseline test scoring is authorised here.
- The 2,986 rows' exact assignment and recomputation of per-aircraft support,
  distance/condition groups and subgroup uncertainty from the missing row indices.
- Historical learning-rate, batch size, weight decay and patience overrides not
  recorded in checkpoint metadata; current defaults cannot fill these gaps.
- Station/flight altitude reference, acoustic calibration/units, supervisor name
  and partner-specific retention/sharing requirements.
- Individual design/implementation contributions, full AI-tool usage and actual
  human review. These remain working-note questions; the requested final author-confirmation
  paragraph has been removed from the report.

## Reproduction and final checks

See `README.md` for final-mode local/Overleaf compilation and figure commands,
and `analysis/README.md` for notebook requirements and evidence sources.
`make_figures.py` defaults to summary-based distance/learning plots. Full
regeneration of detection refuses to proceed without its row/score artifacts;
optional vector restyling needs PyMuPDF and verifies unchanged curve geometry.

The checked build uses Tectonic 0.17.0 (XeTeX plus BibTeX), with T1 Times-family
body fonts. All six pages and all figures were visually inspected. The final
build has zero overfull boxes, undefined references/citations, filename
placeholders or unresolved TODO calls. Remaining engine diagnostics are
underfull boxes, initial XeTeX class-loading font fallback messages and the
inherited `compsocconf` option ignored by this IEEEtran release. These are not
missing graphics or unresolved references. No claim of a warning-free build is
made. No commit or push was performed.


## Final targeted revision and bibliography audit

The main cross-station network table (`tab:main`) is in Results, retaining all
six original rows. Introductory repetition was shortened to keep the main text
within four pages. Results emphasise the approximate +.056 AP comparison,
distance dependence beyond 2 km and limited benefit of more similar days.
The Discussion ends with the pipeline, stronger baselines, close/distant contrast
and concrete evaluation needs. Qualifications about differing splits, few passes,
overlap, fleet imbalance, labels, interference, single seeds, threshold selection
and repeated test inspection remain. Sparse `\textbf` highlights the selected
results and concepts. The specifically requested final “Author confirmation
required before submission” paragraph is removed; factual AI-use disclosure stays.

All four `\cite{...}` commands were compared with the existing bibliography:
three unique keys, three matching entries, no missing or mismatched keys. No
replacement or invented publication was needed. The Transformer title is
protected against BibTeX case conversion. Primary-source checks:

| Key / rendered number | Verified source | Relevance |
|---|---|---|
| `chritin2016` / [1] | [Author-hosted SPIE 2016 reprint](https://arfang.com/assets/home/4-Arfang-S2R-CustomApplicationCase_v0_71.pdf), title, four authors, venue and manuscript 9997-3 on the cover/article | Infrasonic helicopter detection amid interference; background motivation, not validation of our detector |
| `vaswani2017` / [2] | [NeurIPS 2017 proceedings](https://proceedings.neurips.cc/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html), eight authors, volume 30 | Attention architecture used for temporal context |
| `loshchilov2019` / [3] | [Author-submitted arXiv record](https://arxiv.org/abs/1711.05101), two authors and explicit ICLR 2019 publication note | AdamW and decoupled weight decay; not proof of our observed gains |

OpenReview required browser verification, so the AdamW metadata were verified
against the authors' arXiv record, which explicitly records ICLR 2019. No
citation remains scientifically unidentifiable. IEEEtran bibliography styling
is unchanged. A clean Tectonic build runs TeX → BibTeX → TeX → TeX to convergence.
The final `.aux` maps all keys to 1, 2, 3; `.bbl` contains all three entries;
`.blg` has no missing-entry warning; the final TeX log has no undefined citations,
undefined cross-references or overfull boxes. PDF text has [1], [2], [3] and no
[?]. References are populated on page 5. Main report ends on page 4 and Ethics
starts on page 5: **4 main pages, 6 total**, below the 10-page overall maximum.
The engine retains benign font-fallback, underfull-box, inherited-option and
`h`-to-`ht` float-placement diagnostics; no layout parameters were reduced.

The source notebook now leads with acoustic detectability and condenses access
instructions. Optional real comparisons select the closest tracked positive and
a seeded random/quiet negative at the same station. LF/VLF use separate shared
within-series colour scales, plus separate time-level, peak-prominence and mean
spectrum panels. Stored-level averages are explicitly not physical acoustic
power or calibrated dB. Without raw files no spectral differences are asserted.

The dataset notebook now separates **Stage A** (initial exploration), **Stage B**
(42-feature construction and classical methods) and **Stage C** (after-training
comparisons, actual ROC/PR, environment, distance and learning). Existing nine
aggregate figures are preserved. Optional examples use separate axes for each
feature and statistic, removing raw mixed-scale feature plots. Default nbclient
execution passes **18 + 13 = 31 code cells**, with **9 + 2 = 11 aggregate plots**;
raw measurement branches explicitly skip because local frame/index files are
absent. The new optional plotting branches are syntax-checked but cannot be
validated against real measurements here. No new experiment, training, remote
collection, commit or push was performed.

## Submission-readiness pass (14 December 2026)

This pass starts from the latest local **six-page** PDF, rather than the older
seven-page or unresolved-citation PDF described in the supplied review. Only
`report.tex`, `report.pdf` and this verification note are changed in this pass.
No notebooks, figure files, data, metrics or training algorithms were modified.

### Typography and clarity

- IEEEtran applies bold weight inside the conference abstract by default.
  An abstract-local `\mdseries` restores normal weight; the “Abstract” heading
  keeps its IEEE style. PDF font inspection finds only 9 bold characters among
  823 abstract-area characters (the heading). Font sizes and margins are unchanged.
- Removed introductory technical-term bolding and extra distance-value bolding.
  The two AP comparison values, the drop beyond 2 km, the plateau with similar
  days and the final distant-detection conclusion retain restrained emphasis.
- `hyperref[hidelinks]` preserves all 23 clickable PDF links with `/Border [0 0 0]`.
  No coloured hyperlink rectangles remain. Tables, equations and body sizes retain
  the existing IEEE layout and palette.
- Results now spell out the approximate AP gap (.398 versus .342, about .056),
  distinguish it from the original .18 comparison, and name the different rows,
  dates and training filters. “Paired” is replaced by evaluation on identical rows.
- The positive-run definition is explained without treating station-level runs as
  independent aircraft passes. High distance-band AUC is explicitly distinguished
  from recall under an operational false-alarm budget. Threshold selection and
  evaluation on the same rows explain optimistic validation F1 directly.
- Bounded memory is explained as limiting RAM through station/block processing.
  Secondary details (label/history margins and 50,000-row flushes) are retained
  in the existing construction appendix. Main-source whitespace-word count falls
  from 2,831 to 2,793; this is a source-length check, not an official word count.

### VLF interpretation and numerical provenance

The three-sentence Discussion explanation distinguishes the 0–40 Hz VLF range
from 40–800 Hz LF. The existing Chritin et al. reprint explicitly discusses
helicopter blade-passage signals of a few Hz (article p. 1, PDF p. 4), supporting
VLF as a plausible representation. It does not establish which cues our model
learned. No rotor-harmonic identification is asserted.

`docs/report_notes.md`, “Input ablations”, records **.406 as the three-seed mean
for four acoustic inputs at 60 s**, while selected run 5267939 gives **.398351**
from saved validation predictions with VLF-spectrum-only acoustic input. Both
include weather. The Discussion labels .406 as note-reported and warns that
settings and stochastic variation limit the comparison. No metric was changed,
no new run was performed and no controlled ablation was invented.

The conclusion connects the collection/dataset pipeline, competitive baselines,
close-range discrimination and distant limitations. It retains the need for
better labels, identical comparison splits, day/pass uncertainty, unseen aircraft
and sites, continuous recordings, per-pass detection and alarm events per hour.
Deployment readiness remains explicitly unestablished.

### Altitude audit: implementation established, datum unresolved

Inspected `src/acras/extractors/flight.py`, reference extractors/loaders,
`sql/001_schema.sql`, `Station.from_registry`, `_track_altitude` and
`slant_range_m` in `src/acras/dataset_preparation/labelling.py`.

- The zone-scoped flight extractor copies API `geoAltitudeM` and `baroAltitudeM`
  into the corresponding `_m` columns without a station-relative conversion.
- Registry ingestion and loaders retain an `altitude` column for stations.
  However, the labelling `Station` contains only name, latitude and longitude;
  `from_registry` discards registry altitude.
- The calculation takes geometric altitude, falls back to barometric altitude,
  interpolates within each aircraft track, and uses that supplied value directly
  as `dz`. There is no station-elevation subtraction or vertical-datum conversion.
- Neither the local schema nor the reader/extractor code documents the flight
  and station vertical datums or confirms a common reference. Synthetic test
  station heights are not evidence of actual station elevations. No raw registry
  payload, authoritative API height-datum contract or original flight data are
  available to resolve that point here. It would be unjustified to claim the
  supplied height is already relative to the station, or silently subtract an
  altitude with an unverified reference.

The paper therefore describes the exact implemented proxy and states that the
registry height is unused. Labels and historical experiments are unchanged.

### Split audit: exact remaining evidence gap

Re-read `manifest.json` and `split.json` for run 5267939 directly from local
commit `a5f9879`. Both record 687,543 rows; the split's `rows` field is a
pre-exclusion dataset total, not the sum of assigned rows. Its parameters are
70% train / 15% validation, no shuffle and one-day training embargo. Saved days
number 311/67/67, with training ending 20 July and validation starting 22 July.
The manifest counts 446 observed days; 445 are assigned. This remains consistent
with one omitted training-boundary day.

The manifest has aggregate counts, not per-day row counts; the split stores day
lists, not row assignments or a per-day exclusion log. The reported split rows
sum to 684,557, leaving 2,986. Without `rows.parquet` or a per-day exclusion log,
these artifacts cannot establish whether all 2,986 belong to 21 July or another
filter. The appendix now states the total, difference and exact missing evidence.
No exclusion cause has been invented and no row count has been changed.

### Bibliography and final build

All four citation commands still use the same three verified keys. The existing
SPIE reprint, original Transformer and original AdamW entries are retained; no
new publication or hardcoded reference number was introduced. Primary-source
links and metadata checks are listed in the preceding bibliography audit. The
SPIE reprint was additionally checked for the low-frequency/blade-passage claim.

Tectonic runs TeX, BibTeX and two further TeX passes. Final `.aux` maps the keys
to [1], [2], [3]; `.bbl` contains all three publications; References occupies
page 5. The final `.log` and `.blg` contain **no undefined citations, undefined
cross-references, missing bibliography entries or overfull boxes**. Remaining
nonblocking diagnostics are underfull boxes, initial TU font fallback messages,
the inherited unused `compsocconf` option and automatic `h`-to-`ht` float placement.

All six compiled pages were visually inspected for typography, tables, equations
and page breaks; no figure-rendering investigation or figure replacement was
performed. Discussion ends on page 4; Ethics starts on page 5. The final PDF is
**4 main pages and 6 pages overall**, below both course limits. Automated checks
confirm unchanged equation environments, every table body, all section/label
ordering, title/authors, Ethics and AI-use disclosure. No commit or push occurred.

## Explicit pdfLaTeX/BibTeX compilation repair

For the repeated unresolved-citation report, the source and bibliography were
left unchanged. The real `pdflatex → bibtex → pdflatex → pdflatex` sequence was
executed using a temporary TeX Live 2026 installation under `/private/tmp`.
The final PDF itself, not just its source, was inspected: all four occurrences
show **[1], [2], [3], [1]**, and page 5 contains the three numbered references.
There are zero `[?]` citations and zero undefined-citation warnings in the final
log. Main and total lengths remain four and six pages.

The distinct delivered artifact is `acras-3-fixed.pdf`; `report.pdf` is identical.
`compilation/citation-audit.json` records its SHA-256 and each visible PDF citation.
`compilation/report.log`, `report.blg`, `report.aux`, `commands.txt` and the rendered
`references-page.png` retain the evidence. `report.bbl` is generated by BibTeX.
The complete `acras-3-fixed-sources.zip` prevents omission of `literature.bib`
when transferring the project. `scripts/build_report.py` builds from any working
directory, sets BibTeX's source search path and checks actual PDF citations before
refreshing the artifacts. No scientific content, figure or equation was changed.

A controlled first-pass-only build reproduces exactly four `[?]` citations and
`No file report.bbl.`; it demonstrates the omitted-BibTeX failure mode. The user's
original Downloads/acras-3.pdf exists, but macOS denied reading its bytes even
with escalation, so its exact compilation history cannot be established here.
The verified replacement and full diagnosis are in `compilation/DIAGNOSIS.md`.
No commit or push was performed.


## Integration into main (15 December 2026)

Merged the final baseline revision with main's existing commits, retaining all
saved run artifacts, the stride-60 experiment (run 5282798), its ninth ablation
row, and the earlier LF-background measurement. The revised report remains the
main version; the older duplicate report sections from the merge conflict were
removed. The retained additions are in the existing Additional Experiments
appendix, with the notes' provenance and single-seed/calibration limitations.
The notes retain main's stride-60 section and updated run-artifact paths.

Rebuilt using pdflatex → bibtex → pdflatex → pdflatex and inspected PDF citation
text: [1], [2], [3], [1], with numbered References on page 5. The final PDF now
has **four main pages and seven total**, including the restored appendix material.
Current PDF/source hashes and exact checks are in compilation/citation-audit.json.
The source archive and checked PDFs have been refreshed from this merged source.
