# Building the report

`report.tex` is the main file. Keep `literature.bib` and `figures/` alongside it.
The checked PDF has four main-report pages and seven pages total. Ethics and
references follow the main report; appendices continue without an extra forced
page break. Body text and margins use the IEEE 10-point defaults.

## Verified bibliography build

Open **`acras-3-fixed.pdf`** for the explicitly checked pdfLaTeX/BibTeX build.
It has four visible citations **[1], [2], [3], [1]** and three numbered references
on page 5. Four citation occurrences refer to three publications.
`compilation/citation-audit.json` records the PDF SHA-256 and each visible citation.
`compilation/report.log` and `report.blg` are the successful final logs.

Import **`acras-3-fixed-sources.zip`** as a complete Overleaf project, select
`report.tex` as the main document, then **Recompile from scratch**. The archive
contains `literature.bib`, the BibTeX-generated `report.bbl`, all figures and
the verified PDF. Uploading only `report.tex` omits its bibliography dependency.
No scientific content or citation commands were changed for this repair.

From a repository checkout, build and inspect the actual PDF automatically:

```bash
python -m pip install pymupdf
python scripts/build_report.py
```

This requires `pdflatex` and `bibtex` on PATH (or pass `--tex-bin /path/to/bin`).
It always uses a fresh output directory and runs **pdflatex → bibtex → pdflatex →
pdflatex**. BibTeX gets an explicit `BIBINPUTS` pointing to the source directory,
so its output-directory working directory cannot hide `literature.bib`.
The script fails if any citation is unresolved in the final logs or actual PDF,
or if numbered References are missing. Only after validation are the final PDF,
logs, generated bibliography and source archive refreshed.

A controlled build stopping after the first pdfLaTeX pass reproduced exactly
four `[?]` citations and `No file report.bbl.`. See
`compilation/one-pass-diagnosis.json`. This establishes a reproducible failure
mode; it does not establish what happened in an inaccessible external PDF.

## Local compilation

With a standard TeX installation:

```bash
cd docs/report
latexmk -pdf -bibtex report.tex
```

Alternatively, from the repository root with Tectonic:

```bash
mkdir -p /tmp/acras-report-build
tectonic --untrusted --keep-logs --keep-intermediates \
  --outdir /tmp/acras-report-build docs/report/report.tex
```

The equivalent manual sequence is `pdflatex report`, `bibtex report`, followed
by two more `pdflatex report` passes inside this directory.

## Overleaf: actual figures and resolved citations

Select `report.tex` as the main document, use **Normal** compilation rather
than Fast/draft, and **Recompile from scratch** after changing the bibliography
or replacing old source files. The source now explicitly sets the class and
graphics to final mode and resets `Gin`'s `draft` option at document start.

The nine-page PDF described in the review was not available locally. The
starting local PDF had seven pages, real vector figures and resolved citations.
A controlled compile with `graphicx[draft]` reproduced filename rectangles
for all three figures; it demonstrates the failure mode but does not establish
which setting was selected in the inaccessible Overleaf project. Missing PDF
files or unreadable graphics were ruled out locally.

## Figure and evidence provenance

```bash
python scripts/make_figures.py --figures distance learning
python scripts/audit_report_evidence.py --ref a5f9879 \
  --out analysis/verified_run_summaries.json
```

Run these commands from the repository root. Distance and learning are drawn
from recorded summaries; the generator does not request data or train models.
The audit reads existing local Git objects from commit `a5f9879`, never fetches
them. No raw acoustic data, aircraft identifiers or individual predictions are
written into the aggregate audit file.

The detection plot's original vector geometry is preserved. Its palette and
band line styles can be updated with the optional PyMuPDF dependency:

```bash
python scripts/make_figures.py --figures --restyle-detection
```

Restyling checks that text and all vector coordinates remain identical. Full
regeneration via `--figures detection` requires the original dataset row indices
and saved predictions and fails explicitly if they are missing; it does not
replace the figure with a placeholder or fabricate a curve.

See `verification.md` for verified metrics, rounding corrections and remaining
author confirmations.

The final bibliography audit found three matching citation keys and no missing
entries. References render as [1]–[3] using `IEEEtran`; see `verification.md`
for primary-source links. A clean TeX/BibTeX build and both notebook executions
passed. The main cross-station network table is in Results, and the requested
final author-confirmation paragraph has been removed.
