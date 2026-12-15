# Bibliography compilation diagnosis

> Main-branch integration, 15 December 2026: the original main branch's stride-60
> experiment and background measurement have been retained in the appendix.
> The report was recompiled with pdfLaTeX/BibTeX: four main pages, seven total,
> References on page 5, no unresolved citations. Current checksums are in
> citation-audit.json. The source-preservation statement and six-page count
> below describe the earlier bibliography-only repair, before this merge.

The source file was not rewritten. `report.tex` remains byte-for-byte unchanged
(SHA-256 `dd4f2e6cddccefc090dc66b64c3c13652391a7be8f86f5927033209273fdc612`).

## Dependencies and keys

`report.tex:457` selects `IEEEtran`; line 458 loads `literature.bib` through
`\bibliography{literature}`. This file exists alongside `report.tex`. All four
citation commands have valid entries:

| Source line | Key | Verified PDF page | Visible citation |
|---|---|---:|---|
| 56 | chritin2016 | 1 | [1] |
| 81 | vaswani2017 | 1 | [2] |
| 245 | loshchilov2019 | 3 | [3] |
| 390 | chritin2016 | 4 | [1] |

There are four citation occurrences but three publications. The original SPIE
reprint supports both the earlier acoustic-detection work and the cautious
blade-passage-frequency statement. Primary metadata checks are documented in
`../verification.md`; the Transformer and AdamW entries are the original papers.
No new reference, DOI or manually numbered citation was added.

## Reproduced failure mode

A separate, deliberately incomplete build with only one pdfLaTeX pass and no
`report.bbl` reproduces four `[?]` citations. Its log says:

```
LaTeX Warning: Citation `chritin2016' on page 1 undefined on input line 56.
LaTeX Warning: Citation `vaswani2017' on page 1 undefined on input line 81.
LaTeX Warning: Citation `loshchilov2019' on page 3 undefined on input line 245.
LaTeX Warning: Citation `chritin2016' on page 4 undefined on input line 390.
No file report.bbl.
```

This is evidence of the failure caused by omitting bibliography generation and
reruns, not proof of the exact command used to create the external `acras-3.pdf`.
That file exists at `/Users/youssefmasmoudi/Downloads/acras-3.pdf`, but reading
its bytes returns `PermissionError: [Errno 1] Operation not permitted`, even
with an escalated read. Its original build log was not available. The original
PDF was not modified or overwritten.

## Completed fix and actual PDF verification

A temporary TeX Live 2026 installation was placed under `/private/tmp`; no
system TeX installation was changed. The real executable sequence was:

```
pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -no-shell-escape -output-directory=BUILD report.tex
bibtex report
pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -no-shell-escape -output-directory=BUILD report.tex
pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -no-shell-escape -output-directory=BUILD report.tex
```

LaTeX runs from the source directory. BibTeX runs in the output directory with
`BIBINPUTS` explicitly pointing to the source directory. The build uses a new
output directory on every invocation, so old auxiliary files cannot conceal
missing dependencies. Exact commands are in `commands.txt`.

The final `report.log` has zero undefined-citation or undefined-cross-reference
warnings. `report.blg` has no missing-entry or other BibTeX warnings. Remaining
LaTeX warnings concern the inherited class option, disabled shell escape for
unused EPS conversion and automatic float placement; there are no overfull boxes.

The actual output PDF was opened and visually inspected on citation pages
1, 3, 4 and References page 5. Automated checks inspect both PDF text and the
visible text of all four citation-link rectangles: [1], [2], [3], [1]. The
References section contains all three numbered publications; no `[?]` remains.
The PDF has four main pages and six pages overall. See `references-page.png`
for the rendered References page and `citation-audit.json` for the PDF checksum
and individual citation evidence.

`../acras-3-fixed.pdf` is the verified new output; `../report.pdf` is identical.
`../report.bbl` is the actual BibTeX-generated bibliography, retained for transfer.
`../acras-3-fixed-sources.zip` includes the complete dependencies and verified PDF.
Use the full archive when importing into Overleaf, rather than transferring only
`report.tex`. `scripts/build_report.py` reproduces the complete sequence and
refuses to publish local output unless the compiled PDF passes citation checks.
