#!/usr/bin/env python3
"""Build with pdfLaTeX/BibTeX and check citations in the resulting PDF.

Requires pdflatex, bibtex and PyMuPDF. Never edits report.tex or literature.bib.
Run from any directory: python scripts/build_report.py [--tex-bin PATH].
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex-bin", type=Path, help="Directory containing pdflatex and bibtex")
    args = parser.parse_args()
    import pymupdf

    root = Path(__file__).resolve().parents[1]
    source = root / "docs/report"
    tex = (source / "report.tex").read_text()
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    source_hash = digest(source / "report.tex")
    commands = re.findall(r"\\cite(?:\[[^\]]*\])*\{([^}]+)\}", tex)
    citations = Counter(key.strip() for command in commands for key in command.split(","))
    bib_names = re.findall(r"\\bibliography\{([^}]+)\}", tex)
    bib_files = [source / (name.strip() + ".bib") for names in bib_names for name in names.split(",")]
    entries = []
    for path in bib_files:
        entries += re.findall(r"@\w+\s*\{\s*([^,]+),", path.read_text())
    if len(entries) != len(set(entries)) or set(citations) - set(entries):
        raise RuntimeError("Duplicate or missing bibliography keys: " + str(set(citations) - set(entries)))

    def executable(name):
        path = args.tex_bin.resolve() / name if args.tex_bin else shutil.which(name)
        if not path or not Path(path).is_file():
            raise RuntimeError(f"{name} is not installed; use --tex-bin or add a TeX installation to PATH")
        return str(path)

    latex, bibtex = executable("pdflatex"), executable("bibtex")
    (root / "build").mkdir(exist_ok=True)
    build = Path(tempfile.mkdtemp(prefix="report-bibtex-", dir=root / "build"))
    env = os.environ.copy()
    # BibTeX runs in the output directory; explicitly retain the source search path.
    env["BIBINPUTS"] = str(source) + os.pathsep + env.get("BIBINPUTS", "")
    latex_command = [latex, "-interaction=nonstopmode", "-halt-on-error", "-file-line-error",
                     "-no-shell-escape", f"-output-directory={build}", "report.tex"]
    steps = [(latex_command, source), ([bibtex, "report"], build),
             (latex_command, source), (latex_command, source)]
    for number, (command, cwd) in enumerate(steps, 1):
        result = subprocess.run(command, cwd=cwd, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        transcript = build / f"step-{number}.stdout.txt"
        transcript.write_text(result.stdout)
        if result.returncode:
            raise RuntimeError(f"Step {number} failed ({result.returncode}); {transcript}\n" + result.stdout[-6000:])
        print(f"Step {number}/4: {Path(command[0]).name} passed", flush=True)

    log = (build / "report.log").read_text()
    blg = (build / "report.blg").read_text()
    bad = r"(?:Citation|Reference)[^\n]*undefined|There were undefined|Rerun to get cross-references right"
    if re.search(bad, log, re.I) or re.search(r"Warning--|error message|I didn't find", blg, re.I):
        raise RuntimeError(f"Unresolved bibliography/cross-references; inspect {build}")
    mapping = dict(re.findall(r"\\bibcite\{([^}]+)\}\{([^}]+)\}", (build / "report.aux").read_text()))
    items = set(re.findall(r"\\bibitem\{([^}]+)\}", (build / "report.bbl").read_text()))
    if set(mapping) != set(citations) or items != set(citations):
        raise RuntimeError("Auxiliary mappings or generated bibliography do not match the citations")

    pdf = pymupdf.open(build / "report.pdf")
    texts = [page.get_text() for page in pdf]
    if re.search(r"\[\s*\?[^\]]*\]", "\n".join(texts)):
        raise RuntimeError("The compiled PDF still contains an unresolved reference")
    reference_page = next(i for i, text in enumerate(texts) if re.search(r"^REFERENCES$", text, re.M))
    reference_text = texts[reference_page].split("REFERENCES", 1)[1].split("APPENDIX", 1)[0]
    for key, number in mapping.items():
        if f"[{number}]" not in reference_text:
            raise RuntimeError(f"Reference {key} is not numbered in the actual PDF")
    for author in ("Chritin", "Vaswani", "Loshchilov"):
        if author not in reference_text:
            raise RuntimeError(f"Missing publication in the actual PDF: {author}")

    # Verify each of the four citation annotations AND its visible numeric text.
    observed = Counter()
    occurrences = []
    for page_index, page in enumerate(pdf):
        for link in page.get_links():
            annotation = pdf.xref_object(link["xref"])
            for key, number in mapping.items():
                if f"cite.{key}" in annotation:
                    rect = pymupdf.Rect(link["from"])
                    rect += (-1, -1, 1, 1)
                    visible = page.get_textbox(rect).strip()
                    if not re.search(rf"\[?\s*{re.escape(number)}\s*\]?", visible):
                        raise RuntimeError(f"Citation {key} has no visible number on page {page_index + 1}: {visible!r}")
                    observed[key] += 1
                    occurrences.append({"key": key, "page": page_index + 1, "visible_text": visible})
    if observed != citations:
        raise RuntimeError(f"PDF citation annotations differ from source: {observed} != {citations}")
    main_pages = next(i for i, text in enumerate(texts) if "ETHICAL RISKS" in text)
    if main_pages > 4 or len(pdf) > 10:
        raise RuntimeError(f"Page limit exceeded: {main_pages} main / {len(pdf)} total")
    if digest(source / "report.tex") != source_hash:
        raise RuntimeError("Source changed during compilation")

    evidence = source / "compilation"
    evidence.mkdir(exist_ok=True)
    for filename in ("report.log", "report.blg", "report.aux"):
        shutil.copy2(build / filename, evidence / filename)
    shutil.copy2(build / "report.bbl", source / "report.bbl")
    shutil.copy2(build / "report.pdf", source / "report.pdf")
    shutil.copy2(build / "report.pdf", source / "acras-3-fixed.pdf")
    (evidence / "commands.txt").write_text("\n".join(" ".join(command) for command, _ in steps) + "\n")
    receipt = {"sequence": [Path(command[0]).name for command, _ in steps],
               "pdf_sha256": digest(source / "acras-3-fixed.pdf"), "source_sha256": source_hash,
               "total_pages": len(pdf), "main_pages": main_pages,
               "references_page": reference_page + 1, "references": mapping,
               "citation_occurrences": occurrences, "unresolved_citations": 0,
               "undefined_citation_warnings": 0,
               "source_files": {p.name: digest(p) for p in [source / "report.tex", *bib_files]}}
    (evidence / "citation-audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    pdf[reference_page].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).save(evidence / "references-page.png")
    with zipfile.ZipFile(source / "acras-3-fixed-sources.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        paths = [source / "report.tex", *bib_files, source / "report.bbl", source / "report.pdf",
                 *(source / "figures").glob("*.pdf"), *evidence.iterdir()]
        for path in paths:
            bundle.write(path, path.relative_to(source))
        bundle.writestr("BUILD.txt", """Main document: report.tex
Keep literature.bib, report.bbl and figures/ in this folder.
Do not upload report.tex alone.

Compile from this folder:
  pdflatex -interaction=nonstopmode -halt-on-error report.tex
  bibtex report
  pdflatex -interaction=nonstopmode -halt-on-error report.tex
  pdflatex -interaction=nonstopmode -halt-on-error report.tex

Alternatively: latexmk -pdf -bibtex report.tex
Overleaf: import the complete archive, select report.tex as the main document,
use normal compilation and Recompile from scratch.

report.bbl is generated by BibTeX, not a manually numbered bibliography.
The verified report.pdf and final compilation logs are included.
compilation/one-pass-diagnosis.json describes a deliberately incomplete build;
it is separate from the successful final report.log and citation-audit.json.
""")
    print(json.dumps(receipt, indent=2))
    print(f"Verified PDF: {source / 'acras-3-fixed.pdf'}")


if __name__ == "__main__":
    main()
