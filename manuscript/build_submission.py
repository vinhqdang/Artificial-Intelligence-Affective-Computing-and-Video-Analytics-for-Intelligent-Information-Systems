"""Build the flat submission package in ../submission.

Inlines the section files into one manuscript.tex, renames the main-text figures to Fig2.pdf, Fig3.pdf, ...
in order of appearance (Fig. 1 is TikZ), copies the bibliography, class and style files, compiles the flat
source with pdflatex and bibtex, zips the LaTeX source together with Online Resource 1 (ESM_1.pdf), and writes
manuscript.pdf as the main paper followed by Online Resource 1 (one file, as the journal accepts a single
manuscript file).
"""
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "submission"
KEEP = {"cover_letter.tex", "cover_letter.pdf"}

for f in OUT.iterdir():
    if f.name not in KEEP:
        f.unlink()

src = (HERE / "manuscript.tex").read_text()
src = re.sub(r"\\input\{(sections/[^}]+)\}", lambda m: (HERE / (m.group(1) + ".tex")).read_text().rstrip("\n"), src)
figs = []


def fig(m):
    path = m.group(2)
    if path not in figs:
        figs.append(path)
    return f"{m.group(1)}{{Fig{figs.index(path) + 2}.pdf}}"


src = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?)\{([^}]+)\}", fig, src)
(OUT / "manuscript.tex").write_text(src)
for i, p in enumerate(figs):
    shutil.copy(HERE / p, OUT / f"Fig{i + 2}.pdf")
for f in ("references.bib", "sn-jnl.cls", "sn-apacite.bst"):
    shutil.copy(HERE / f, OUT / f)
run = lambda *c: subprocess.run(c, cwd=OUT, stdout=subprocess.DEVNULL, check=False)
run("pdflatex", "-interaction=nonstopmode", "manuscript")
run("bibtex", "manuscript")
run("pdflatex", "-interaction=nonstopmode", "manuscript")
run("pdflatex", "-interaction=nonstopmode", "manuscript")
(OUT / "manuscript.pdf").rename(OUT / "main.pdf")
shutil.copy(HERE / "ESM_1.pdf", OUT / "ESM_1.pdf")
run("pdfunite", "main.pdf", "ESM_1.pdf", "manuscript.pdf")
(OUT / "main.pdf").unlink()
for f in OUT.iterdir():
    if f.suffix in {".aux", ".log", ".out", ".blg"}:
        f.unlink()
src_files = ["manuscript.tex", "manuscript.bbl", "references.bib", "sn-jnl.cls", "sn-apacite.bst", "ESM_1.pdf"] + \
            [f"Fig{i + 2}.pdf" for i in range(len(figs))]
with zipfile.ZipFile(OUT / "isf_submission_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in src_files:
        z.write(OUT / f, f)
print("figures:", {f"Fig{i + 2}": p for i, p in enumerate(figs)})
