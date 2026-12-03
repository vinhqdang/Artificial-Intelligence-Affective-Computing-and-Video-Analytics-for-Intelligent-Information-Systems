"""Build the flat submission package in ../submission.

The editorial office needs editable source, and the package is one LaTeX file plus PNG figures:
  manuscript.tex  main text with the sections inlined, the bibliography inlined (from the BibTeX run on
                  references.bib), the class file sn-jnl.cls embedded with filecontents (written on the first
                  pdflatex run), and Online Resource 1 appended after the references on a new page, with its
                  own heading and figures and tables numbered S1, S2, ...
  Fig2.png ...    main-text figures in order of appearance (Fig. 1 is TikZ inside the .tex)
  FigS1.png ...   Online Resource 1 figures
All PDF figures are rasterised at 300 dpi. The package compiles with three pdflatex runs and no bibtex.
Writes submission/isf_submission_source.zip and submission/manuscript.pdf compiled from exactly that source.
"""
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "submission"
KEEP = {"cover_letter.tex", "cover_letter.pdf"}
DPI = "300"


def run(cwd, *c):
    return subprocess.run(c, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def png(src_pdf, dst_png):
    run(OUT, "pdftoppm", "-r", DPI, "-png", "-singlefile", str(src_pdf), str(dst_png.with_suffix("")))
    assert dst_png.exists(), dst_png


for f in OUT.iterdir():
    if f.name not in KEEP:
        f.unlink()

# 1. Bibliography: run BibTeX on the modular source to get the .bbl
for c in (("pdflatex", "-interaction=nonstopmode", "manuscript"), ("bibtex", "manuscript")):
    run(HERE, *c)
bbl = (HERE / "manuscript.bbl").read_text().strip()

# 2. Main text, sections inlined, bibliography inlined
src = (HERE / "manuscript.tex").read_text()
src = re.sub(r"\\input\{(sections/[^}]+)\}", lambda m: (HERE / (m.group(1) + ".tex")).read_text().rstrip("\n"), src)
src = src.replace("\\bibliography{references}", bbl)

# 3. Online Resource 1 body, appended after the references
esm = (HERE / "ESM_1.tex").read_text()
body = esm.split("\\begin{document}", 1)[1].rsplit("\\end{document}", 1)[0]
body = re.sub(r"\\begin\{center\}.*?\\end\{center\}\s*", "", body, count=1, flags=re.S)
body = body.replace("\\clearpage", "", 1)  # figures follow the heading on the same page
head = ("\n\\clearpage\n\\setcounter{figure}{0}\\setcounter{table}{0}\n"
        "\\renewcommand{\\thefigure}{S\\arabic{figure}}\\renewcommand{\\thetable}{S\\arabic{table}}\n"
        "\\section*{Online Resource 1}\n")
src = src.replace("\\end{document}", head + body.strip() + "\n\n\\end{document}")

# 4. Figures to PNG
counter = {"main": [], "esm": []}


def fig(m):
    path = m.group(2)
    if path.startswith("Fig"):
        return m.group(0)
    kind = "esm" if Path(path).stem in esm_stems else "main"
    lst = counter[kind]
    if path not in lst:
        lst.append(path)
    name = f"Fig{lst.index(path) + 2}.png" if kind == "main" else f"FigS{lst.index(path) + 1}.png"
    return f"{m.group(1)}{{{name}}}"


esm_stems = {Path(p).stem for p in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)}
src = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?)\{([^}]+)\}", fig, src)
for i, p in enumerate(counter["main"]):
    png(HERE / p, OUT / f"Fig{i + 2}.png")
for i, p in enumerate(counter["esm"]):
    png(HERE / p, OUT / f"FigS{i + 1}.png")

# 5. Packages needed by Online Resource 1; class file embedded
src = src.replace("\\usepackage{booktabs}", "\\usepackage{booktabs}\n\\usepackage{longtable}", 1)
cls = (HERE / "sn-jnl.cls").read_text(errors="replace").replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
src = ("% Single-file source: the Springer Nature class sn-jnl.cls is embedded below and written to disk\n"
       "% on the first pdflatex run. Compile with pdflatex three times; no bibtex run is needed.\n"
       "\\begin{filecontents*}[overwrite]{sn-jnl.cls}\n" + cls + "\n\\end{filecontents*}\n" + src)
(OUT / "manuscript.tex").write_text(src)

# 6. Compile from exactly the zipped files, in a clean directory
files = ["manuscript.tex"] + [f"Fig{i + 2}.png" for i in range(len(counter["main"]))] + \
        [f"FigS{i + 1}.png" for i in range(len(counter["esm"]))]
with zipfile.ZipFile(OUT / "isf_submission_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(OUT / f, f)
with tempfile.TemporaryDirectory() as d:
    with zipfile.ZipFile(OUT / "isf_submission_source.zip") as z:
        z.extractall(d)
    for _ in range(3):
        run(d, "pdflatex", "-interaction=nonstopmode", "manuscript")
    shutil.copy(Path(d) / "manuscript.pdf", OUT / "manuscript.pdf")
    shutil.copy(Path(d) / "manuscript.log", HERE / "build_single.log")
print("main figures:", {f"Fig{i + 2}": p for i, p in enumerate(counter["main"])})
print("ESM figures:", {f"FigS{i + 1}": p for i, p in enumerate(counter["esm"])})
