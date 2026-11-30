"""Move supplementary figures and tables from the manuscript sections into Online Resource 1 (ESM_1.tex).

Run once from the manuscript folder. Figures and tables are numbered S1, S2, ... in the order in which the
main text first cites them, and the main-text references are rewritten accordingly. Tables built from the
review analyses are generated from the CSV files in ../results.
"""
import re
from pathlib import Path

import pandas as pd

SEC = Path("sections")
RES = Path("../results")
ORDER = ["introduction", "background", "approach", "artifact", "evaluation", "results", "discussion",
         "conclusion", "declarations"]
FIGS = ["fig:layers", "fig:confusion", "fig:cascades", "fig:monitors", "fig:slg", "fig:envelope",
        "fig:integrated", "fig:attr", "fig:realistic", "fig:monitors-ext"]
# final table order (first citation); placeholders used in the text before this script ran
TABS = ["tab:streamci", "tab:mechanism", "tab:ssl2", "tab:health", "tab:e2e", "tab:groups", "tab:variants",
        "tab:gatingci", "tab:envelope", "tab:crossclass"]
PLACEHOLDER = {"S3": "tab:mechanism", "S4": "tab:health", "S5": "tab:gatingci", "S6": "tab:groups",
               "S7": "tab:crossclass", "S8": "tab:variants"}

files = {s: (SEC / f"{s}.tex").read_text() for s in ORDER}


def pull(label, kind):
    for s, txt in files.items():
        for m in re.finditer(r"\\begin\{" + kind + r"\}.*?\\end\{" + kind + r"\}\n?", txt, re.S):
            if "\\label{" + label + "}" in m.group(0):
                files[s] = txt[:m.start()] + txt[m.end():]
                return m.group(0)
    raise KeyError(label)


blocks = {lab: pull(lab, "figure") for lab in FIGS}
blocks["tab:envelope"] = pull("tab:envelope", "table")
blocks["tab:streamci"] = pull("tab:streamci", "table")
# drop the now empty appendix
d = files["declarations"]
i, j = d.index("\\begin{appendices}"), d.index("\\end{appendices}") + len("\\end{appendices}")
files["declarations"] = d[:i].rstrip() + "\n" + d[j:].lstrip("\n")


def table(label, caption, header, rows, spec, size="\\footnotesize"):
    return ("\\begin{table}[ht]\n\\caption{" + caption + "}\\label{" + label + "}\n\\centering" + size + "\n"
            "\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n" + header + " \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


CN = {"ravdess": "RAVDESS", "cremad": "CREMA-D", "mosei": "CMU-MOSEI"}
f2 = lambda x: f"{x:.2f}"
f3 = lambda x: f"{x:.3f}"

# mechanism
m = pd.read_csv(RES / "rev2_mechanism.csv")
rows = []
for (c, mod), g in m.groupby(["corpus", "model"], sort=False):
    g = g.set_index("condition")
    rows.append(f"{CN[c]} & {mod} & " + " & ".join(f"{f2(g.loc[k,'median_distance'])} / {f2(g.loc[k,'mean_logit_spread'])} / {f2(g.loc[k,'mean_confidence'])} / {f2(g.loc[k,'accuracy'])}" for k in ["clean", "snr10", "snr0"])
                + f" & {f2(g.rho_distance_logitspread.iloc[0])} / {f2(g.rho_distance_confidence.iloc[0])} \\\\")
blocks["tab:mechanism"] = table("tab:mechanism", "Per-clip diagnostic of the silent failure. Uncalibrated logistic regression ($C=0.01$) fitted per fold on clean training clips. Each cell: median Mahalanobis distance of the standardised input to the training data (Ledoit--Wolf, 50 principal components) / mean spread of the centred logits / mean confidence / accuracy. Last column: Spearman correlation across clips and conditions between distance and logit spread / between distance and confidence",
                                "Corpus & Model & Clean & snr10 & snr0 & $\\rho$", rows, "llp{0.21\\textwidth}p{0.21\\textwidth}p{0.21\\textwidth}l", "\\scriptsize")

# health signals
h = pd.read_csv(RES / "rev2_health_signals.csv")
rows = []
for c in ["ravdess", "cremad", "mosei"]:
    for cond, g in h[h.corpus == c].groupby("condition", sort=False):
        g = g.set_index(["signal", "detector"])
        cells = [f2(g.loc[(s, dname), "detection_rate"]) for s in ["confidence", "entropy", "margin"] for dname in ["ADWIN", "PH-two-sided"]]
        rows.append(f"{CN[c]} & {cond} & " + " & ".join(cells) + " \\\\")
    fa = h[h.corpus == c].groupby(["signal", "detector"]).false_alarms_per_1000_pre.mean()
    rows.append(f"{CN[c]} & false alarms/1000 & " + " & ".join(f2(fa.loc[(s, dname)]) for s in ["confidence", "entropy", "margin"] for dname in ["ADWIN", "PH-two-sided"]) + " \\\\ \\midrule")
rows[-1] = rows[-1].replace(" \\midrule", "")
blocks["tab:health"] = table("tab:health", "Detection rates of output-based health signals of the cheap stage (F-cheap, clean training) on clean-then-degraded streams, with ADWIN and a two-sided Page--Hinkley test (PH). Last row per corpus: false alarms per 1000 clean clips before the change",
                             "Corpus & Condition & \\multicolumn{2}{c}{Confidence} & \\multicolumn{2}{c}{Entropy} & \\multicolumn{2}{c}{Margin} \\\\\n & & ADWIN & PH & ADWIN & PH & ADWIN & PH", rows, "llrrrrrr", "\\scriptsize")

# paired gating differences
gc = pd.read_csv(RES / "rev2_gating_ci.csv")
rows = []
for (c, comp), g in gc.groupby(["corpus", "comparison"], sort=False):
    for r in g.itertuples():
        rows.append(f"{CN[c]} & {comp} & {r.condition} & {r.mean_diff_pp:+.1f} & [{r.ci_lo_pp:.1f}, {r.ci_hi_pp:.1f}] & {r.p_holm:.3f} \\\\")
blocks["tab:gatingci"] = table("tab:gatingci", "Paired differences in accuracy (percentage points) between gating variants on the same streams: degraded segment of S1 streams, or whole S4 clean streams. Mean over folds of the per-stream difference, 95\\% $t$-interval over folds, and Holm-adjusted $p$ (one-sample $t$-test over folds) within each corpus and comparison. Exploratory",
                               "Corpus & Comparison & Condition & Diff. & 95\\% CI & $p_{\\mathrm{Holm}}$", rows, "llp{0.17\\textwidth}rrr", "\\scriptsize")

# groups
gr = pd.read_csv(RES / "rev2_cremad_groups.csv")
rows = []
for r in gr.itertuples():
    grp = "" if pd.isna(r.group) else r.group
    rows.append(f"{r.model} & {r.attribute} & {grp} & {r.n_actors} & {f3(r.accuracy)} & [{f3(r.ci_lo)}, {f3(r.ci_hi)}] \\\\")
blocks["tab:groups"] = table("tab:groups", "CREMA-D group audit on clean data (six classes): accuracy by sex, age band and race for each single model and F-all, and the female-minus-male gap, with 95\\% cluster-bootstrap intervals over actors. Groups with fewer than 10 actors are too small for conclusions",
                             "Model & Attribute & Group & Actors & Acc. & 95\\% CI", rows, "lllrrr", "\\scriptsize")

# stream variants
sv = pd.read_csv(RES / "rev2_stream_variants.csv")
rows = []
for c in ["ravdess", "cremad", "mosei"]:
    for cond, g in sv[sv.corpus == c].groupby("condition", sort=False):
        g = g.set_index(["scenario", "monitor"])
        cells = []
        for scn in ["S1-disjoint", "S1-gradual"]:
            for mon in ["QD", "CONTENT"]:
                r = g.loc[(scn, mon)]
                dl = "--" if pd.isna(r.delay_median) else f"{r.delay_median:.0f}"
                cells.append(f"{f2(r.detection_rate)} ({dl})")
        rows.append(f"{CN[c]} & {cond} & " + " & ".join(cells) + " \\\\")
blocks["tab:variants"] = table("tab:variants", "Stream variants. S1-disjoint: clean and degraded halves use disjoint clips of the test fold. S1-gradual: after 240 clean clips, each clip is degraded with a probability that rises linearly over 240 clips. Detection rate (median delay in clips after the onset). No monitor raised a false mark before the onset",
                               "Corpus & Condition & \\multicolumn{2}{c}{S1-disjoint} & \\multicolumn{2}{c}{S1-gradual} \\\\\n & & QD & Content & QD & Content", rows, "llrrrr", "\\scriptsize")

# cross-corpus per class + corpus id
pc = pd.read_csv(RES / "rev2_cross_perclass.csv")
rows = []
for dirn, g in pc.groupby("direction", sort=False):
    a, b = dirn.split("->")
    rows.append(f"{CN[a]} $\\to$ {CN[b]} & " + " & ".join(f"{f2(r.recall)} / {f2(r.predicted_share)}" for r in g.itertuples()) + " \\\\")
cid = pd.read_csv(RES / "rev2_corpus_id.csv")
rows.append("\\midrule\n\\multicolumn{5}{@{}l}{Corpus identification, balanced accuracy (A0 / A1 / V0 / V1):} \\\\")
for pair, g in cid.groupby("pair", sort=False):
    a, b = pair.split(" vs ")
    rows.append(f"{CN[a]} vs {CN[b]} & \\multicolumn{{4}}{{l}}{{" + " / ".join(f3(x) for x in g.balanced_accuracy) + "} \\\\")
blocks["tab:crossclass"] = table("tab:crossclass", "Cross-corpus F-all on clean data (clean training): recall / share of predictions per true class (neutral, happy, sad, angry). Lower part: balanced accuracy of a logistic regression that tells two corpora apart from clean features (five-fold cross-validation)",
                                 "Direction & Neutral & Happy & Sad & Angry", rows, "lrrrr", "\\scriptsize")

# rewrite references in the main text
fig_n = {lab: i + 1 for i, lab in enumerate(FIGS)}
tab_n = {lab: i + 1 for i, lab in enumerate(TABS)}
for s, txt in files.items():
    for lab, n in fig_n.items():
        txt = re.sub(r"(?:Figure|Fig\.)~\\ref\{" + re.escape(lab) + r"\}", f"Fig.~S{n} in Online Resource~1", txt)
    txt = re.sub(r"Appendix Table~\\ref\{tab:streamci\}", f"Table~S{tab_n['tab:streamci']} in Online Resource~1", txt)
    txt = re.sub(r"\(Table~\\ref\{tab:envelope\} in the appendix\)", f"(Online Resource~1, Table~S{tab_n['tab:envelope']})", txt)
    txt = re.sub(r"Table~\\ref\{tab:envelope\}", f"Table~S{tab_n['tab:envelope']} in Online Resource~1", txt)
    for ph, lab in PLACEHOLDER.items():
        txt = txt.replace(f"Online Resource~1, Table~{ph})", f"Online Resource~1, Table~@@{lab}@@)")
    for lab, n in tab_n.items():
        txt = txt.replace(f"@@{lab}@@", f"S{n}")
    files[s] = txt
for s, txt in files.items():
    (SEC / f"{s}.tex").write_text(txt)
left = [lab for lab in FIGS + ["tab:envelope", "tab:streamci"] if any("\\ref{" + lab + "}" in t for t in files.values())]
print("unresolved refs:", left)

# ESM document
body = []
for lab in FIGS:
    body.append(blocks[lab])
for lab in TABS:
    body.append(blocks.get(lab, f"% {lab} added later\n"))
esm = r"""\documentclass[11pt]{article}
\usepackage[margin=2.2cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{graphicx,booktabs,amsmath,amssymb,xurl}
\usepackage[labelfont=bf,labelsep=space]{caption}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thetable}{S\arabic{table}}
\newcommand{\botrule}{\bottomrule}
\begin{document}
\begin{center}
{\large\bfseries Online Resource 1}\\[4pt]
{\bfseries Cost-Aware and Drift-Aware Multimodal Affect Recognition for Streaming Video Information Systems: A Design Science Study}\\[4pt]
Information Systems Frontiers\\[2pt]
Quang-Vinh Dang, British University Vietnam, Hung Yen, Vietnam; vinh.dq4@buv.edu.vn
\end{center}
Supplementary figures and tables. Figures and tables are numbered in the order in which the main text cites them.
\clearpage
""" + "\n".join(body) + "\n\\end{document}\n"
Path("ESM_1.tex").write_text(esm)
print("ESM written with", len(FIGS), "figures and", sum(lab in blocks for lab in TABS), "tables")
