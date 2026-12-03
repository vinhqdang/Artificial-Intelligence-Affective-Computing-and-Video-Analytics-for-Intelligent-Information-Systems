# Submission log

## 2026-12-01 — Initial submission

- Journal: *Information Systems Frontiers* (Springer), special issue "Artificial Intelligence, Affective Computing and Video Analytics for Intelligent Information Systems" (submission deadline 30 December 2026).
- Title: Cost-Aware and Drift-Aware Multimodal Affect Recognition for Streaming Video Information Systems
- Author: Quang-Vinh Dang, British University Vietnam (sole author)
- Files submitted: single manuscript file (`submission/manuscript.pdf`, 67 pages, supplementary figures and tables in Appendix A; later replaced, see below), LaTeX source (`submission/isf_submission_source.zip`), cover letter (`submission/cover_letter.pdf`).
- Submitted version: commit `1b27b42`.
- Abstract: 147 words. Keywords: Affective computing; Video analytics; Multimodal fusion; Distribution shift; Cost-aware inference; Design science.

### Open points to watch in the review

- Frames from RAVDESS (CC BY-NC-SA 4.0) and CREMA-D (Open Database License) appear in Figs. 2–3; check the RAVDESS licence terms if the editor asks about image permissions.
- Known limitations stated in the paper: frozen (not fine-tuned) encoders; injected rather than field-captured degradations; no evaluation with operators or the people whose affect is estimated.

### 2026-12-01 — Revised single file

- The single manuscript file is now the main paper (53 pages) followed by Online Resource 1 (18 pages), concatenated into `submission/manuscript.pdf` (71 pages), instead of an appendix inside the main layout.
- Table S13 (paired gating differences) now breaks across pages with a repeated header.

### 2026-12-03 — Returned by the editorial office (ISFI-D-26-03771)

- Reason: PDF cannot be processed as the manuscript file; all editable source files (and style files for LaTeX) are required.
- New package `submission/isf_submission_source.zip`: one file `manuscript.tex` plus PNG figures (`Fig2.png`–`Fig7.png`, `FigS1.png`–`FigS10.png`). The class file is embedded in the .tex, the bibliography is inlined, and Online Resource 1 follows the references on a new page. Compiles with pdflatex alone; the compiled `manuscript.pdf` has 70 pages.
