"""Stream variants requested in the pre-submission review.

S1-disjoint: the clean and the degraded half of a stream use disjoint clips of the test fold (half of the
             fold's clips each, at most 240), so detection cannot rely on seeing the same clips again.
S1-gradual:  240 clean clips, then 240 clips in which each clip is degraded with a probability that rises
             linearly from 1/240 to 1 (gradual, intermittent onset).
Monitors CONTENT and QD with the same stream-level detector and settings as X3 (clean reference), 20 seeds
per fold. Output: results/rev2_stream_variants.csv (aggregated) and the per-stream rows
(results/rev2_stream_variants_streams.csv.gz).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_extension_exp as X  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
SEEDS = 20


def worker(pk, k):
    ctx = X.build_ctx(pk, k, spk=False)
    CONDS = list(pk.reg.keys())
    _, te = pk.folds_full[k]
    rows = []
    for s in range(SEEDS):
        for ci in range(1, len(CONDS)):
            r = np.random.default_rng([X.SEED, 171, k, s, ci])
            p = r.permutation(te)
            h = min(X.HALF, len(te) // 2)
            streams = []
            clips = np.concatenate([p[:h], p[h:2 * h]])
            conds = np.r_[np.zeros(h, int), np.full(h, ci)]
            streams.append(("S1-disjoint", clips, conds, h))
            p1, p2 = r.permutation(te), r.permutation(te)
            g = min(X.HALF, len(te))
            clips = np.concatenate([p1[:g], p2[:g]])
            prob = np.arange(1, g + 1) / g
            conds = np.r_[np.zeros(g, int), np.where(r.random(g) < prob, ci, 0)]
            streams.append(("S1-gradual", clips, conds, g))
            for scn, clips, conds, onset in streams:
                st = X.make_stream(pk, scn, CONDS[ci], k, s, clips, conds, onset, None)
                deg = X.deg_truth(st)
                for mon in ("CONTENT", "QD"):
                    eA, eV = X.traces(ctx, st, mon, "clean")
                    m = X.stream_metrics(eA, eV, deg, onset, st["single"])
                    # false marks before the onset only (after the onset the gradual stream mixes clean clips)
                    pre = sum(int(np.sum(X.rising(e)[X.rising(e) < onset].size)) for e in (eA, eV))
                    rows.append(dict(corpus=pk.name, scenario=scn, monitor=mon, condition=CONDS[ci], fold=k + 1,
                                     seed=s, detected=m["detected"], delay=m["delay"], attrib=m["attrib"],
                                     marks_before_onset=pre, n_pre=onset))
    return rows


def main():
    corpora = sys.argv[1:] or ["ravdess", "cremad", "mosei"]
    out = []
    for name in corpora:
        pk = X.make_pack(name)
        res = Parallel(n_jobs=2)(delayed(worker)(pk, k) for k in range(len(pk.folds_full)))
        out += [r for rows in res for r in rows]
        print(name, "done", flush=True)
    d = pd.DataFrame(out)
    d.to_csv(RES / "rev2_stream_variants_streams.csv.gz", index=False, compression="gzip")
    g = d.groupby(["corpus", "scenario", "monitor", "condition"], sort=False)
    agg = g.agg(n_streams=("detected", "size"), detection_rate=("detected", "mean"),
                delay_median=("delay", "median"), attribution=("attrib", "mean"),
                marks_before_onset=("marks_before_onset", "sum"), n_pre=("n_pre", "sum")).reset_index()
    agg["false_marks_per_1000_pre"] = 1000 * agg.marks_before_onset / agg.n_pre
    agg.to_csv(RES / "rev2_stream_variants.csv", index=False, float_format="%.4f")
    print(agg.round(3).to_string())


if __name__ == "__main__":
    main()
