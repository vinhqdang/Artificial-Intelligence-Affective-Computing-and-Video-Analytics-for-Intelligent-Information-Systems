"""End-to-end stream simulation of the complete final design.

Final design: all four models trained with multi-condition training (MCT); A1-first confidence cascade with
the threshold fixed on the clean out-of-fold training predictions of the MCT models (same rule as the
clean-trained cascade); quality-descriptor (QD) monitors on both channels on every clip; stream-level gating
driven by the envelope QD monitors (fitted on the MCT training features); clean-referenced QD monitors for
alerts only. Routing per clip:
  audio and video healthy  -> A1 alone if its confidence >= tau, else fusion of all four models;
  audio gated (video ok)   -> A1 is not computed; V0+V1 on every clip;
  video gated (audio ok)   -> A1 alone if confident, else A0+A1;
  both gated               -> as if both healthy, output marked unreliable.
Compared on the same streams (S1 clean-then-degraded; S4 speaker- or video-blocked clean) with:
F-all clean-trained without monitoring, F-all MCT without monitoring, A1-first MCT cascade without monitoring.
Cost per clip is composed from the single-threaded component timings of time_end_to_end.py (rev2_e2e_timing.csv)
and the components each clip actually runs.
Output: results/rev2_final_design_streams.csv.gz (per stream) and results/rev2_final_design.csv (aggregated,
with mean over folds and 95% t-interval over folds for the difference final design minus F-all MCT).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_extension_exp as X  # noqa: E402
import run_experiments as R  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
SYSTEMS = ["F-all, clean-trained", "F-all, MCT", "A1-first cascade, MCT", "Final design"]


def comp_costs(corpus):
    t = pd.read_csv(RES / "rev2_e2e_timing.csv")
    return t[t.corpus == corpus][["audio_decode", "A0", "A1", "QD_audio", "video_decode", "face", "QD_video",
                                  "V0", "V1"]].mean().to_dict()


def thresholds(task, res):
    """tau per fold from the clean half of the MCT out-of-fold training predictions."""
    y = task["y"]
    taus = []
    for k, (tr, _) in enumerate(task["folds"]):
        n = len(tr)
        o = {t: res[("mct", t, k)] for t in X.MODELS}
        S = R.softmax(o["A1"]["oof"][:n] / o["A1"]["T"])
        Lf = sum(R.log_probs(R.softmax(o[t]["oof"][:n] / o[t]["T"])) for t in X.MODELS)
        _, tau, _, _ = R.operating_point(S.max(1), S.argmax(1), Lf.argmax(1), y[tr])
        taus.append(tau)
    return taus


def worker(pk, k, LPS, tau, cc, scen):
    ctx = X.build_ctx(pk, k, spk=False)
    y = pk.y_main
    vid = cc["video_decode"] + cc["face"]
    always = cc["audio_decode"] + cc["QD_audio"] + vid + cc["QD_video"]
    C_FALL = cc["audio_decode"] + cc["A0"] + cc["A1"] + vid + cc["V0"] + cc["V1"]
    C_CASC_NOMON = cc["audio_decode"] + cc["A1"]
    rows = []
    for st in X.build_streams(pk, k, X.CFG.seeds):
        if st["scn"] not in scen:
            continue
        T = len(st["clips"])
        pos = np.arange(T)
        onset = st["onset"] if st["onset"] is not None else T
        seg = {"clean": pos < onset, "deg": pos >= onset}
        yt = y[st["clips"]]
        L = {m: {t: LPS[m][t][st["conds"], st["clips"]] for t in X.MODELS} for m in X.MODES}
        conf = np.exp(L["mct"]["A1"].max(1))
        p1 = L["mct"]["A1"].argmax(1)
        fall = {m: sum(L[m][t] for t in X.MODELS).argmax(1) for m in X.MODES}
        esc = conf < tau
        # baselines
        preds = {"F-all, clean-trained": fall["clean"], "F-all, MCT": fall["mct"],
                 "A1-first cascade, MCT": np.where(esc, fall["mct"], p1)}
        cost = {"F-all, clean-trained": np.full(T, C_FALL), "F-all, MCT": np.full(T, C_FALL),
                "A1-first cascade, MCT": C_CASC_NOMON + esc * (cc["A0"] + vid + cc["V0"] + cc["V1"])}
        unrel = {s: np.zeros(T, bool) for s in SYSTEMS}
        # final design: envelope QD monitors drive the channel states
        gA, gV = X.traces(ctx, st, "QD", "env")
        both = gA & gV
        aOK = ~gA | both
        vOK = ~gV | both
        La = L["mct"]["A0"] + L["mct"]["A1"]
        Lv = L["mct"]["V0"] + L["mct"]["V1"]
        fused = (aOK[:, None] * La + vOK[:, None] * Lv).argmax(1)
        use_stage1 = aOK & ~esc
        pred_fd = np.where(use_stage1, p1, fused)
        escal = ~use_stage1
        c_fd = (always + aOK * cc["A1"] + escal * (aOK * cc["A0"] + vOK * (cc["V0"] + cc["V1"])))
        preds["Final design"] = pred_fd
        cost["Final design"] = c_fd
        unrel["Final design"] = both
        for s in SYSTEMS:
            cor = preds[s] == yt
            r = dict(corpus=pk.name, scenario=st["scn"], condition=st["cond"], fold=k + 1, seed=st["seed"],
                     system=s)
            for nm, m in seg.items():
                r[f"n_{nm}"] = int(m.sum())
                r[f"cor_{nm}"] = int(cor[m].sum())
                r[f"cost_{nm}"] = float(cost[s][m].sum())
                r[f"unrel_{nm}"] = int(unrel[s][m].sum())
            r["escalated"] = int((esc if s == "A1-first cascade, MCT" else
                                  (escal if s == "Final design" else np.ones(T, bool))).sum())
            rows.append(r)
    return rows


def aggregate(df):
    out = []
    for (c, scn, cond, s), g in df.groupby(["corpus", "scenario", "condition", "system"], sort=False):
        nm = "deg" if scn == "S1" else "clean"
        f = g.groupby("fold").agg(n=(f"n_{nm}", "sum"), cor=(f"cor_{nm}", "sum"), cost=(f"cost_{nm}", "sum"),
                                  un=(f"unrel_{nm}", "sum"))
        tot = g[[f"n_{nm}", f"cor_{nm}", f"cost_{nm}", f"unrel_{nm}"]].sum()
        out.append(dict(corpus=c, scenario=scn, condition=cond, system=s, segment="degraded" if nm == "deg" else "all",
                        n_streams=len(g), accuracy=tot[f"cor_{nm}"] / tot[f"n_{nm}"],
                        cost_s_per_clip=tot[f"cost_{nm}"] / tot[f"n_{nm}"],
                        unreliable_share=tot[f"unrel_{nm}"] / tot[f"n_{nm}"],
                        clean_segment_accuracy=(g.cor_clean.sum() / g.n_clean.sum()) if scn == "S1" else np.nan,
                        fold_acc=list(f.cor / f.n)))
    o = pd.DataFrame(out)
    # paired difference final design minus F-all MCT, over folds
    diffs = []
    for (c, scn, cond), g in o.groupby(["corpus", "scenario", "condition"], sort=False):
        a = np.array(g[g.system == "Final design"].fold_acc.iloc[0])
        b = np.array(g[g.system == "F-all, MCT"].fold_acc.iloc[0])
        d = 100 * (a - b)
        m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
        h = stats.t.ppf(0.975, len(d) - 1) * se
        diffs.append(dict(corpus=c, scenario=scn, condition=cond, diff_final_minus_mct_pp=m,
                          ci_low=m - h, ci_high=m + h))
    o = o.drop(columns="fold_acc").merge(pd.DataFrame(diffs), on=["corpus", "scenario", "condition"])
    return o


def main():
    corpora = sys.argv[1:] or ["ravdess", "cremad", "mosei"]
    rows = []
    for name in corpora:
        pk = X.make_pack(name)
        tk = X.make_tasks(pk)
        res = X.fit_within(tk)
        P, _ = X.assemble(pk.reg, res, [te for _, te in tk["folds"]], pk.n, tk["K"])
        LPS = {m: {t: np.stack([np.log(np.clip(P[m][t][c], 1e-12, 1.0)) for c in pk.reg]) for t in X.MODELS}
               for m in X.MODES}
        pk.y_main = tk["y"]
        taus = thresholds(tk, res)
        cc = comp_costs(name)
        scen = ("S1", "S4")
        out = Parallel(n_jobs=2)(delayed(worker)(pk, k, LPS, taus[k], cc, scen) for k in range(len(pk.folds_full)))
        rows += [r for o in out for r in o]
        print(name, "done; tau per fold", np.round(taus, 3), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "rev2_final_design_streams.csv.gz", index=False, compression="gzip")
    agg = aggregate(df)
    agg.to_csv(RES / "rev2_final_design.csv", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250):
        print(agg.drop(columns=["n_streams"]).round(3).to_string())


if __name__ == "__main__":
    main()
