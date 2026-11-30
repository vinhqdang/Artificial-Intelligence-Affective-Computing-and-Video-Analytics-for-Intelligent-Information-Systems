"""Additional analyses requested in the pre-submission review (see README).

Parts (``--part``):
  streamci   uncertainty of the stream-level monitor metrics (X3 streams of all three corpora):
             fold-level mean and t-interval, stream-level Clopper-Pearson interval, and for rates of
             0 or 1 a one-sided 95% bound that treats each fold as a single observation.
             -> results/rev2_stream_ci.csv
  gatingci   paired differences between gating variants on the same streams (X4 streams):
             mean difference over folds, t-interval over folds, Holm-adjusted p within each
             corpus x comparison family. -> results/rev2_gating_ci.csv
  health     label-free output health signals on S1 streams (stage 1 = F-cheap(A0,V0), clean
             training): max-probability confidence, normalised entropy and top-2 margin, each with
             ADWIN and a two-sided Page-Hinkley test. -> results/rev2_health_signals.csv
  mechanism  per-clip test of the extrapolation explanation of the silent failure for A0 and A1:
             distance of the standardised input to the training data (Ledoit-Wolf Mahalanobis on
             PCA-50), norm of the logit vector and confidence, clean vs noisy, and their rank
             correlations. -> results/rev2_mechanism.csv
  corpusid   corpus-identification control (can a linear model tell the corpora apart from each
             feature set?) and per-class recall of cross-corpus F-all. -> results/rev2_corpus_id.csv,
             results/rev2_cross_perclass.csv
  demog      CREMA-D group audit: accuracy by sex for each single model and F-all, and by age band
             and race, with cluster-bootstrap CIs over actors. -> results/rev2_cremad_groups.csv
  moseicount share of CMU-MOSEI segments kept by the class rule and class priors.
             -> results/rev2_mosei_counts.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_extension_exp as X  # noqa: E402
import run_experiments as R  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
SEED = 2026
STREAMS = {"ravdess": "ext_x3_streams_ravdess.csv.gz", "cremad": "ext_x3_streams_cremad.csv.gz",
           "mosei": "ext_mosei_x3_streams.csv.gz"}
X4S = {"ravdess": "ext_x4_streams_ravdess.csv.gz", "cremad": "ext_x4_streams_cremad.csv.gz",
       "mosei": "ext_mosei_x4_streams.csv.gz"}


def setup():
    X.CFG.seeds, X.CFG.n_jobs = 20, 2


def t_ci(v):
    v = np.asarray(v, float)
    m = v.mean()
    if len(v) < 2 or np.allclose(v, m):
        return m, m, m
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


def cp(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return lo, hi


# ----------------------------------------------------------------------------
def part_streamci():
    rows = []
    for corpus, f in STREAMS.items():
        d = pd.read_csv(RES / f)
        for (mon, scn), g in d.groupby(["monitor", "scenario"]):
            metrics = []
            if scn in ("S1", "S5"):
                metrics.append(("detection_rate", g["detected"].astype(float)))
            metrics.append(("share_streams_any_false", g["false_any"].astype(float)))
            metrics.append(("false_marks_per_1000", 1000 * g["false_marks"] / g["n_clips"]))
            for name, s in metrics:
                per_fold = s.groupby(g["fold"]).mean()
                m, lo, hi = t_ci(per_fold.values)
                r = dict(corpus=corpus, monitor=mon, scenario=scn, metric=name, n_streams=len(s),
                         n_folds=len(per_fold), mean=m, fold_t_lo=max(lo, 0), fold_t_hi=hi)
                if name != "false_marks_per_1000":
                    k = int(round(s.sum()))
                    r["stream_cp_lo"], r["stream_cp_hi"] = cp(k, len(s))
                    kf = len(per_fold)
                    # one-sided 95% bound treating each fold as one Bernoulli observation
                    if k == 0:
                        r["fold_zero_event_upper"] = 1 - 0.05 ** (1 / kf)
                    if k == len(s):
                        r["fold_all_event_lower"] = 0.05 ** (1 / kf)
                rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "rev2_stream_ci.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string())


# ----------------------------------------------------------------------------
COMPARISONS = [("clean-trained, SLG", "clean-trained, no gate"), ("MCT, envelope SLG", "MCT, no gate"),
               ("MCT, no gate", "clean-trained, no gate")]


def part_gatingci():
    rows = []
    for corpus, f in X4S.items():
        d = pd.read_csv(RES / f)
        d["acc"] = np.where(d.scenario == "S4", d.cor_clean / d.n_clean, d.cor_deg / d.n_deg.replace(0, np.nan))
        for a, b in COMPARISONS:
            fam = []
            for (scn, cond), g in d.groupby(["scenario", "condition"], sort=False):
                if scn == "S5":
                    continue
                pa = g[g.variant == a].set_index(["fold", "seed"]).acc
                pb = g[g.variant == b].set_index(["fold", "seed"]).acc
                diff = (pa - pb).dropna()
                per_fold = diff.groupby(level=0).mean()
                m, lo, hi = t_ci(per_fold.values)
                if len(per_fold) > 1 and per_fold.std(ddof=1) > 0:
                    p = stats.ttest_1samp(per_fold.values, 0).pvalue
                else:
                    p = 0.0 if abs(m) > 0 else 1.0
                fam.append(dict(corpus=corpus, comparison=f"{a} - {b}", scenario=scn, condition=cond,
                                n_folds=len(per_fold), mean_diff_pp=100 * m, ci_lo_pp=100 * lo,
                                ci_hi_pp=100 * hi, p=p))
            if fam:
                ps = np.array([r["p"] for r in fam])
                order = np.argsort(ps)
                adj = np.empty_like(ps)
                run = 0.0
                for rank, i in enumerate(order):
                    run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
                    adj[i] = run
                for r, pa_ in zip(fam, adj):
                    r["p_holm"] = pa_
                rows += fam
    out = pd.DataFrame(rows)
    out.to_csv(RES / "rev2_gating_ci.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string())


# ----------------------------------------------------------------------------
def ph_two_sided(x, delta=R.PH_DELTA, lam=R.PH_LAMBDA):
    """Two-sided Page-Hinkley test (increase or decrease of the mean)."""
    up = R.page_hinkley_alarms(-np.asarray(x), delta=delta, lam=lam)   # original watches for a fall of x
    dn = R.page_hinkley_alarms(np.asarray(x), delta=delta, lam=lam)
    return sorted(set(up) | set(dn))


def signals(P):
    conf = P.max(1)
    ent = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1) / np.log(P.shape[1])
    s = np.sort(P, 1)
    margin = s[:, -1] - s[:, -2]
    return {"confidence": conf, "entropy": ent, "margin": margin}


def build_pk(name):
    pk = X.make_pack(name)
    tk = X.make_tasks(pk)
    res = X.fit_within(tk, modes=("clean",))
    P, _ = X.assemble(pk.reg, res, [te for _, te in tk["folds"]], pk.n, tk["K"], modes=("clean",))
    return pk, tk, P


def part_health():
    rows = []
    for name in ("ravdess", "cremad", "mosei"):
        pk, tk, P = build_pk(name)
        Pc = P["clean"]["F-cheap(A0,V0)"]
        CONDS = list(pk.reg.keys())
        y = tk["y"]
        for k in range(len(pk.folds_full)):
            for st in X.build_streams(pk, k, 20):
                if st["scn"] != "S1":
                    continue
                cond_seq = [CONDS[c] for c in st["conds"]]
                Ps = np.stack([Pc[c][i] for c, i in zip(cond_seq, st["clips"])])
                ok = ~np.isnan(Ps).any(1)
                Ps, clips = Ps[ok], st["clips"][ok]
                onset = int(ok[:st["onset"]].sum())
                acc_pre = float((Ps[:onset].argmax(1) == y[clips[:onset]]).mean())
                acc_post = float((Ps[onset:].argmax(1) == y[clips[onset:]]).mean())
                for sname, sig in signals(Ps).items():
                    for det, fn in (("ADWIN", R.adwin_alarms), ("PH-two-sided", ph_two_sided)):
                        al = np.array(fn(sig), int)
                        post = al[al >= onset]
                        rows.append(dict(corpus=name, condition=st["cond"], fold=k + 1, seed=st["seed"],
                                         signal=sname, detector=det, detected=bool(post.size),
                                         delay=float(post[0] - onset) if post.size else np.nan,
                                         pre_alarms=int((al < onset).sum()), n_pre=onset,
                                         mean_pre=float(sig[:onset].mean()), mean_post=float(sig[onset:].mean()),
                                         acc_pre=acc_pre, acc_post=acc_post))
    d = pd.DataFrame(rows)
    g = d.groupby(["corpus", "condition", "signal", "detector"], sort=False)
    out = g.agg(n_streams=("detected", "size"), detection_rate=("detected", "mean"),
                delay_median=("delay", "median"), pre_alarms=("pre_alarms", "sum"), n_pre=("n_pre", "sum"),
                mean_pre=("mean_pre", "mean"), mean_post=("mean_post", "mean"),
                acc_pre=("acc_pre", "mean"), acc_post=("acc_post", "mean")).reset_index()
    out["false_alarms_per_1000_pre"] = 1000 * out.pre_alarms / out.n_pre
    out.to_csv(RES / "rev2_health_signals.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string())


# ----------------------------------------------------------------------------
def part_mechanism():
    from sklearn.covariance import LedoitWolf
    from sklearn.decomposition import PCA
    rows, corr = [], []
    for name in ("ravdess", "cremad", "mosei"):
        pk = X.make_pack(name)
        tk = X.make_tasks(pk)
        y, valid = tk["y"], tk["valid"]
        for tier in ("A0", "A1"):
            Xc = X.load_mod(pk.feat, tier, "clean")
            conds = ["clean", "snr10", "snr0"]
            Xs = {c: X.load_mod(pk.feat, tier, c) for c in conds}
            per = {c: dict(dist=[], lnorm=[], conf=[], cor=[]) for c in conds}
            for tr, te in tk["folds"]:
                tr, te = tr[valid[tr]], te[valid[te]]
                sc = X.StandardScaler().fit(Xc[tr])
                Ztr = sc.transform(Xc[tr])
                pca = PCA(50, random_state=SEED).fit(Ztr)
                lw = LedoitWolf().fit(pca.transform(Ztr))
                clf = X.LogisticRegression(C=0.01 if tier == "A1" else 0.01, max_iter=2000).fit(Ztr, y[tr])
                for c in conds:
                    Z = sc.transform(Xs[c][te])
                    L = clf.decision_function(Z)
                    Pp = R.softmax(L)
                    per[c]["dist"].append(np.sqrt(lw.mahalanobis(pca.transform(Z))))
                    per[c]["lnorm"].append(np.linalg.norm(L - L.mean(1, keepdims=True), axis=1))
                    per[c]["conf"].append(Pp.max(1))
                    per[c]["cor"].append(Pp.argmax(1) == y[te])
            for c in conds:
                v = {k: np.concatenate(per[c][k]) for k in per[c]}
                rows.append(dict(corpus=name, model=tier, condition=c, median_distance=np.median(v["dist"]),
                                 mean_logit_spread=v["lnorm"].mean(), mean_confidence=v["conf"].mean(),
                                 accuracy=v["cor"].mean()))
            allv = {k: np.concatenate([np.concatenate(per[c][k]) for c in conds]) for k in ("dist", "lnorm", "conf")}
            corr.append(dict(corpus=name, model=tier,
                             rho_distance_logitspread=stats.spearmanr(allv["dist"], allv["lnorm"])[0],
                             rho_logitspread_confidence=stats.spearmanr(allv["lnorm"], allv["conf"])[0],
                             rho_distance_confidence=stats.spearmanr(allv["dist"], allv["conf"])[0]))
    out = pd.DataFrame(rows).merge(pd.DataFrame(corr), on=["corpus", "model"])
    out.to_csv(RES / "rev2_mechanism.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string())


# ----------------------------------------------------------------------------
def part_corpusid():
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    packs = {n: X.make_pack(n) for n in ("ravdess", "cremad", "mosei")}
    rows = []
    for a, b in (("ravdess", "cremad"), ("ravdess", "mosei"), ("cremad", "mosei")):
        for tier in X.MODELS:
            Xa = X.load_mod(packs[a].feat, tier, "clean")
            Xb = X.load_mod(packs[b].feat, tier, "clean")
            Xab = np.vstack([Xa, Xb])
            yab = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
            pipe = make_pipeline(X.StandardScaler(), X.LogisticRegression(C=0.01, max_iter=2000))
            s = cross_val_score(pipe, Xab, yab, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                scoring="balanced_accuracy")
            rows.append(dict(pair=f"{a} vs {b}", model=tier, balanced_accuracy=s.mean(), sd=s.std()))
    pd.DataFrame(rows).to_csv(RES / "rev2_corpus_id.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows).round(3).to_string())
    # per-class recall of cross-corpus F-all (clean training, clean test)
    tasks = {"ravdess": X.shared4_task(packs["ravdess"]), "cremad": X.shared4_task(packs["cremad"]),
             "mosei": X.mosei_task(packs["mosei"])}
    names = ["neutral", "happy", "sad", "angry"]
    prow = []
    for src, tgt in (("ravdess", "mosei"), ("cremad", "mosei"), ("mosei", "ravdess"), ("mosei", "cremad")):
        res = X.fit_cross(tasks[src], tasks[tgt], modes=("clean",), tag="x2m")
        te = np.flatnonzero(tasks[tgt]["valid"])
        L = sum(R.log_probs(R.softmax(res[("clean", t, 0)]["test"]["clean"] / res[("clean", t, 0)]["T"]))
                for t in X.MODELS)
        pred, yt = L.argmax(1), tasks[tgt]["y"][te]
        for k, nm in enumerate(names):
            m = yt == k
            prow.append(dict(direction=f"{src}->{tgt}", true_class=nm, n=int(m.sum()), recall=float((pred[m] == k).mean()),
                             predicted_share=float((pred == k).mean())))
    pd.DataFrame(prow).to_csv(RES / "rev2_cross_perclass.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(prow).round(3).to_string())


# ----------------------------------------------------------------------------
def part_demog():
    pk, tk, P = build_pk("cremad")
    demo = pd.read_csv("/home/user/data/cremad/meta/VideoDemographics.csv")
    demo = demo.set_index("ActorID")
    actor = pk.actor
    y, valid = tk["y"], tk["valid"]
    age = demo.loc[actor, "Age"].values
    groups = {"sex": np.where(pk.male, "male", "female"),
              "age": np.where(age < 30, "<30", np.where(age < 50, "30-49", "50+")),
              "race": demo.loc[actor, "Race"].values}
    rng = np.random.default_rng(SEED)
    actors = np.unique(actor[valid])
    rows = []
    for model in ["A0", "A1", "V0", "V1", "F-all"]:
        cor = (P["clean"][model]["clean"].argmax(1) == y) & valid
        for gname, g in groups.items():
            for lev in np.unique(g):
                m = valid & (g == lev)
                acts = np.unique(actor[m])
                acc = cor[m].mean()
                bs = []
                for _ in range(1000):
                    s = rng.choice(acts, len(acts))
                    idx = np.concatenate([np.flatnonzero(m & (actor == a)) for a in s])
                    bs.append(cor[idx].mean())
                rows.append(dict(model=model, attribute=gname, group=lev, n_actors=len(acts), n_clips=int(m.sum()),
                                 accuracy=acc, ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
    out = pd.DataFrame(rows)
    # female-minus-male gap per model with actor bootstrap
    gaps = []
    for model in ["A0", "A1", "V0", "V1", "F-all"]:
        cor = (P["clean"][model]["clean"].argmax(1) == y) & valid
        f = actors[~pk.male[[np.flatnonzero(actor == a)[0] for a in actors]]]
        mm = actors[pk.male[[np.flatnonzero(actor == a)[0] for a in actors]]]
        acc_a = {a: cor[valid & (actor == a)].mean() for a in actors}
        n_a = {a: (valid & (actor == a)).sum() for a in actors}

        def gap(fs, ms):
            af = sum(acc_a[a] * n_a[a] for a in fs) / sum(n_a[a] for a in fs)
            am = sum(acc_a[a] * n_a[a] for a in ms) / sum(n_a[a] for a in ms)
            return af - am
        bs = [gap(rng.choice(f, len(f)), rng.choice(mm, len(mm))) for _ in range(2000)]
        gaps.append(dict(model=model, attribute="sex gap (female - male)", group="", n_actors=len(actors),
                         n_clips=int(valid.sum()), accuracy=gap(f, mm), ci_lo=np.percentile(bs, 2.5),
                         ci_hi=np.percentile(bs, 97.5)))
    out = pd.concat([out, pd.DataFrame(gaps)], ignore_index=True)
    out.to_csv(RES / "rev2_cremad_groups.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string())


# ----------------------------------------------------------------------------
def part_moseicount():
    import h5py
    D = "/home/user/data/mosei/"
    d = h5py.File(D + "Labels.csd", "r")["All Labels"]["data"]
    rows = []
    for vid in d:
        f = d[vid]["features"][:]
        iv = d[vid]["intervals"][:]
        for lab, (s, e) in zip(f, iv):
            emo = lab[1:7]
            dur = e - s
            o = np.sort(emo)
            if np.all(emo == 0):
                cls = "neutral"
            elif emo.max() >= 1.0 and o[-1] - o[-2] >= 0.5 and np.argmax(emo) in (0, 1, 2):
                cls = ["happy", "sad", "angry"][int(np.argmax(emo))]
            else:
                cls = "other"
            rows.append(dict(cls=cls, in_dur=3 <= dur <= 10))
    df = pd.DataFrame(rows)
    out = df.groupby("cls").agg(n_all=("cls", "size"), n_3_10s=("in_dur", "sum")).reset_index()
    out["share_all"] = out.n_all / out.n_all.sum()
    out["share_3_10s"] = out.n_3_10s / out.n_3_10s.sum()
    out.to_csv(RES / "rev2_mosei_counts.csv", index=False, float_format="%.4f")
    print(out.to_string(), len(df))


PARTS = dict(streamci=part_streamci, gatingci=part_gatingci, health=part_health, mechanism=part_mechanism,
             corpusid=part_corpusid, demog=part_demog, moseicount=part_moseicount)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", nargs="+", choices=list(PARTS), default=list(PARTS))
    a = ap.parse_args()
    setup()
    for p in a.part:
        print(f"== {p}", flush=True)
        PARTS[p]()
