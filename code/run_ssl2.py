"""Does the silent failure depend on the encoder or on the linear head?

For each corpus (main task: RAVDESS 8 classes, CREMA-D 6, CMU-MOSEI 4; outer folds as in the paper) and
each speech encoder (wav2vec 2.0 base, WavLM Base+; layer-averaged hidden states), two heads are trained
on clean data:
  linear  logistic regression, C selected by macro-F1 on the inner grouped folds, temperature from the
          inner out-of-fold predictions (the paper's protocol, run_extension_exp.fit_core);
  MLP     one hidden layer of 256 ReLU units with early stopping (scikit-learn), temperature fitted on
          the same inner out-of-fold predictions.
Each head is evaluated on clean, snr10 and snr0 audio: accuracy, mean confidence and ECE.
Output: results/rev2_ssl2.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_extension_exp as X  # noqa: E402
import run_experiments as R  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
CONDS = ["clean", "snr10", "snr0"]


def feats(pk, enc, c):
    name = "w2v" if enc == "wav2vec2" else "wavlm"
    return np.load(pk.feat / f"{name}_{c}.npy").astype(np.float32).mean(axis=1)


def mlp():
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, early_stopping=True,
                                                         max_iter=300, random_state=2026))


def logits_mlp(pipe, Xs):
    return np.log(np.clip(pipe.predict_proba(Xs), 1e-12, 1))


def fit_mlp(Xtr, ytr, gtr, K):
    oof = np.zeros((len(ytr), K))
    for itr, iva in GroupKFold(X.N_INNER).split(Xtr, ytr, gtr):
        p = mlp().fit(Xtr[itr], ytr[itr])
        lo = np.full((len(iva), K), -27.6)
        lo[:, p.classes_] = logits_mlp(p, Xtr[iva])
        oof[iva] = lo
    T = R.fit_temperature(oof, ytr)
    p = mlp().fit(Xtr, ytr)
    return p, T


def main():
    rows = []
    for name in sys.argv[1:] or ["ravdess", "cremad", "mosei"]:
        pk = X.make_pack(name)
        tk = X.make_tasks(pk)
        y, valid, K = tk["y"], tk["valid"], tk["K"]
        for enc in ("wav2vec2", "wavlm"):
            Fs = {c: feats(pk, enc, c) for c in CONDS}
            for head in ("linear", "MLP"):
                P = {c: np.full((pk.n, K), np.nan) for c in CONDS}
                for tr, te in tk["folds"]:
                    tr, te = tr[valid[tr]], te[valid[te]]
                    if head == "linear":
                        o = X.fit_core(Fs["clean"][tr], y[tr], pk.actor[tr], K)
                        for c in CONDS:
                            P[c][te] = R.softmax(o["pipe"].decision_function(Fs[c][te]) / o["T"])
                    else:
                        p, T = fit_mlp(Fs["clean"][tr], y[tr], pk.actor[tr], K)
                        for c in CONDS:
                            lo = np.full((len(te), K), -27.6)
                            lo[:, p.classes_] = logits_mlp(p, Fs[c][te])
                            P[c][te] = R.softmax(lo / T)
                for c in CONDS:
                    pr = P[c][valid]
                    yy = y[valid]
                    conf = pr.max(1)
                    cor = pr.argmax(1) == yy
                    rows.append(dict(corpus=name, encoder=enc, head=head, condition=c, accuracy=cor.mean(),
                                     mean_confidence=conf.mean(), ece=R.ece(conf, cor)))
                print(pd.DataFrame(rows[-3:]).round(3).to_string(header=False), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "rev2_ssl2.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
