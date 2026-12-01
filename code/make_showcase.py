"""Showcase figures with real video frames.

figures/showcase_pipeline.pdf  One RAVDESS clip from a held-out actor of fold 1: sampled frames with the
                               detected face box, face crops, log-mel spectrograms of the clean and the 0 dB
                               audio, and the calibrated posteriors of the four models and F-all (models fitted
                               on clean training actors of that fold), clean and with 0 dB audio noise.
figures/showcase_degradations.pdf  The same RAVDESS frame and a CREMA-D frame under every visual condition,
                               with two of the frame-quality descriptors used by the QD monitor, and the
                               spectrogram of one utterance under every audio condition.
The clip is chosen by a fixed rule, not by eye: among test clips of fold 1 with strong intensity that F-all
classifies correctly on clean data, the one on which the audio model A1 is most confidently wrong at 0 dB.
Output also: results/showcase_clip.csv (posteriors of the chosen clip).
"""
import os
import sys
from pathlib import Path

import cv2
import librosa
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_features as ef  # noqa: E402
import extract_extension as E  # noqa: E402
import run_experiments as R  # noqa: E402
import run_extension_exp as X  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "manuscript" / "figures"
RES = ROOT / "results"
EMO8 = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
TIERS = ["A0", "A1", "V0", "V1"]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "pdf.fonttype": 42})


def init_cv():
    cv2.setNumThreads(1)
    det = cv2.FaceDetectorYN.create(ef.YUNET_PATH, "", ef.FACE_IN, ef.FACE_SCORE, ef.FACE_NMS, ef.FACE_TOPK)
    det.setInputSize(ef.FACE_IN)
    ef._S.update(cv2=cv2, yunet=det)


def fold_models(pk, k, K, y):
    """Clean-trained tiers and F-all for outer fold k (as in run_extension_exp.assemble)."""
    tr, te = pk.folds_full[k]
    outs = {}
    for t in TIERS:
        Xc = X.load_mod(pk.feat, t, "clean")
        outs[t] = X.fit_core(Xc[tr], y[tr], pk.actor[tr], K)
    Lo = sum(R.log_probs(R.softmax(outs[t]["oof"] / outs[t]["T"])) for t in TIERS)
    Tf = R.fit_temperature(Lo, outs["A0"]["ys"])
    return outs, Tf, te


def posteriors(pk, outs, Tf, idx, acond):
    P = {}
    for t in TIERS:
        Xm = X.load_mod(pk.feat, t, acond if t in ("A0", "A1") else "clean")[idx]
        P[t] = R.softmax(outs[t]["pipe"].decision_function(Xm) / outs[t]["T"])
    P["F-all"] = R.softmax(sum(R.log_probs(P[t]) for t in TIERS) / Tf)
    return P


def logmel(y):
    S = librosa.feature.melspectrogram(y=y, sr=ef.SR, n_fft=512, hop_length=160, n_mels=64)
    return librosa.power_to_db(S, ref=np.max, top_db=80)


def frames_of(path):
    frames, n, _ = ef.decode_video(path)
    return frames, n


def boxes(frames):
    out, last = [], None
    for f in frames:
        b = ef.face_box(f)
        last = b if b is not None else last
        out.append(last)
    return out


def rgb(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2RGB)


def choose_clip(pk, y, P0, P1, te, meta):
    ok = (P0["F-all"].argmax(1) == y[te]) & (meta["intensity"].values[te] == 2)
    wrong = P1["A1"].argmax(1) != y[te]
    score = np.where(ok & wrong & (P1["V1"].argmax(1) == y[te]), P1["A1"].max(1), -1)
    return int(np.argmax(score))


def fig_pipeline(pk, meta, y, P0, P1, j, i):
    clip = meta.clip_id[i]
    path = os.path.join(ef.actor_dir(int(meta.actor[i])), clip + ".mp4")
    frames, _ = frames_of(path)
    bx = boxes(frames)
    sel = np.linspace(0, len(frames) - 1, 5).round().astype(int)
    yc = ef.decode_audio(path)
    y0 = ef.add_awgn(yc, 0.0, np.random.default_rng([ef.clip_seed(clip), 1, ef.ACONDS.index("snr0")]))
    fig = plt.figure(figsize=(7.0, 6.4))
    gs = fig.add_gridspec(4, 5, height_ratios=[0.6, 1.0, 0.75, 1.2], hspace=0.75, wspace=0.08)
    for c, s in enumerate(sel):
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(rgb(frames[s]))
        if bx[s] is not None:
            x0, y0b, x1, y1 = bx[s]
            ax.add_patch(Rectangle((x0, y0b), x1 - x0, y1 - y0b, fill=False, lw=1.0, ec="#1b9e77"))
        ax.set_title(f"t = {s * ef.FRAME_STEP / 29.97:.1f} s")
        ax.axis("off")
        ax = fig.add_subplot(gs[1, c])
        ax.imshow(ef.crop_face(frames[s], bx[s]))
        ax.axis("off")
    for c, (yy, name) in enumerate([(yc, "clean"), (y0, "0 dB white noise")]):
        ax = fig.add_subplot(gs[2, 0:2] if c == 0 else gs[2, 2:4])
        ax.imshow(logmel(yy), origin="lower", aspect="auto", cmap="magma",
                  extent=[0, len(yy) / ef.SR, 0, 64])
        ax.set_title(f"Audio, {name}")
        ax.set_xlabel("time (s)")
        ax.set_yticks([])
    ax = fig.add_subplot(gs[2, 4])
    ax.axis("off")
    ax.text(0, 0.5, f"RAVDESS actor {int(meta.actor[i])}\ntrue emotion: {EMO8[y[i]]}\n(strong intensity)",
            va="center", fontsize=8)
    names = TIERS + ["F-all"]
    sub = gs[3, :].subgridspec(1, 2, wspace=0.12)
    for c, (P, ttl) in enumerate([(P0, "Posteriors: clean audio, clean video"), (P1, "Posteriors: 0 dB audio noise, clean video")]):
        ax = fig.add_subplot(sub[0, c])
        w = 0.15
        xs = np.arange(len(EMO8))
        for m, n in enumerate(names):
            p = P[n][j]
            ax.bar(xs + (m - 2) * w, p, w, label=n, color=["#a6cee3", "#1f78b4", "#b2df8a", "#33a02c", "#444444"][m])
        ax.set_xticks(xs)
        ax.set_xticklabels(EMO8, rotation=45, ha="right", fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_title(ttl)
        if c == 1:
            ax.set_yticklabels([])
        if c == 0:
            ax.set_ylabel("probability")
            ax.legend(ncol=1, fontsize=6, frameon=False, loc="upper left")
        ax.axvspan(y[i] - 0.45, y[i] + 0.45, color="#ffe08a", alpha=0.4, lw=0)
    fig.savefig(FIG / "showcase_pipeline.pdf", bbox_inches="tight")
    plt.close(fig)
    rows = []
    for cond, P in (("clean", P0), ("snr0", P1)):
        for n in names:
            rows.append(dict(clip_id=clip, condition=cond, model=n, true=EMO8[y[i]], predicted=EMO8[int(P[n][j].argmax())],
                             confidence=float(P[n][j].max()), **{e: float(P[n][j][q]) for q, e in enumerate(EMO8)}))
    pd.DataFrame(rows).to_csv(RES / "showcase_clip.csv", index=False, float_format="%.4f")
    return frames, bx, sel, yc, clip


def qd_text(img_bgr):
    q = E.img_qd(img_bgr, rgb=False)
    return f"sharp. {q[4]:.1f}\nblock. {q[6]:.2f}\nluma {q[0]:.0f}"


def fig_degradations(frames, bx, sel, yc, clip):
    f = frames[sel[2]]
    rng = lambda c: np.random.default_rng([ef.clip_seed(clip), 2, ef.VCONDS.index(c)])
    rav = [(c, ef.degrade(f, c, rng(c))) for c in ["clean", "compress", "lowlight", "blur"]]
    cm = pd.read_csv("/home/user/data/features_cremad/meta.csv")
    cid = cm.clip_id[(cm.emotion == 3)].iloc[0] if "emotion" in cm else cm.clip_id.iloc[0]
    cpath = os.path.join("/home/user/data/cremad/flv", cid + ".flv")
    cf, n = frames_of(cpath)
    H, W = cf[0].shape[:2]
    ch = E.h264_frames(cpath, W, H, n, cid)
    k = len(cf) // 2
    cre = [("clean", cf[k]), ("H.264, 100 kbit/s", ch[k])]
    fig = plt.figure(figsize=(7.0, 4.4))
    gs = fig.add_gridspec(3, 6, height_ratios=[0.6, 1.0, 0.8], hspace=0.75, wspace=0.08)
    lab = {"clean": "clean", "compress": "compression", "lowlight": "low light", "blur": "blur"}
    for c, (name, img) in enumerate(rav + cre):
        b = ef.face_box(img)
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(rgb(img))
        ax.set_title(("RAVDESS\n" if c < 4 else "CREMA-D\n") + lab.get(name, name), fontsize=6.5)
        ax.axis("off")
        ax = fig.add_subplot(gs[1, c])
        ax.imshow(ef.crop_face(img, b))
        ax.set_title(qd_text(img), fontsize=6, linespacing=1.1)
        ax.axis("off")
    noise = E.load_noise()
    seed = ef.clip_seed(clip)
    auds = [("clean", yc), ("20 dB white", ef.add_awgn(yc, 20.0, np.random.default_rng([seed, 1, 1]))),
            ("10 dB white", ef.add_awgn(yc, 10.0, np.random.default_rng([seed, 1, 2]))),
            ("0 dB white", ef.add_awgn(yc, 0.0, np.random.default_rng([seed, 1, 3]))),
            ("5 dB cafeteria", E.add_demand_noise(yc, noise["cafe5"], 5.0, np.random.default_rng([seed, 3, 0]))),
            ("5 dB street", E.add_demand_noise(yc, noise["street5"], 5.0, np.random.default_rng([seed, 3, 1])))]
    for c, (name, yy) in enumerate(auds):
        ax = fig.add_subplot(gs[2, c])
        ax.imshow(logmel(yy), origin="lower", aspect="auto", cmap="magma")
        ax.set_title("audio\n" + name, fontsize=6.5)
        ax.axis("off")
    fig.savefig(FIG / "showcase_degradations.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    init_cv()
    X.CFG.n_jobs = 1
    pk = X.make_pack("ravdess")
    meta = pd.read_csv(pk.feat / "meta.csv")
    y, K = pk.y8, 8
    outs, Tf, te = fold_models(pk, 0, K, y)
    P0 = posteriors(pk, outs, Tf, te, "clean")
    P1 = posteriors(pk, outs, Tf, te, "snr0")
    j = choose_clip(pk, y, P0, P1, te, meta)
    i = int(te[j])
    print("clip", meta.clip_id[i], {n: (EMO8[int(P1[n][j].argmax())], round(float(P1[n][j].max()), 3)) for n in P1})
    frames, bx, sel, yc, clip = fig_pipeline(pk, meta, y, P0, P1, j, i)
    fig_degradations(frames, bx, sel, yc, clip)


if __name__ == "__main__":
    main()
