"""End-to-end CPU timing of the final design's components in one process (one PyTorch thread).

For 40 clips per corpus (random, seed 2026), every step of the pipeline is executed in sequence and timed:
audio decoding, A0, A1, audio quality descriptors, video decoding, face detection and cropping, video
quality descriptors, V0 and V1. The run is repeated three times on an otherwise idle machine. The script
then composes the mean cost per clip of F-all and of the final design (A1-first cascade with both quality
monitors on every clip) from the measured components and the escalation rates measured in the experiments.
Output: results/rev2_e2e_timing.csv (per clip and repeat) and results/rev2_e2e_cost.csv (composed).
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_features as ef  # noqa: E402
import extract_extension as E  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
N_CLIPS, REPEATS = 40, 3
# escalation rates of the A1-first cascade on clean data (thresholds fixed on training data)
ESC = {"ravdess": None, "cremad": None, "mosei": None}


def clip_paths(corpus):
    if corpus == "ravdess":
        m = pd.read_csv("/home/user/data/features/meta.csv")
        p = [os.path.join(ef.actor_dir(int(a)), c + ".mp4") for c, a in zip(m.clip_id, m.actor)]
    elif corpus == "cremad":
        m = pd.read_csv("/home/user/data/features_cremad/meta.csv")
        p = [os.path.join("/home/user/data/cremad/flv", c + ".flv") for c in m.clip_id]
    else:
        m = pd.read_csv("/home/user/data/features_mosei/meta.csv")
        p = [os.path.join("/home/user/data/mosei/clips", v, str(n) + ".mp4") for v, n in zip(m.video_id, m.clip_num)]
    idx = np.random.default_rng(2026).choice(len(p), N_CLIPS, replace=False)
    return [p[i] for i in idx]


def run_clip(path, corpus):
    t = {}
    s = time.perf_counter(); y = ef.decode_audio(path); t["audio_decode"] = time.perf_counter() - s
    s = time.perf_counter(); ef.embed_prosody(y); t["A0"] = time.perf_counter() - s
    s = time.perf_counter(); ef.embed_w2v(y); t["A1"] = time.perf_counter() - s
    s = time.perf_counter(); E.audio_qd(y); t["QD_audio"] = time.perf_counter() - s
    s = time.perf_counter()
    frames, _, _ = ef.decode_video(path)
    if corpus == "mosei":
        frames = E.fit_frames(E.cap_frames(frames))
    t["video_decode"] = time.perf_counter() - s
    s = time.perf_counter()
    crops, last = [], None
    for f in frames:
        box = ef.face_box(f)
        last = box if box is not None else last
        crops.append(ef.crop_face(f, last))
    crops = np.stack(crops)
    t["face"] = time.perf_counter() - s
    s = time.perf_counter()
    full_q = [E.img_qd(f, rgb=False) for f in frames]
    crop_q = [E.img_qd(c, rgb=True) for c in crops]
    E.video_qd_vector(full_q, crop_q)
    t["QD_video"] = time.perf_counter() - s
    s = time.perf_counter(); ef.embed_mnet(crops); t["V0"] = time.perf_counter() - s
    s = time.perf_counter(); ef.embed_clip(crops); t["V1"] = time.perf_counter() - s
    t["n_frames"] = len(frames)
    return t


def compose(tim):
    esc = pd.read_csv(RES / "ext_x1_cascade.csv")
    esc_m = pd.read_csv(RES / "ext_mosei_x1_cascade.csv")
    rows = []
    for corpus, g in tim.groupby("corpus"):
        m = g.groupby("repeat")[["audio_decode", "A0", "A1", "QD_audio", "video_decode", "face", "QD_video",
                                  "V0", "V1"]].mean()
        if corpus == "mosei":
            e = float(esc_m.loc[esc_m.condition == "clean", "escalation_rate"].iloc[0])
        else:
            sub = esc[(esc.corpus == corpus) & (esc.condition == "clean")]
            e = float(sub["escalation_rate"].iloc[0])
        vid = m.video_decode + m.face
        fall = m.audio_decode + m.A0 + m.A1 + vid + m.V0 + m.V1
        a1 = m.audio_decode + m.A1 + e * (m.A0 + vid + m.V0 + m.V1)
        final = m.audio_decode + m.A1 + m.QD_audio + vid + m.QD_video + e * (m.A0 + m.V0 + m.V1)
        for name, v in (("F-all", fall), ("A1-first cascade, no monitoring", a1),
                        ("Final design: A1-first cascade + QD monitors on every clip", final)):
            rows.append(dict(corpus=corpus, system=name, escalation_rate=e, mean_s=v.mean(), sd_over_repeats=v.std(ddof=1),
                             saving_vs_F_all=1 - v.mean() / fall.mean()))
        for c in m.columns:
            rows.append(dict(corpus=corpus, system=f"component: {c}", mean_s=m[c].mean(), sd_over_repeats=m[c].std(ddof=1)))
    return pd.DataFrame(rows)


def main():
    import cv2
    cv2.setNumThreads(1)
    ef.init_worker(1)
    rows = []
    for corpus in ("ravdess", "cremad", "mosei"):
        paths = clip_paths(corpus)
        run_clip(paths[0], corpus)  # warm-up
        for r in range(REPEATS):
            for p in paths:
                rows.append(dict(corpus=corpus, repeat=r, path=os.path.basename(p), **run_clip(p, corpus)))
            print(corpus, "repeat", r, "done", flush=True)
    tim = pd.DataFrame(rows)
    tim.to_csv(RES / "rev2_e2e_timing.csv", index=False, float_format="%.5f")
    out = compose(tim)
    out.to_csv(RES / "rev2_e2e_cost.csv", index=False, float_format="%.4f")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
