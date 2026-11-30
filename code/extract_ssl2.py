"""Second self-supervised speech encoder (WavLM Base+) for the robustness check of the A1 stage.

For every clip of RAVDESS, CREMA-D and CMU-MOSEI (same order as each corpus' meta.csv), the audio is
decoded and degraded exactly as in the main extraction (white noise at 10 and 0 dB SNR, seeded by clip id),
and the hidden states of all 13 layers of microsoft/wavlm-base-plus are averaged over time (13 x 768).
Output: wavlm_<cond>.npy in each corpus feature folder, plus wavlm_timing.csv (clean condition).
Resumable per block of 100 clips.

Usage: python3 extract_ssl2.py [--corpus ravdess cremad mosei] [--workers 4]
"""
import argparse
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import extract_features as ef

MODEL = "microsoft/wavlm-base-plus"
CONDS = ["clean", "snr10", "snr0"]
FEAT = {"ravdess": "/home/user/data/features", "cremad": "/home/user/data/features_cremad",
        "mosei": "/home/user/data/features_mosei"}
WORK = "/home/user/data/features_ext_work/wavlm"
BLOCK = 100
_M = {}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def items(corpus):
    meta = pd.read_csv(os.path.join(FEAT[corpus], "meta.csv"))
    out = []
    for r in meta.itertuples():
        cid = r.clip_id
        if corpus == "ravdess":
            path = os.path.join(ef.actor_dir(int(r.actor)), cid + ".mp4")
        elif corpus == "cremad":
            path = os.path.join("/home/user/data/cremad/flv", cid + ".flv")
        else:
            path = os.path.join("/home/user/data/mosei/clips", r.video_id, str(r.clip_num) + ".mp4")
        out.append((cid, path))
    return out


def init():
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel
    torch.set_num_threads(1)
    _M["torch"] = torch
    _M["m"] = WavLMModel.from_pretrained(MODEL).eval()
    _M["fe"] = AutoFeatureExtractor.from_pretrained(MODEL)


def embed(y):
    torch = _M["torch"]
    inp = _M["fe"](y, sampling_rate=ef.SR, return_tensors="pt")
    with torch.inference_mode():
        out = _M["m"](inp["input_values"], output_hidden_states=True)
    hs = torch.stack([h[0].mean(dim=0) for h in out.hidden_states]).numpy()
    assert hs.shape == (13, 768), hs.shape
    return hs.astype(np.float16)


def run_block(job):
    out_path, its = job
    if os.path.isfile(out_path):
        return out_path
    recs = []
    for cid, path in its:
        seed = ef.clip_seed(cid)
        y = ef.decode_audio(path)
        audio = {"clean": y}
        for c in CONDS[1:]:
            # same generator as the main extraction: index of the condition in ef.ACONDS
            audio[c] = ef.add_awgn(y, ef.SNR_DB[c], np.random.default_rng([seed, 1, ef.ACONDS.index(c)]))
        rec = {"clip_id": cid}
        for c in CONDS:
            t = time.perf_counter()
            rec[c] = embed(audio[c])
            if c == "clean":
                rec["t_clean"] = time.perf_counter() - t
        recs.append(rec)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(recs, fh)
    os.replace(tmp, out_path)
    log(f"done {os.path.basename(out_path)} ({len(recs)} clips)")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", nargs="+", default=["ravdess", "cremad", "mosei"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    for corpus in a.corpus:
        its = items(corpus)
        wd = os.path.join(WORK, corpus)
        os.makedirs(wd, exist_ok=True)
        jobs = [(os.path.join(wd, f"block_{b // BLOCK:03d}.pkl"), its[b:b + BLOCK]) for b in range(0, len(its), BLOCK)]
        log(f"{corpus}: {len(its)} clips, {len(jobs)} blocks")
        with Pool(a.workers, initializer=init) as pool:
            for _ in pool.imap_unordered(run_block, jobs):
                pass
        recs = []
        for p, _ in jobs:
            with open(p, "rb") as fh:
                recs += pickle.load(fh)
        assert [r["clip_id"] for r in recs] == [c for c, _ in its]
        for c in CONDS:
            np.save(os.path.join(FEAT[corpus], f"wavlm_{c}.npy"), np.stack([r[c] for r in recs]))
        pd.DataFrame({"clip_id": [r["clip_id"] for r in recs], "wavlm_s": [r["t_clean"] for r in recs]}).to_csv(
            os.path.join(FEAT[corpus], "wavlm_timing.csv"), index=False)
        log(f"{corpus}: merged")
    log("WAVLM_ALL_DONE")


if __name__ == "__main__":
    main()
