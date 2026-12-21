"""Bigger TunSL dataset: cVAE "other signer" variants of every SooSL clip, in the classifier's own format.

For each video, the cVAE (trained on ASL Citizen / Slovo / INCLUDE, never on TunSL) samples K displacements
δ on its 64-frame body+hands skeleton. Each δ is mapped back onto the classifier's full-resolution sequence
(same video, matched in seconds) and added to it, so face points, frame rate and missing-hand NaNs are kept.

    python augment_tunsl.py --cvae skeleton_cvae_v2.pt --variants 10
    -> tounes_sign_ai/cache/train_cvae.pkl   (then: cd tounes_sign_ai && python train.py --extra-cache train_cvae)
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import torch

import cvae_lib as L
import skel_convert as SC

CLS_CACHE = L.ROOT / "tounes_sign_ai" / "cache"


def check_alignment(item, kp_c, t0, t1):
    """Correlation between the classifier's wrist track and the cVAE wrist track mapped onto it."""
    seq = item["seq"]
    k = np.arange(len(seq))
    t = (item["trim"][0] + k) / item["fps"]
    u = (t - t0) / max(t1 - t0, 1e-6) * (L.SEQ_LEN - 1)
    inside = (u >= 0) & (u <= L.SEQ_LEN - 1)
    mapped = SC.resample_time(kp_c[:, [15, 16], 1], u)           # wrists, y coordinate
    a, b = seq[inside][:, [5, 6], 1].ravel(), mapped[inside].ravel()
    ok = ~np.isnan(a)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 10 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cvae", default="skeleton_cvae_v2.pt")
    ap.add_argument("--variants", type=int, default=10, help="new variants per SooSL video")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--tags", default="0", help="classifier cache items to start from (0 = original pixels)")
    ap.add_argument("--out", default="train_cvae")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)

    X, M, data = L.load_built()
    tun = data[data.dataset == L.TARGET_DATASET]
    by_vid = {r.video_id: i for i, r in zip(tun.index, tun.itertuples())}
    with open(CLS_CACHE / "train.pkl", "rb") as f:
        items = pickle.load(f)
    tags = {int(t) for t in a.tags.split(",")}
    cvae, _ = L.load_cvae(L.ROOT / a.cvae, dev)

    out, corrs, missing = [], [], 0
    for it in items:
        if it.get("tag", 0) not in tags:
            continue
        vid = next((v for v in by_vid if v in Path(it["path"]).name), None)
        if vid is None:
            missing += 1
            continue
        i = by_vid[vid]
        t0, t1 = float(data.loc[i, "t_start"]), float(data.loc[i, "t_end"])
        corrs.append(check_alignment(it, X[i], t0, t1))
        x = torch.from_numpy(X[i].reshape(L.SEQ_LEN, L.FEAT)).to(dev)
        mx = torch.from_numpy(M[i]).to(dev)
        deltas = cvae.sample_delta(x, mx, n=a.variants, temperature=a.temperature)
        deltas = deltas.cpu().numpy().reshape(a.variants, L.SEQ_LEN, L.N_PTS, 3)
        seq = it["seq"]
        t = (it["trim"][0] + np.arange(len(seq))) / it["fps"]
        u = (t - t0) / max(t1 - t0, 1e-6) * (L.SEQ_LEN - 1)
        for v, d in enumerate(deltas):
            dc = SC.delta_to_classifier(SC.resample_time(d, u))
            new = dict(it, seq=(seq + dc).astype(np.float32), source="cvae", cvae_variant=v)
            out.append(new)

    corrs = np.array(corrs)
    print(f"{len(out)} new sequences from {len(out) // max(a.variants, 1)} clips "
          f"({missing} clips without a cVAE skeleton) | {len({o['label'] for o in out})} classes")
    print(f"time alignment check (wrist height correlation, classifier vs cVAE skeleton): "
          f"median {np.nanmedian(corrs):.2f}, <0.5 for {(corrs < 0.5).sum()} clips")
    with open(CLS_CACHE / f"{a.out}.pkl", "wb") as f:
        pickle.dump(out, f)
    print("saved", CLS_CACHE / f"{a.out}.pkl")


if __name__ == "__main__":
    main()
