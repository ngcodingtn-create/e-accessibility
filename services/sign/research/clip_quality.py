"""Detect and repair skeleton-tracking failures in normalized clips (cvae_lib format: (T,59,3) + mask (T,3)).

A frame's POSE is broken when, relative to the clip's own median:
  * the shoulder width collapses (< 0.6x) or stretches (> 1.6x)   -> body turned away / tracker lost the person
  * an upper arm stretches > 1.6x                                -> elbow/shoulder jumped
  * a pose joint jumps > 0.6 shoulder widths from BOTH neighbours  -> single-frame glitch
(short forearms are NOT a failure: arm pointing at the camera.)
Repair: broken pose frames are re-interpolated from the nearest good frames.
A HAND is dropped in a frame (mask -> False) when its wrist is > 0.8 shoulder widths from the (repaired) arm wrist:
the hand detector attached the hand to the wrong place, or the hand belongs to the other arm.
A clip with > 40% broken pose frames is flagged unusable.

    python clip_quality.py            # writes normalized_v2_clean.npz and prints statistics
Use the cleaned data with:  LST_CLEAN=1 python <script>.py
"""
import numpy as np

import cvae_lib as L

POSE = slice(0, L.N_POSE)


def detect(x, m):
    sw = np.linalg.norm(x[:, 11, :2] - x[:, 12, :2], axis=1)
    med = np.median(sw) if np.median(sw) > 1e-3 else 1.0
    bad = (sw < 0.6 * med) | (sw > 1.6 * med)
    for a, b in ((11, 13), (12, 14)):
        ln = np.linalg.norm(x[:, a, :2] - x[:, b, :2], axis=1)
        bad |= ln > 1.6 * max(np.median(ln), 1e-3)
    p = x[:, [0, 11, 12, 13, 14, 15, 16], :2]
    jump_prev = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=-1).max(1)]
    jump_next = np.r_[np.linalg.norm(np.diff(p, axis=0), axis=-1).max(1), 0]
    bad |= (jump_prev > 0.6) & (jump_next > 0.6)
    return bad


def repair(x, m):
    """-> cleaned x, cleaned m, dict(bad_pose_frac, hands_dropped, usable)."""
    x, m = x.copy(), m.copy()
    bad = detect(x, m)
    good = np.flatnonzero(~bad)
    if 0 < len(good) < len(x):
        t = np.arange(len(x))
        flat = x[:, POSE].reshape(len(x), -1)
        for c in range(flat.shape[1]):
            flat[bad, c] = np.interp(t[bad], good, flat[good, c])
        x[:, POSE] = flat.reshape(len(x), L.N_POSE, 3)
    dropped = 0
    for hand, sl, wrist in ((1, L.L_HAND, 15), (2, L.R_HAND, 16)):
        far = np.linalg.norm(x[:, sl.start, :2] - x[:, wrist, :2], axis=1) > 0.8
        drop = m[:, hand] & far
        dropped += int(drop.sum())
        m[drop, hand] = False
        x[~m[:, hand], sl] = 0.0
    frac = float(bad.mean())
    return x, m, dict(bad_pose_frac=frac, hands_dropped=dropped, usable=frac <= 0.4)


def build_clean(src=L.ROOT / "normalized_v2.npz", out=L.ROOT / "normalized_v2_clean.npz"):
    d = np.load(src)
    X, M = d["X"].copy(), d["M"].copy()
    fr, hd, us = np.zeros(len(X)), np.zeros(len(X)), np.zeros(len(X), bool)
    for i in range(len(X)):
        X[i], M[i], info = repair(X[i], M[i])
        fr[i], hd[i], us[i] = info["bad_pose_frac"], info["hands_dropped"], info["usable"]
    np.savez_compressed(out, X=X, M=M, bad_pose_frac=fr, hands_dropped=hd, usable=us)
    return fr, hd, us, d["M"]


if __name__ == "__main__":
    import pandas as pd
    fr, hd, us, M0 = build_clean()
    meta = pd.read_csv(L.ROOT / "normalized_v2_meta.csv", keep_default_na=False)
    print(f"clips: {len(fr)} | clips with any repaired pose frame: {(fr > 0).mean():.1%} | "
          f"repaired frames overall: {fr.mean():.2%} | unusable (>40% broken): {(~us).sum()}")
    print(f"hand-frames dropped (detached from the arm): {hd.sum():.0f} = {hd.sum() / M0[..., 1:].sum():.2%} of visible")
    for ds in meta.dataset.unique():
        s = (meta.dataset == ds).to_numpy()
        print(f"  {ds:12s} repaired frames {fr[s].mean():.2%} | clips touched {(fr[s] > 0).mean():.1%} | "
              f"unusable {(~us[s]).sum()} | hand-frames dropped {hd[s].sum() / max(M0[s][..., 1:].sum(), 1):.2%}")
