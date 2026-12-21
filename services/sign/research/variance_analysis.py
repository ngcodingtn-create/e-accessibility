"""Is the variance between VAE variants real? Compare, per Slovo sign:
    A          : the source clip (signer A)
    real  x4   : 4 OTHER real signers doing the same sign
    vae   x4   : 4 variants of A from the old cVAE (cvae_noslovo.pt)
    rhythm x4  : 4 variants of A from the rhythm-aware cVAE (cvae_rhythm_noslovo.pt)
Every pair is DTW-aligned first, so "spatial" and "timing" differences are measured separately.
Sequential, one small GPU job, no worker processes.

    python variance_analysis.py --signs 150 --seed 0
"""
import argparse
import json
import time
from itertools import combinations

import numpy as np
import torch

import cvae_lib as L
from small_slovo_test import pick_pairs
from variant_gen import Generator

ARM = list(range(11, 17))
SETS = ("real",)                      # extended with the generator methods in main()
HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
ARM_BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12)]


def bone_jitter(x, m):
    """Realism: real bones keep their length over time. Mean over bones of std_t(len) / mean_t(len)."""
    out = []
    for bones, ok in ((ARM_BONES, m[:, 0]),
                      ([(a + L.N_POSE, b + L.N_POSE) for a, b in HAND_BONES], m[:, 1]),
                      ([(a + L.N_POSE + L.N_HAND, b + L.N_POSE + L.N_HAND) for a, b in HAND_BONES], m[:, 2])):
        if ok.sum() < 4:
            continue
        for a, b in bones:
            ln = np.linalg.norm(x[ok, a, :2] - x[ok, b, :2], axis=-1)
            out.append(ln.std() / max(ln.mean(), 1e-3))
    return float(np.mean(out)) if out else np.nan


def align(lo, hi):
    """DTW bounds -> for every frame of a, the matched frame of b."""
    return np.clip(np.round((lo + hi) / 2).astype(int), 0, L.SEQ_LEN - 1)


def parts(x):
    """(T,59,3) -> dict of (T,k,2) arrays: arm joints, wrist positions, hand shape (points minus wrist)."""
    lh, rh = x[:, L.L_HAND, :2], x[:, L.R_HAND, :2]
    return dict(arm=x[:, ARM, :2],
                wrist=np.stack([lh[:, 0], rh[:, 0]], 1),
                shape=np.concatenate([lh[:, 1:] - lh[:, :1], rh[:, 1:] - rh[:, :1]], 1))


def part_masks(m):
    """(T,3) -> per-part point masks (T,k)."""
    T = len(m)
    return dict(arm=np.repeat(m[:, :1], 6, 1),
                wrist=m[:, 1:3],
                shape=np.concatenate([np.repeat(m[:, 1:2], 20, 1), np.repeat(m[:, 2:3], 20, 1)], 1))


def pair_stats(xa, ma, xb, mb, j):
    """b aligned onto a with index map j. Spatial distance per part, offset/time-varying split, timing, visibility."""
    pa, pb = parts(xa), parts(xb[j])
    qa, qb = part_masks(ma), part_masks(mb[j])
    out, deltas = {}, {}
    tot_off = tot_var = 0.0
    for k in pa:
        d = pb[k] - pa[k]                                    # (T,k,2)
        v = qa[k] & qb[k]
        out[f"dist_{k}"] = float(np.linalg.norm(d, axis=-1)[v].mean()) if v.any() else np.nan
        dv = np.where(v[..., None], d, 0.0)
        cnt = v.sum(0)[:, None].clip(min=1)
        off = dv.sum(0) / cnt                                # constant offset per point
        res = np.where(v[..., None], d - off[None], 0.0)
        tot_off += float((off ** 2 * v.sum(0)[:, None]).sum())
        tot_var += float((res ** 2).sum())
        deltas[k] = dv
    out["offset_frac"] = tot_off / max(tot_off + tot_var, 1e-9)
    out["timing"] = float(np.abs(j - np.arange(len(j))).mean() / (L.SEQ_LEN - 1))
    out["vis_disagree"] = float((ma[:, 1:3] != mb[j][:, 1:3]).mean())
    out["dist"] = float(np.nanmean([out["dist_arm"], out["dist_wrist"], out["dist_shape"]]))
    return out, np.concatenate([deltas[k].ravel() for k in ("arm", "wrist", "shape")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signs", type=int, default=150)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", default="vae,rhythm")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    global SETS
    methods = a.methods.split(",")
    SETS = ("real", *methods)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    X, M, data = L.load_built()
    rng = np.random.default_rng(a.seed)
    picks = pick_pairs(data, a.signs, rng, a.n)
    del data
    S, N = len(picks), a.n

    # clip bank: per sign [A, real x N, method1 x N, method2 x N, ...]
    per = 1 + len(SETS) * N
    Xb = np.zeros((S * per, L.SEQ_LEN, L.N_PTS, 3), np.float32)
    Mb = np.zeros((S * per, L.SEQ_LEN, 3), bool)
    for s, (_, ia, _, ex) in enumerate(picks):
        for k, i in enumerate([ia, *ex]):
            Xb[s * per + k], Mb[s * per + k] = X[i], M[i]
    del X, M

    torch.manual_seed(a.seed)
    for gi, meth in enumerate(methods):
        gen, g_rng = Generator(meth, dev, a.temperature), np.random.default_rng(a.seed + 1)
        for s in range(S):
            v, mv = gen.sample(Xb[s * per], Mb[s * per], N, g_rng)
            o = s * per + 1 + (1 + gi) * N
            Xb[o:o + N], Mb[o:o + N] = v, mv
        gen.close()
    print(f"{S} signs | built {len(Xb)} clips ({per} per sign) | {time.time() - t0:.0f}s", flush=True)

    idx = lambda s, which, k: s * per + (0 if which == "A" else 1 + SETS.index(which) * N + k)
    pairs, tags = [], []
    for s in range(S):
        for w in SETS:
            for k in range(N):
                pairs.append((idx(s, "A", 0), idx(s, w, k))); tags.append((s, w, "toA", k, -1))
            for k1, k2 in combinations(range(N), 2):
                pairs.append((idx(s, w, k1), idx(s, w, k2))); tags.append((s, w, "within", k1, k2))
        for w in methods:                                    # coverage: generated vs each real signer
            for r in range(N):
                for k in range(N):
                    pairs.append((idx(s, "real", r), idx(s, w, k))); tags.append((s, w, "cover", r, k))
        for r in range(N):
            pairs.append((idx(s, "real", r), idx(s, "A", 0))); tags.append((s, "A", "cover", r, -1))
    pairs = np.array(pairs)
    lo, hi = L.dtw_bounds(Xb.reshape(len(Xb), L.SEQ_LEN, L.N_PTS, 3), Mb, pairs, dev, chunk=256)
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"DTW on {len(pairs)} pairs | {time.time() - t0:.0f}s", flush=True)

    rows, toA_delta = [], {}
    for p, t, l, h in zip(pairs, tags, lo, hi):
        st, dv = pair_stats(Xb[p[0]], Mb[p[0]], Xb[p[1]], Mb[p[1]], align(l, h))
        rows.append((t, st))
        if t[2] == "toA":
            toA_delta[(t[0], t[1], t[3])] = dv

    res = {}
    keys = ["dist", "dist_arm", "dist_wrist", "dist_shape", "timing", "offset_frac", "vis_disagree"]
    for w in SETS:
        for kind in ("toA", "within"):
            sel = [st for t, st in rows if t[1] == w and t[2] == kind]
            res[f"{w}_{kind}"] = {k: float(np.nanmean([st[k] for st in sel])) for k in keys}
    # coverage: is the nearest generated variant closer to a real signer than A itself?
    cover = {}
    for w in methods:
        gain, wins = [], []
        for s in range(S):
            for r in range(N):
                dA = [st["dist"] for t, st in rows if t[0] == s and t[1] == "A" and t[2] == "cover" and t[3] == r][0]
                dG = min(st["dist"] for t, st in rows if t[0] == s and t[1] == w and t[2] == "cover" and t[3] == r)
                gain.append(1 - dG / dA); wins.append(dG < dA)
        cover[w] = dict(dist_reduction=float(np.mean(gain)), frac_closer_than_A=float(np.mean(wins)))
    res["coverage"] = cover
    # direction: do the 4 deltas from A point the same way (cosine) and how many independent directions (PR)?
    direc = {}
    for w in SETS:
        cos, pr = [], []
        for s in range(S):
            D = np.stack([toA_delta[(s, w, k)] for k in range(N)])
            nrm = np.linalg.norm(D, axis=1, keepdims=True).clip(min=1e-9)
            C = (D / nrm) @ (D / nrm).T
            cos.append(C[np.triu_indices(N, 1)].mean())
            sv = np.linalg.svd(D - D.mean(0), compute_uv=False) ** 2
            pr.append(sv.sum() ** 2 / max((sv ** 2).sum(), 1e-12))
        direc[w] = dict(cosine_between_deltas=float(np.mean(cos)), participation_ratio=float(np.mean(pr)))
    res["direction"] = direc
    jit = {"A": [bone_jitter(Xb[s * per], Mb[s * per]) for s in range(S)]}
    for w in SETS:
        jit[w] = [bone_jitter(Xb[idx(s, w, k)], Mb[idx(s, w, k)]) for s in range(S) for k in range(N)]
    res["bone_jitter"] = {w: float(np.nanmean(v)) for w, v in jit.items()}

    # same-sign check with the frozen critic (trained on ASL + INCLUDE only)
    import sign_critic as SCR
    crit = SCR.load(device=dev)
    E = SCR.embed(crit, Xb, Mb, dev)
    real_ix = [idx(s, "real", k) for s in range(S) for k in range(N)]
    real_lab = torch.tensor([s for s in range(S) for _ in range(N)], device=E.device)
    A_ix = [idx(s, "A", 0) for s in range(S)]
    same = {}
    for w in ("A", *methods):
        if w == "A":
            q, y = A_ix, list(range(S))
        else:
            q = [idx(s, w, k) for s in range(S) for k in range(N)]; y = [s for s in range(S) for _ in range(N)]
        y = torch.tensor(y, device=E.device)
        nn_real = real_lab[(E[q] @ E[real_ix].T).argmax(1)]          # nearest of the 600 real other-signer clips
        nn_A = (E[q] @ E[A_ix].T).argmax(1)                          # nearest signer-A clip (honest: TunSL has these)
        same[w] = dict(nearest_real_is_same_sign=float((nn_real == y).float().mean()),
                       nearest_A_is_own_source=float((nn_A == y).float().mean()))
    # reference: each real signer's clip vs the other real clips of every sign (leave own clip out)
    Er = E[real_ix]; sim = Er @ Er.T; sim.fill_diagonal_(-9)
    same["real"] = dict(nearest_real_is_same_sign=float((real_lab[sim.argmax(1)] == real_lab).float().mean()),
                        nearest_A_is_own_source=float(((Er @ E[A_ix].T).argmax(1) == real_lab).float().mean()))
    res["same_sign"] = same
    del crit

    out = L.ROOT / f"variance_analysis{a.tag}_s{a.seed}.json"
    json.dump(res, open(out, "w"), indent=1)
    np.savez_compressed(L.ROOT / f"variance_analysis_clips{a.tag}_s{a.seed}.npz", X=Xb[: 12 * per], M=Mb[: 12 * per],
                        per=per, n=N, sets=np.array(SETS), keys=np.array([k for k, *_ in picks[:12]]))
    print(json.dumps(res, indent=1))
    print(f"total {time.time() - t0:.0f}s | saved {out}")


if __name__ == "__main__":
    main()
