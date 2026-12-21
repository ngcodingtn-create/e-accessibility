"""3 real persons vs 3 VAE variants of the same sign: measurements + skeleton superpositions.

For each Slovo sign (unseen language): source clip A, 3 OTHER real signers, 3 rhythm-VAE variants, 3 variants of the
new adversarial generator. Every pair of clips is DTW-aligned, then measured per body part:
    dist    : mean distance after time alignment (shoulder widths)
    motion  : same, after removing each point's constant offset -> how differently the hand MOVES
    timing  : how far the time alignment departs from the diagonal (fraction of clip)
Groups compared: real<->real, real<->A, variant<->variant, variant<->A, variant<->real.
If variants behaved like new people: variant<->variant ~ real<->real, variant<->A ~ real<->A, variant<->real ~ real<->real.

Outputs: compare_metrics.png (aggregate bars + per-sign distance matrix + distance-to-A over time)
         compare_skeletons_<i>.png (superposed skeletons at 4 aligned moments + right-hand shape close-up)

    python compare_visual.py --signs 150 --seed 0
"""
import argparse
import json
from itertools import combinations

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import cvae_lib as L  # noqa: E402
from small_slovo_test import pick_pairs  # noqa: E402
from variant_gen import Generator  # noqa: E402

N = 3
SETS = ["real", "rhythm", "adv"]
NAME = {"A": "signer A (source)", "real": "real persons", "rhythm": "rhythm VAE", "adv": "new generator",
        "adv2": "fixed generator"}
COL = {"real": ["#1b64be", "#338ced", "#84b9f3"], "rhythm": ["#007a63", "#00b894", "#66d6bd"],
       "adv": ["#4a30b8", "#6a4ce2", "#a593f0"], "adv2": ["#c4511a", "#f47230", "#f8a57a"]}
BASE = {"real": "#257de0", "rhythm": "#00b894", "adv": "#6a4ce2", "adv2": "#f47230"}
INK, SUB = "#191919", "#666666"
ARM = list(range(11, 17))
ARM_BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
PARTS = ("arm", "wrist", "shape")


def part_xy(x):
    lh, rh = x[:, L.L_HAND, :2], x[:, L.R_HAND, :2]
    return dict(arm=x[:, ARM, :2], wrist=np.stack([lh[:, 0], rh[:, 0]], 1),
                shape=np.concatenate([lh[:, 1:] - lh[:, :1], rh[:, 1:] - rh[:, :1]], 1))


def part_mask(m):
    return dict(arm=np.repeat(m[:, :1], 6, 1), wrist=m[:, 1:3],
                shape=np.concatenate([np.repeat(m[:, 1:2], 20, 1), np.repeat(m[:, 2:3], 20, 1)], 1))


def pair_metrics(xa, ma, xb, mb, j):
    pa, pb, qa, qb = part_xy(xa), part_xy(xb[j]), part_mask(ma), part_mask(mb[j])
    out, per_frame = {}, np.zeros(len(j)); cnt = np.zeros(len(j))
    for k in PARTS:
        d = pb[k] - pa[k]; v = qa[k] & qb[k]
        if not v.any():
            out[f"dist_{k}"] = out[f"motion_{k}"] = np.nan; continue
        n = np.linalg.norm(d, axis=-1)
        out[f"dist_{k}"] = float(n[v].mean())
        off = np.where(v[..., None], d, 0).sum(0) / np.maximum(v.sum(0), 1)[:, None]
        out[f"motion_{k}"] = float(np.linalg.norm(d - off[None], axis=-1)[v].mean())
        per_frame += np.where(v, n, 0).sum(1); cnt += v.sum(1)
    out["timing"] = float(np.abs(j - np.arange(len(j))).mean() / (len(j) - 1))
    out["dist"] = float(np.nanmean([out[f"dist_{k}"] for k in PARTS]))
    return out, per_frame / np.maximum(cnt, 1)


def hand_realism(Xb, Mb, S, per, idx, dev, n_bank=40000, n_query=6000, seed=0):
    """Mean distance from each group's hand shapes (hand-local frame) to the nearest REAL hand of a large bank
    from ASL Citizen + INCLUDE (other languages). Tangled / impossible fingers land far from every real hand."""
    import hand_frame as HF
    X, M, data = L.load_built()
    rows = np.flatnonzero(data.dataset.isin(["asl_citizen", "include"]).to_numpy())
    del data
    rng = np.random.default_rng(seed)
    rows = rng.choice(rows, 3000, replace=False)
    loc = HF.to_local(torch.from_numpy(X[rows].reshape(len(rows), L.SEQ_LEN, L.FEAT)))
    vis = torch.from_numpy(M[rows][..., 1:])
    del X, M
    bank = loc[vis]                                                     # (n,20,3)
    bank = bank[torch.from_numpy(rng.choice(len(bank), min(n_bank, len(bank)), replace=False))].reshape(-1, 60).to(dev)

    def score(ids):
        l = HF.to_local(torch.from_numpy(Xb[ids].reshape(len(ids), L.SEQ_LEN, L.FEAT)))
        q = l[torch.from_numpy(Mb[ids][..., 1:])]
        q = q[torch.from_numpy(rng.choice(len(q), min(n_query, len(q)), replace=False))].reshape(-1, 60).to(dev)
        d = torch.cat([torch.cdist(q[i:i + 1000], bank).min(1).values for i in range(0, len(q), 1000)])
        return float((d / 20 ** 0.5).mean())                           # per-point RMS, in hand-size units
    out = {"A": score([idx(s, "A") for s in range(S)])}
    for w in SETS:
        out[w] = score([idx(s, w, k) for s in range(S) for k in range(N)])
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", type=int, default=3, help="signs drawn as skeleton superpositions")
    ap.add_argument("--methods", default="rhythm,adv")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    global SETS
    SETS = ["real", *a.methods.split(",")]
    dev = "cuda"
    X, M, data = L.load_built()
    picks = pick_pairs(data, a.signs, np.random.default_rng(a.seed), 4)
    del data
    S = len(picks)
    per = 1 + N * len(SETS)
    Xb = np.zeros((S * per, L.SEQ_LEN, L.N_PTS, 3), np.float32); Mb = np.zeros((S * per, L.SEQ_LEN, 3), bool)
    for s, (_, ia, _, ex) in enumerate(picks):
        for k, i in enumerate([ia, *ex[:N]]):
            Xb[s * per + k], Mb[s * per + k] = X[i], M[i]
    del X, M
    idx = lambda s, w, k=0: s * per + (0 if w == "A" else 1 + SETS.index(w) * N + k)
    for w in SETS[1:]:
        gen, rng = Generator(w, dev), np.random.default_rng(a.seed + 1)
        torch.manual_seed(a.seed)
        for s in range(S):
            v, mv = gen.sample(Xb[idx(s, "A")], Mb[idx(s, "A")], N, rng)
            Xb[idx(s, w):idx(s, w) + N], Mb[idx(s, w):idx(s, w) + N] = v, mv
        gen.close()

    clips = ["A"] + [(w, k) for w in SETS for k in range(N)]
    ci = lambda s, c: idx(s, "A") if c == "A" else idx(s, c[0], c[1])
    pairs, tags = [], []
    for s in range(S):
        for c1, c2 in combinations(clips, 2):
            pairs.append((ci(s, c1), ci(s, c2))); tags.append((s, c1, c2))
    lo, hi = L.dtw_bounds(Xb, Mb, np.array(pairs), dev, chunk=256)
    torch.cuda.empty_cache()
    J = np.clip(np.round((lo + hi) / 2).astype(int), 0, L.SEQ_LEN - 1)
    align_to_A = {}
    met, curves = [], {}
    for (s, c1, c2), p, j in zip(tags, pairs, J):
        m, pf = pair_metrics(Xb[p[0]], Mb[p[0]], Xb[p[1]], Mb[p[1]], j)
        g1 = "A" if c1 == "A" else c1[0]; g2 = c2[0]
        met.append((s, g1, g2, c1, c2, m))
        if c1 == "A":
            align_to_A[(s, c2)] = j
            curves.setdefault(g2, []).append(pf)

    groups = {"real ↔ real": ("real", "real"), "real ↔ A": ("A", "real")}
    for w in SETS[1:]:
        groups[f"{NAME[w]}: variant ↔ variant"] = (w, w)
        groups[f"{NAME[w]}: variant ↔ A"] = ("A", w)
        groups[f"{NAME[w]}: variant ↔ real"] = ("real", w)
    keys = [f"dist_{k}" for k in PARTS] + [f"motion_{k}" for k in PARTS] + ["timing"]
    res = {}
    for gname, (g1, g2) in groups.items():
        sel = [m for s, a1, a2, c1, c2, m in met if {a1, a2} == {g1, g2} and (a1, a2) in ((g1, g2), (g2, g1))]
        res[gname] = {k: float(np.nanmean([m[k] for m in sel])) for k in keys}
        res[gname]["n_pairs"] = len(sel)
    res["hand_realism"] = hand_realism(Xb, Mb, S, per, idx, dev)
    json.dump(res, open(L.ROOT / f"compare_metrics{a.tag}_s{a.seed}.json", "w"), indent=1)
    print("hand realism (distance to nearest real hand shape):", {k: round(v, 3) for k, v in res["hand_realism"].items()})
    for g, v in [(g, v) for g, v in res.items() if g != "hand_realism"]:
        print(f"{g:38s}" + " ".join(f"{k}={v[k]:.3f}" for k in keys))

    # ------------------------------------------------------------------ figure 1: measurements
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#cccccc", "axes.labelcolor": SUB,
                         "xtick.color": SUB, "ytick.color": SUB})
    fig = plt.figure(figsize=(17, 11 + 1.2 * (len(SETS) - 3)))
    fig.text(0.02, 0.985, "3 real persons vs 3 generated variants of the same sign  —  150 Slovo signs (language never "
             "seen by the generators), every pair DTW-aligned", fontsize=13, weight="bold", color=INK)
    order = [("real ↔ real", BASE["real"], ""), ("real ↔ A", BASE["real"], "//")]
    for w in SETS[1:]:
        order += [(f"{NAME[w]}: variant ↔ variant", BASE[w], ""), (f"{NAME[w]}: variant ↔ A", BASE[w], "//"),
                  (f"{NAME[w]}: variant ↔ real", BASE[w], "..")]
    panels = [("dist_arm", "Arm pose"), ("dist_wrist", "Hand position"), ("dist_shape", "Hand shape"),
              ("motion_arm", "Arm MOVEMENT (offset removed)"), ("motion_wrist", "Hand MOVEMENT (offset removed)"),
              ("timing", "Timing")]
    for i, (k, title) in enumerate(panels):
        ax = fig.add_axes([0.13 + (i % 3) * 0.29, 0.66 - (i // 3) * 0.3, 0.22, 0.24])
        vals = [res[g][k] for g, _, _ in order]
        bars = ax.barh(range(len(order)), vals, color=[c for _, c, _ in order], edgecolor="white", linewidth=1.5,
                       height=0.72)
        for b_, (_, _, h) in zip(bars, order):
            b_.set_hatch(h)
        for y, v in enumerate(vals):
            ax.text(v, y, f" {v:.3f}", va="center", fontsize=8.5, color=INK)
        ax.axvline(res["real ↔ real"][k], color=BASE["real"], lw=1, ls="--")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([g for g, _, _ in order] if i % 3 == 0 else [], fontsize=8.5)
        ax.invert_yaxis(); ax.set_xlim(0, max(vals) * 1.28)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
    fig.text(0.13, 0.925, "Mean distance between clips (shoulder widths; timing = fraction of the clip).  Dashed line = "
             "real ↔ real.  Plain bar: within the group,  // : to signer A,  .. : variant to real persons",
             fontsize=9.5, color=SUB)
    fig.text(0.13, 0.95, "If a variant behaved like a NEW PERSON, its bars would reach the dashed line.",
             fontsize=11, color=INK)

    # distance-to-A over the sign
    ax = fig.add_axes([0.06, 0.04, 0.3, 0.2])
    t = np.linspace(0, 100, L.SEQ_LEN)
    for w in SETS:
        c = np.array(curves[w]); mu = np.nanmean(c, 0); q1, q3 = np.nanpercentile(c, [25, 75], 0)
        ax.plot(t, mu, color=BASE[w], lw=2, label=NAME[w]); ax.fill_between(t, q1, q3, color=BASE[w], alpha=0.12)
    ax.set_xlabel("% of the sign (signer A's timeline)"); ax.set_ylabel("distance to A")
    ax.set_title("Distance to signer A along the sign (mean, band = middle 50%)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9); ax.spines[["top", "right"]].set_visible(False)

    # one sign's full distance matrix
    s0 = 0
    abbrev = {"real": "R", "rhythm": "rV", "adv": "G", "adv2": "F"}
    labels = ["A"] + [f"{abbrev[w]}{k + 1}" for w in SETS for k in range(N)]
    D = np.zeros((len(clips), len(clips)))
    for s, a1, a2, c1, c2, m in met:
        if s == s0:
            i1, i2 = clips.index(c1), clips.index(c2); D[i1, i2] = D[i2, i1] = m["dist"]
    hr = res["hand_realism"]; hk = ["A", *SETS]
    axh = fig.add_axes([0.47, 0.04, 0.17, 0.2])
    axh.barh(range(len(hk)), [hr[k] for k in hk], color=[INK if k == "A" else BASE[k] for k in hk], height=0.7)
    for y, k in enumerate(hk):
        axh.text(hr[k], y, f" {hr[k]:.3f}", va="center", fontsize=8.5, color=INK)
    axh.axvline(hr["real"], color=BASE["real"], lw=1, ls="--")
    axh.set_yticks(range(len(hk))); axh.set_yticklabels([NAME[k] for k in hk], fontsize=8.5); axh.invert_yaxis()
    axh.set_xlim(0, max(hr.values()) * 1.3); axh.spines[["top", "right"]].set_visible(False)
    axh.set_title("Hand realism: distance to the nearest\nREAL hand shape (lower = more real)", loc="left",
                  fontsize=10.5, color=INK)
    ax = fig.add_axes([0.73, 0.02, 0.2, 0.25])
    im = ax.imshow(D, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8.5)
    for i in range(len(labels)):
        for j2 in range(len(labels)):
            if i != j2:
                ax.text(j2, i, f"{D[i, j2]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if D[i, j2] > D.max() * 0.6 else INK)
    for pos in [0.5 + N * i for i in range(len(SETS))]:
        ax.axhline(pos, color="white", lw=2); ax.axvline(pos, color="white", lw=2)
    ax.set_title(f"One sign: every clip vs every clip", loc="left", fontsize=11, color=INK)
    fig.text(0.94, 0.15, "R = real person\nrV = rhythm-VAE variant\nG = new-generator variant\nF = fixed generator\n\n"
             "Real persons are far from\neach other AND from A;\nvariants cluster around A.", fontsize=9.5, color=SUB,
             va="center")
    fig.savefig(L.ROOT / f"compare_metrics{a.tag}.png", dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ------------------------------------------------------------------ figure 2..: skeleton superpositions
    score = []
    for s in range(S):
        mA = Mb[idx(s, "A")]; rv = min(Mb[idx(s, "real", k)][:, 2].mean() for k in range(N))
        wr = Xb[idx(s, "A")][mA[:, 2], 38, :2]
        score.append(mA[:, 2].mean() + rv + (np.ptp(wr, 0).sum() if len(wr) else 0))
    show = np.argsort(score)[::-1][:a.show]
    moments = [12, 26, 40, 54]
    for n_fig, s in enumerate(show):
        key = picks[s][0]
        fig, axes = plt.subplots(len(SETS), 5, figsize=(17, 3.5 * len(SETS)),
                                 gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 0.9]))
        xa, ma = Xb[idx(s, "A")], Mb[idx(s, "A")]
        for r, w in enumerate(SETS):
            for c, t_ in enumerate(moments + ["hand"]):
                ax = axes[r, c]
                def draw(x, m, frame, color, lw, z):
                    p = x[frame]
                    if t_ == "hand":
                        if m[frame, 2]:
                            h = p[L.R_HAND, :2] - p[L.R_HAND][0, :2]
                            for b1, b2 in HAND_BONES:
                                ax.plot(h[[b1, b2], 0], h[[b1, b2], 1], color=color, lw=lw, zorder=z,
                                        solid_capstyle="round")
                        return
                    for b1, b2 in ARM_BONES:
                        ax.plot(p[[b1, b2], 0], p[[b1, b2], 1], color=color, lw=lw, zorder=z, solid_capstyle="round")
                    for hand, sl in ((1, L.L_HAND), (2, L.R_HAND)):
                        if m[frame, hand]:
                            h = p[sl, :2]
                            for b1, b2 in HAND_BONES:
                                ax.plot(h[[b1, b2], 0], h[[b1, b2], 1], color=color, lw=lw * 0.6, zorder=z)
                    ax.scatter(p[0, 0], p[0, 1], s=18, color=color, zorder=z)
                fA = moments[2] if t_ == "hand" else t_
                for k in range(N):
                    x_, m_ = Xb[idx(s, w, k)], Mb[idx(s, w, k)]
                    j = align_to_A[(s, (w, k))]
                    draw(x_, m_, j[fA], COL[w][k], 2.0, 2)
                draw(xa, ma, fA, INK, 2.6, 3)
                ax.set_aspect("equal"); ax.invert_yaxis()
                if t_ == "hand":
                    ax.set_xlim(-0.55, 0.55); ax.set_ylim(0.6, -0.75)
                else:
                    ax.set_xlim(-1.9, 1.9); ax.set_ylim(1.9, -1.3)
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color("#dddddd")
                if r == 0:
                    ax.set_title("right hand shape (wrist-centred), 60%" if t_ == "hand" else f"{round(t_ / 63 * 100)}% "
                                 "of the sign", fontsize=10.5, color=INK)
                if c == 0:
                    ax.set_ylabel(f"{NAME[w]}\n(3 in colour, A in black)", fontsize=11, color=BASE[w], weight="bold")
            mrow = [m for ss, a1, a2, c1, c2, m in met if ss == s and a1 == w and a2 == w]
            mA_ = [m for ss, a1, a2, c1, c2, m in met if ss == s and a1 == "A" and a2 == w]
            axes[r, 4].text(0.03, 0.03, f"between the 3: {np.nanmean([m['dist'] for m in mrow]):.2f}   "
                            f"to A: {np.nanmean([m['dist'] for m in mA_]):.2f}", transform=axes[r, 4].transAxes,
                            fontsize=9.5, color=INK, va="bottom")
        fig.suptitle(f"Sign “{key.split('/', 1)[-1]}” (Slovo): superposition at the same moments (DTW-aligned to A)",
                     fontsize=13, weight="bold", color=INK, x=0.02, ha="left")
        fig.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.05, wspace=0.05, hspace=0.12)
        fig.savefig(L.ROOT / f"compare_skeletons{a.tag}_{n_fig + 1}.png", dpi=110, facecolor="white")
        plt.close(fig)
    print("saved compare_metrics.png and", a.show, "skeleton figures")


if __name__ == "__main__":
    main()
