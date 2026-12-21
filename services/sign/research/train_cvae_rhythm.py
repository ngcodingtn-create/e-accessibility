"""Train the rhythm-aware cVAE (cvae_rhythm.py). One job, low memory.

    python train_cvae_rhythm.py --holdout slovo --steps 10000 --out cvae_rhythm_noslovo.pt
"""
import argparse
import hashlib
import json
import time

import numpy as np
import torch
import torch.nn as nn

import cvae_lib as L
import cvae_rhythm as R

T = L.SEQ_LEN


@torch.no_grad()
def evaluate(model, Xf, Mb, P, LO, HI, G, k=10, chunk=128):
    """Spatial + rhythm diversity vs real signers, and how close variants get to the REAL other signer."""
    model.eval()
    gen = torch.Generator(device=Xf.device).manual_seed(0)
    acc = {n: [] for n in ("full_copy_x", "full_no_warp_best", "full_rhythm_vae_best",
                           "rhythm_err_identity", "rhythm_err_best")}
    warp = {n: [] for n in ("real", "gen", "gen_pair")}
    sp = {n: 0.0 for n in ("real", "gen_pair")}
    msum = 0.0
    ar = torch.arange(T, device=Xf.device).float()
    for s in range(0, len(P), chunk):
        a, b = P[s:s + chunk, 0], P[s:s + chunk, 1]
        x, mx, yraw, myraw = Xf[a], Mb[a], Xf[b], Mb[b]
        y, my = L.aligned_targets(Xf, Mb, b, LO[s:s + chunk], HI[s:s + chunk])
        g = G[s:s + chunk]
        mask_al = L.coord_mask(my) * L.coord_mask(mx)
        full_err = lambda v, mv: ((((v - yraw) ** 2) * L.coord_mask(myraw) * L.coord_mask(mv)).sum((1, 2))
                                  / (L.coord_mask(myraw) * L.coord_mask(mv)).sum((1, 2)).clamp(min=1))
        acc["full_copy_x"].append(full_err(x, mx))
        acc["rhythm_err_identity"].append(((g - ar) / T).abs().mean(1))
        warp["real"].append(((g - ar) / T).abs().mean(1))
        e_now, e_rv, e_rh, gs, vs = [], [], [], [], []
        for _ in range(k):
            z = torch.randn(len(a), model.z_dim, device=x.device, generator=gen)
            zs, zr = model.split(z)
            d = model.dec(x, mx, zs)
            gh = model.rhythm(x, mx, zr)
            v, mv = R.apply_warp(x + d, mx, gh)
            e_now.append(full_err(x + d, mx)); e_rv.append(full_err(v, mv))
            e_rh.append(((gh - g) / T).abs().mean(1))
            gs.append(gh); vs.append(x + d)
        acc["full_no_warp_best"].append(torch.stack(e_now).min(0).values)
        acc["full_rhythm_vae_best"].append(torch.stack(e_rv).min(0).values)
        acc["rhythm_err_best"].append(torch.stack(e_rh).min(0).values)
        warp["gen"].append(((gs[0] - ar) / T).abs().mean(1))
        warp["gen_pair"].append(((gs[0] - gs[1]) / T).abs().mean(1))
        sp["real"] += float((((y - x) ** 2) * mask_al).sum())
        sp["gen_pair"] += float((((vs[0] - vs[1]) ** 2) * mask_al).sum())
        msum += float(mask_al.sum())
    out = {n: float(torch.cat(v).mean()) for n, v in acc.items()}
    out.update({f"warp_{n}": float(torch.cat(v).mean()) for n, v in warp.items()})
    out.update({f"space_{n}": (v / max(msum, 1)) ** 0.5 for n, v in sp.items()})
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", default="slovo")
    ap.add_argument("--out", default="cvae_rhythm_noslovo.pt")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--beta-max", type=float, default=1.0)
    ap.add_argument("--free-bits", type=float, default=0.1)
    ap.add_argument("--lam-delta", type=float, default=0.05)
    ap.add_argument("--lam-rhythm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    X, M, data = L.load_built()
    datasets = [d for d in L.TRAIN_DATASETS if d != a.holdout]
    pairs, keys = L.make_pairs(data, datasets)
    del data
    ukeys = np.unique(keys)
    rng = np.random.default_rng(a.seed)
    val_keys = set(rng.choice(ukeys, max(1, int(len(ukeys) * 0.05)), replace=False))
    is_val = np.array([k in val_keys for k in keys])
    h = hashlib.md5(pairs.tobytes() + str(X.shape).encode()).hexdigest()[:12]
    cache = L.ROOT / f"dtw_cache_{h}.npz"
    if cache.exists():
        d = np.load(cache); lo, hi = d["lo"], d["hi"]
    else:
        lo, hi = L.dtw_bounds(X, M, pairs, dev)
        np.savez_compressed(cache, lo=lo, hi=hi)
    G = R.warp_targets(lo, hi)
    print(f"datasets {datasets} | {len(pairs)} pairs ({(~is_val).sum()} train / {is_val.sum()} val) | "
          f"real rhythm offset {np.abs(G - np.arange(T)).mean() / T:.3f} of the clip", flush=True)

    Xf = torch.from_numpy(X.reshape(len(X), T, L.FEAT)).to(dev)
    Mb = torch.from_numpy(M).to(dev)
    del X, M
    P = torch.from_numpy(pairs).to(dev)
    LO, HI, Gt = (torch.from_numpy(v).to(dev) for v in (lo, hi, G))
    tr = np.flatnonzero(~is_val)
    ds = np.array([k.split("/")[0] for k in keys])[tr]
    w = np.zeros(len(tr))
    for d_ in np.unique(ds):
        w[ds == d_] = 1.0 / (ds == d_).sum()
    w = torch.from_numpy(w / w.sum()).to(dev)
    tr = torch.from_numpy(tr).to(dev)
    va = torch.from_numpy(np.flatnonzero(is_val)[:1500]).to(dev)

    model = R.RhythmCVAE().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    dw = L.delta_weights(dev)
    t0, logs, hist = time.time(), [], []
    for step in range(1, a.steps + 1):
        beta = a.beta_max * min(1.0, step / (0.3 * a.steps))
        sel = tr[torch.multinomial(w, a.batch, replacement=True)]
        x, mx = Xf[P[sel, 0]], Mb[P[sel, 0]]
        y, my = L.aligned_targets(Xf, Mb, P[sel, 1], LO[sel], HI[sel])
        g = Gt[sel]
        delta, g_hat, mu, logvar = model(x, mx, y, my, g)
        loss, parts = R.loss_fn(delta, g_hat, x, y, my, g, mu, logvar, beta, a.lam_delta, a.lam_rhythm,
                                a.free_bits, dw)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        logs.append(parts)
        if step % 1000 == 0 or step == a.steps:
            avg = {k: float(np.mean([l[k] for l in logs])) for k in logs[0]}
            logs = []
            ev = evaluate(model, Xf, Mb, P[va], LO[va], HI[va], Gt[va])
            hist.append(dict(step=step, **avg, **ev))
            print(f"step {step:6d} " + " ".join(f"{k}={v:.4f}" for k, v in avg.items()) + "\n   val "
                  + " ".join(f"{k}={v:.4f}" for k, v in ev.items()) + f" | {time.time() - t0:.0f}s", flush=True)
    torch.save(dict(state=model.state_dict(), hidden=256, z_style=model.z_style, z_rhythm=model.z_rhythm,
                    args=vars(a), history=hist), L.ROOT / a.out)
    print("saved", L.ROOT / a.out)


if __name__ == "__main__":
    main()
