"""Train the skeleton cVAE v2 (see cvae_lib.py for what changed from the notebook).

    python train_cvae.py --rebuild                       # re-normalize skeletons (after new extraction)
    python train_cvae.py --holdout slovo --out cvae_noslovo.pt   # for the cross-signer proxy test
    python train_cvae.py --out skeleton_cvae_v2.pt       # all training languages (used for TunSL)
"""
import argparse
import hashlib
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn

import cvae_lib as L


@torch.no_grad()
def evaluate(model, Xf, Mb, pairs, lo, hi, dw, k=10, chunk=128):
    model.eval()
    g = torch.Generator(device=Xf.device).manual_seed(0)      # same z every evaluation
    per_pair = {n: [] for n in ("copy_x", "recon_post", "recon_z0", "recon_prior_mean", f"recon_prior_best{k}")}
    sq = {n: 0.0 for n in ("real_dist", "gen_dist", "gen_pair_dist")}
    msum = 0.0
    for s in range(0, len(pairs), chunk):
        a, b = pairs[s:s + chunk, 0], pairs[s:s + chunk, 1]
        x, mx = Xf[a], Mb[a]
        y, my = L.aligned_targets(Xf, Mb, b, lo[s:s + chunk], hi[s:s + chunk])
        mask = L.coord_mask(my) * L.coord_mask(mx)
        err = lambda yh: ((((yh - y) ** 2) * mask).sum((1, 2)) / mask.sum((1, 2)).clamp(min=1))
        per_pair["copy_x"].append(err(x))
        mu, _ = model.enc(x, mx, y, my)
        per_pair["recon_post"].append(err(x + model.dec(x, mx, mu)))
        per_pair["recon_z0"].append(err(x + model.dec(x, mx, torch.zeros_like(mu))))
        errs, gens = [], []
        for _ in range(k):
            z = torch.randn(mu.shape, device=x.device, generator=g)
            gk = x + model.dec(x, mx, z)
            errs.append(err(gk))
            if len(gens) < 2:
                gens.append(gk)
        E = torch.stack(errs)
        per_pair["recon_prior_mean"].append(E.mean(0))
        per_pair[f"recon_prior_best{k}"].append(E.min(0).values)
        sq["real_dist"] += float((((y - x) ** 2) * mask).sum())        # how far a real other signer is from x
        sq["gen_dist"] += float((((gens[0] - x) ** 2) * mask).sum())   # how far a generated variant is from x
        sq["gen_pair_dist"] += float((((gens[0] - gens[1]) ** 2) * mask).sum())   # two variants apart
        msum += float(mask.sum())
    out = {n: float(torch.cat(v).mean()) for n, v in per_pair.items()}
    out.update({n: (v / max(msum, 1)) ** 0.5 for n, v in sq.items()})
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--holdout", default=None, help="dataset left out of training (proxy test)")
    ap.add_argument("--out", default="skeleton_cvae_v2.pt")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--z-dim", type=int, default=32)
    ap.add_argument("--beta-max", type=float, default=0.5)
    ap.add_argument("--anneal-frac", type=float, default=0.3)
    ap.add_argument("--free-bits", type=float, default=0.25)
    ap.add_argument("--lam-delta", type=float, default=0.05)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    if a.rebuild or not (L.ROOT / "normalized_v2.npz").exists():
        t = time.time()
        X, M, data = L.build_normalized()
        print(f"normalized {X.shape} in {time.time() - t:.0f}s")
    X, M, data = L.load_built()
    datasets = [d for d in L.TRAIN_DATASETS if d != a.holdout]
    pairs, keys = L.make_pairs(data, datasets)
    ukeys = np.unique(keys)
    rng = np.random.default_rng(a.seed)
    val_keys = set(rng.choice(ukeys, max(1, int(len(ukeys) * a.val_frac)), replace=False))
    is_val = np.array([k in val_keys for k in keys])
    print(f"datasets {datasets} | {len(ukeys)} signs | {len(pairs)} ordered pairs "
          f"({(~is_val).sum()} train / {is_val.sum()} val)")

    # DTW once per pair, cached (keyed by the pair list + data file)
    h = hashlib.md5(pairs.tobytes() + str(X.shape).encode()).hexdigest()[:12]
    cache = L.ROOT / f"dtw_cache_{h}.npz"
    if cache.exists():
        d = np.load(cache); lo, hi = d["lo"], d["hi"]
    else:
        t = time.time()
        lo, hi = L.dtw_bounds(X, M, pairs, dev)
        np.savez_compressed(cache, lo=lo, hi=hi)
        print(f"DTW for {len(pairs)} pairs in {time.time() - t:.0f}s")

    Xf = torch.from_numpy(X.reshape(len(X), L.SEQ_LEN, L.FEAT)).to(dev)
    Mb = torch.from_numpy(M).to(dev)
    P = torch.from_numpy(pairs).to(dev)
    LO, HI = torch.from_numpy(lo).to(dev), torch.from_numpy(hi).to(dev)
    tr_idx = np.flatnonzero(~is_val)
    va_idx = torch.from_numpy(np.flatnonzero(is_val)).to(dev)

    # equal sampling weight per dataset (as in the notebook), uniform over pairs inside a dataset
    ds_of_pair = np.array([k.split("/")[0] for k in keys])[tr_idx]
    w = np.zeros(len(tr_idx))
    for ds in np.unique(ds_of_pair):
        m = ds_of_pair == ds
        w[m] = 1.0 / m.sum()
    w = torch.from_numpy(w / w.sum()).to(dev)
    tr_idx = torch.from_numpy(tr_idx).to(dev)

    model = L.SkeletonCVAE(a.hidden, a.z_dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    dw = L.delta_weights(dev)
    vp, vlo, vhi = P[va_idx], LO[va_idx], HI[va_idx]
    t0, logs, history = time.time(), [], []
    for step in range(1, a.steps + 1):
        beta = a.beta_max * min(1.0, step / (a.anneal_frac * a.steps))
        sel = tr_idx[torch.multinomial(w, a.batch, replacement=True)]
        pa, pb = P[sel, 0], P[sel, 1]
        x, mx = Xf[pa], Mb[pa]
        y, my = L.aligned_targets(Xf, Mb, pb, LO[sel], HI[sel])
        y_hat, delta, mu, logvar = model(x, mx, y, my)
        loss, parts = L.cvae_loss(y_hat, y, delta, mu, logvar, my, beta, a.lam_delta, a.free_bits, dw)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        logs.append(parts)
        if step % 1000 == 0 or step == a.steps:
            avg = {k: float(np.mean([l[k] for l in logs])) for k in logs[0]}
            logs = []
            ev = evaluate(model, Xf, Mb, vp, vlo, vhi, dw)
            history.append(dict(step=step, beta=beta, **avg, **{"val_" + k: v for k, v in ev.items()}))
            print(f"step {step:6d} beta={beta:.2f} " + " ".join(f"{k}={v:.4f}" for k, v in avg.items())
                  + " | val " + " ".join(f"{k}={v:.4f}" for k, v in ev.items())
                  + f" | {time.time() - t0:.0f}s", flush=True)
    torch.save(dict(state=model.state_dict(), hidden=a.hidden, z_dim=a.z_dim, args=vars(a), history=history),
               L.ROOT / a.out)
    with open(L.ROOT / (a.out[:-3] + "_history.json"), "w") as f:
        json.dump(history, f, indent=1)
    print("saved", L.ROOT / a.out)


if __name__ == "__main__":
    main()
