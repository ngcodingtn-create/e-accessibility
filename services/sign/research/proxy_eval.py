"""Honest test of cVAE augmentation where other signers exist: a language the cVAE never saw.

TunSL has one signer, so "does augmentation help on new signers?" can't be measured there yet.
Here we mimic its situation on a held-out training language (default Slovo):
  train the classifier on ONE signer per sign, test on the OTHER signers of the same signs.
    A  classic augmentation only (tounes_sign_ai/tsl/augment.py)           <- what TunSL has today
    B  A + cVAE variants of each training clip (cVAE trained WITHOUT this language)
    C  cVAE variants ONLY (the real training clip itself is never shown)

    python proxy_eval.py --cvae cvae_noslovo.pt --holdout slovo
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import cvae_lib as L
import skel_convert as SC

sys.path.insert(0, str(Path(__file__).resolve().parent / "tounes_sign_ai"))
from tsl.dataset import SignDataset, feature_stats  # noqa: E402
from tsl.features import feature_dim  # noqa: E402
from tsl.model import SignNet  # noqa: E402

GROUPS = ("pose", "hands", "shape", "vel")      # no face: the cVAE skeletons have none


def split_one_signer(data, holdout, seed):
    rng = np.random.default_rng(seed)
    sub = data[data.dataset == holdout]
    train, test = [], []
    for k, idx in sub.groupby("key").indices.items():
        idx = sub.index[idx]
        signers = data.loc[idx, "signer"].to_numpy()
        if len(set(signers)) < 2:
            continue
        a = rng.choice(idx)
        train.append(a)
        test += [b for b in idx if data.loc[b, "signer"] != data.loc[a, "signer"]]
    return np.array(train), np.array(test)


@torch.no_grad()
def accuracy(model, loader, dev):
    model.eval()
    c1 = c5 = n = 0
    for x, y in loader:
        lo = model(x.to(dev))
        top = lo.topk(5, 1).indices.cpu()
        c1 += (top[:, 0] == y).sum().item()
        c5 += (top == y[:, None]).any(1).sum().item()
        n += len(y)
    model.train()
    return c1 / n, c5 / n


def train_classifier(items, test_items, n_classes, a, dev, tag):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    ds = SignDataset(items, 32, GROUPS, train=True, repeat=1)
    ld = DataLoader(ds, batch_size=64, shuffle=True, num_workers=a.workers, persistent_workers=True)
    te = DataLoader(SignDataset(test_items, 32, GROUPS, train=False), batch_size=256, num_workers=2)
    base = [it for it in items if it.get("real")] or items[:: max(1, len(items) // 5000)]
    model = SignNet(feature_dim(GROUPS), n_classes, "gru", 128, 2, 0.4, 32)
    mu, sd = feature_stats(base, 32, GROUPS, n_aug=3)
    model.mu.copy_(mu); model.sd.copy_(sd)
    model.to(dev)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=a.epochs, steps_per_epoch=len(ld))
    curve = []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        for x, y in ld:
            x, y = x.to(dev), y.to(dev)
            loss = crit(model(x), y)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        if ep % 5 == 0 or ep == a.epochs:
            t1, t5 = accuracy(model, te, dev)
            curve.append((ep, t1, t5))
            print(f"  [{tag}] ep {ep:3d} test top1 {t1:.3f} top5 {t5:.3f} | {time.time() - t0:.0f}s", flush=True)
    return curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cvae", default="cvae_noslovo.pt")
    ap.add_argument("--holdout", default="slovo")
    ap.add_argument("--variants", type=int, default=10)
    ap.add_argument("--per-sign", type=int, default=20, help="training samples per sign per epoch")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default="AB", help="any of A, B, C")
    ap.add_argument("--tag", default="", help="suffix for the results file")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    X, M, data = L.load_built()
    tr, te = split_one_signer(data, a.holdout, a.seed)
    keys = sorted(set(data.loc[tr, "key"]))
    k2y = {k: i for i, k in enumerate(keys)}
    print(f"{a.holdout}: {len(keys)} signs | train {len(tr)} clips (1 signer/sign) | test {len(te)} clips "
          f"(other signers)")
    mk = lambda i, seq, real: dict(seq=seq, y=k2y[data.loc[i, "key"]], real=real)
    real = [mk(i, SC.to_classifier(X[i], M[i]), True) for i in tr]
    test = [mk(i, SC.to_classifier(X[i], M[i]), True) for i in te]

    results = {}
    if "A" in a.only:
        results["A_classic_aug"] = train_classifier(real * a.per_sign, test, len(keys), a, dev, "A")
    if "B" in a.only or "C" in a.only:
        cvae, _ = L.load_cvae(L.ROOT / a.cvae, dev)
        Xf = torch.from_numpy(X.reshape(len(X), L.SEQ_LEN, L.FEAT)).to(dev)
        Mb = torch.from_numpy(M).to(dev)
        variants = []
        torch.manual_seed(a.seed)
        for i in tr:
            d = cvae.sample_delta(Xf[i], Mb[i], n=a.variants, temperature=a.temperature)
            v = (Xf[i][None] + d).cpu().numpy().reshape(a.variants, L.SEQ_LEN, L.N_PTS, 3)
            variants += [mk(i, SC.to_classifier(vk, M[i]), False) for vk in v]
        half = a.per_sign // 2
        rep = max(1, round(half / a.variants))
        if "B" in a.only:
            results["B_classic_plus_cvae"] = train_classifier(real * half + variants * rep, test, len(keys), a,
                                                              dev, "B")
        if "C" in a.only:          # never sees a real clip: VAE variants only
            rep = max(1, round(a.per_sign / a.variants))
            results["C_cvae_only"] = train_classifier(variants * rep, test, len(keys), a, dev, "C")

    out = L.ROOT / f"proxy_{a.holdout}_{Path(a.cvae).stem}{a.tag}.json"
    with open(out, "w") as f:
        json.dump(dict(args=vars(a), n_signs=len(keys), n_test=len(te), results=results), f, indent=1)
    print("\nfinal test top-1 / top-5:")
    for k, c in results.items():
        print(f"  {k:22s} {c[-1][1]:.3f} / {c[-1][2]:.3f}")
    print("saved", out)


if __name__ == "__main__":
    main()
