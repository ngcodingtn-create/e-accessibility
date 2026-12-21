"""TunSL: train the BiGRU on cVAE examples ONLY, test on the real SooSL clips.

The model never sees a real clip during training. If it still recognises the real signs, the generated
examples carry the sign. Caveat: each generated example was made FROM one of these real clips, so this is
optimistic; proxy_eval.py --only C runs the strict version (test on other real people) on Slovo / ASL.

    python train_synthetic_tunsl.py --cache train_cvae15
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

sys.path.insert(0, str(Path(__file__).resolve().parent / "tounes_sign_ai"))
from tsl.data_io import load_cache  # noqa: E402
from tsl.dataset import SignDataset, feature_stats  # noqa: E402
from tsl.features import ALL_GROUPS, feature_dim  # noqa: E402
from tsl.model import SignNet  # noqa: E402


@torch.no_grad()
def scores(model, items, dev):
    model.eval()
    ld = DataLoader(SignDataset(items, 32, ALL_GROUPS, train=False), batch_size=256)
    c1 = c5 = n = 0
    for x, y in ld:
        top = model(x.to(dev)).topk(5, 1).indices.cpu()
        c1 += (top[:, 0] == y).sum().item()
        c5 += (top == y[:, None]).any(1).sum().item()
        n += len(y)
    model.train()
    return c1 / n, c5 / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="train_cvae15")
    ap.add_argument("--classic-aug", type=int, default=1, help="1 = also apply augment.py on top of the variants")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--repeat", type=int, default=6)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    real = load_cache("train")
    labels = sorted({it["label"] for it in real})
    l2i = {l: i for i, l in enumerate(labels)}
    synth = [dict(it, y=l2i[it["label"]]) for it in load_cache(a.cache)]
    test_orig = [dict(it, y=l2i[it["label"]]) for it in real if it.get("tag", 0) == 0]
    test_pix = [dict(it, y=l2i[it["label"]]) for it in real if it.get("tag", 0) != 0]
    print(f"{len(labels)} classes | train: {len(synth)} VAE examples only | "
          f"test: {len(test_orig)} real clips (+ {len(test_pix)} pixel-variant re-extractions)")

    if a.classic_aug:
        ds = SignDataset(synth, 32, ALL_GROUPS, train=True, repeat=a.repeat)
    else:
        ds = SignDataset(synth * a.repeat, 32, ALL_GROUPS, train=False)
    ld = DataLoader(ds, batch_size=64, shuffle=True, num_workers=a.workers, persistent_workers=True)
    model = SignNet(feature_dim(ALL_GROUPS), len(labels), "gru", 128, 2, 0.4, 32)
    mu, sd = feature_stats(synth[::4], 32, ALL_GROUPS, n_aug=3)          # statistics from VAE data only
    model.mu.copy_(mu); model.sd.copy_(sd)
    model.to(dev)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=a.epochs, steps_per_epoch=len(ld))
    curve, t0 = [], time.time()
    for ep in range(1, a.epochs + 1):
        for x, y in ld:
            x, y = x.to(dev), y.to(dev)
            loss = crit(model(x), y)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        if ep % 5 == 0 or ep == a.epochs:
            o, p = scores(model, test_orig, dev), scores(model, test_pix, dev)
            curve.append((ep, *o, *p))
            print(f"ep {ep:3d} | real clips top1 {o[0]:.3f} top5 {o[1]:.3f} | pixel variants top1 {p[0]:.3f} "
                  f"top5 {p[1]:.3f} | {time.time() - t0:.0f}s", flush=True)
    out = Path(__file__).resolve().parent / f"synthetic_only_{a.cache}_aug{a.classic_aug}.json"
    json.dump(dict(args=vars(a), curve=curve), open(out, "w"), indent=1)
    torch.save(dict(state=model.state_dict(), labels=labels), out.with_suffix(".pt"))
    print("saved", out)


if __name__ == "__main__":
    main()
