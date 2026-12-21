"""Entraînement du classifieur de signes (séquences complètes, forte augmentation).

    python train.py                       # GRU bidirectionnel (recommandé pour ~279 vidéos)
    python train.py --arch lstm
    python train.py --arch transformer    # seulement si beaucoup plus de données
    python train.py --no-face             # compare avec / sans visage

Validation :
  - si cache/val.pkl existe (clips d'AUTRES signeurs, data/val) -> sélection du meilleur modèle dessus (fiable) ;
  - sinon "pseudo-validation" sur des variantes augmentées des mêmes vidéos : OPTIMISTE, ne prouve rien.
    Dans ce cas on garde simplement le dernier modèle.
"""
import argparse
import os
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from tsl import config as C
from tsl.data_io import load_cache
from tsl.dataset import SignDataset, feature_stats
from tsl.features import ALL_GROUPS, feature_dim
from tsl.model import SignNet


DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate(model, loader, crit):
    model.eval()
    tot = n = c1 = c5 = 0
    for x, y in loader:
        x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
        lo = model(x)
        tot += crit(lo, y).item() * len(y)
        k = min(5, lo.size(1))
        top = lo.topk(k, 1).indices
        c1 += (top[:, 0] == y).sum().item()
        c5 += (top == y[:, None]).any(1).sum().item()
        n += len(y)
    return tot / n, c1 / n, c5 / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="gru", choices=["gru", "lstm", "transformer"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--repeat", type=int, default=20, help="variantes augmentées de chaque vidéo par époque")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--T", type=int, default=C.T)
    ap.add_argument("--no-face", action="store_true")
    ap.add_argument("--no-vel", action="store_true")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--workers", type=int, default=0 if os.name == "nt" else min(12, os.cpu_count() or 1),
                    help="processus d'augmentation (DataLoader) ; 0 conseillé sous Windows")
    ap.add_argument("--resume", action="store_true", help="reprend depuis models/<nom>_last.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--extra-cache", default=None,
                    help="cache en plus pour l'entraînement (ex. train_cvae : variantes cVAE, augment_tunsl.py)")
    ap.add_argument("--extra-repeat", type=int, default=2, help="variantes augmentées de chaque séquence en plus")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    groups = tuple(g for g in ALL_GROUPS if not (a.no_face and g == "face") and not (a.no_vel and g == "vel"))
    items = load_cache("train")
    labels = sorted({it["label"] for it in items})
    l2i = {l: i for i, l in enumerate(labels)}
    display = {}
    for it in items:
        it["y"] = l2i[it["label"]]
        display.setdefault(it["label"], it.get("display") or it["label"])
    per_class = Counter(it["y"] for it in items)
    print(f"Classes : {len(labels)} | séquences d'entraînement : {len(items)} "
          f"(par classe : min {min(per_class.values())}, max {max(per_class.values())})")
    print(f"Features : {groups} -> dimension {feature_dim(groups)} | modèle : {a.arch}")

    val_items = [dict(it, y=l2i[it["label"]]) for it in load_cache("val", required=False) if it["label"] in l2i]
    real_val = len(val_items) > 0
    if real_val:
        print(f"Validation RÉELLE : {len(val_items)} clips (data/val)")
        val_ds = SignDataset(val_items, a.T, groups, train=False)
    else:
        print("[!] Pas de data/val : pseudo-validation sur variantes augmentées des mêmes vidéos (optimiste).")
        val_ds = SignDataset(items, a.T, groups, train=True, repeat=2, fixed_seed=12345)

    train_ds = SignDataset(items, a.T, groups, train=True, repeat=a.repeat)
    if a.extra_cache:
        extra = [dict(it, y=l2i[it["label"]]) for it in load_cache(a.extra_cache) if it["label"] in l2i]
        print(f"+ {len(extra)} séquences de {a.extra_cache} (x{a.extra_repeat} par époque)")
        train_ds = ConcatDataset([train_ds, SignDataset(extra, a.T, groups, train=True, repeat=a.extra_repeat)])
    train_ld = DataLoader(train_ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                          persistent_workers=a.workers > 0, pin_memory=DEV.type == 'cuda',
                          prefetch_factor=4 if a.workers > 0 else None)
    val_ld = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=min(a.workers, 4))

    model = SignNet(feature_dim(groups), len(labels), a.arch, a.hidden, a.layers, a.dropout, a.T)
    mu, sd = feature_stats(items, a.T, groups)
    model.mu.copy_(mu)
    model.sd.copy_(sd)
    model.to(DEV)
    print(f"Paramètres : {sum(p.numel() for p in model.parameters()):,} | device : {DEV} | workers : {a.workers}")

    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, epochs=a.epochs, steps_per_epoch=len(train_ld))

    C.MODELS_DIR.mkdir(exist_ok=True, parents=True)
    out = a.out or str(C.MODELS_DIR / f"sign_{a.arch}.pt")
    ck_base = dict(labels=labels, display=[display[l] for l in labels], arch=a.arch, hidden=a.hidden,
                   layers=a.layers, dropout=a.dropout, T=a.T, groups=list(groups), in_dim=feature_dim(groups))
    last = out[:-3] + "_last.pt"
    best, bad, start = (-1.0, 1e9), 0, 1
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location=DEV, weights_only=False)
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        best, bad, start = tuple(ck["best"]), ck["bad"], ck["epoch"] + 1
        torch.set_rng_state(ck["rng"].cpu())
        print(f"Reprise depuis {last} : époque {start}/{a.epochs}")
    elif a.resume:
        print(f"[!] --resume : {last} introuvable, départ de zéro.")
    t_start = time.time()
    nb = len(train_ld)
    for ep in range(start, a.epochs + 1):
        model.train()
        t0, tl, tn, tc = time.time(), 0.0, 0, 0
        for bi, (x, y) in enumerate(train_ld, 1):
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            opt.zero_grad()
            lo = model(x)
            loss = crit(lo, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl += loss.item() * len(y)
            tn += len(y)
            tc += (lo.argmax(1) == y).sum().item()
            if bi % 5 == 0 or bi == nb:
                f = int(25 * bi / nb)
                sys.stdout.write(f"\r  ép {ep}/{a.epochs} [{'#' * f}{'.' * (25 - f)}] {bi}/{nb} "
                                 f"loss {tl / tn:.3f} acc {tc / tn:.3f} | {time.time() - t0:.0f}s   ")
                sys.stdout.flush()
        vl, v1, v5 = evaluate(model, val_ld, crit)
        tag = "val " if real_val else "pseudo-val "
        el = time.time() - t_start
        eta = el / (ep - start + 1) * (a.epochs - ep)
        print(f"\rép {ep:3d}/{a.epochs} | train loss {tl / tn:.3f} acc {tc / tn:.3f} | {tag}loss {vl:.3f} "
              f"top1 {v1:.3f} top5 {v5:.3f} | {time.time() - t0:.0f}s | total {el / 60:.1f} min, ETA {eta / 60:.1f} min",
              flush=True)
        if real_val:
            if (v1, -vl) > (best[0], -best[1]):
                best, bad = (v1, vl), 0
                torch.save(dict(ck_base, state=model.state_dict(), val_top1=v1), out)
            else:
                bad += 1
        torch.save(dict(ck_base, state=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=ep, best=list(best), bad=bad, rng=torch.get_rng_state()), last)
        if not real_val:
            torch.save(dict(ck_base, state=model.state_dict()), out)   # modèle utilisable à tout moment
        if real_val and bad >= a.patience:
            print("Arrêt anticipé.")
            break
    if not real_val:
        torch.save(dict(ck_base, state=model.state_dict()), out)
    print(f"\nModèle sauvegardé : {out}" + (f"  (meilleur val top1 = {best[0]:.3f})" if real_val else ""))
    if not real_val:
        print("Pour une vraie mesure : enregistre d'autres personnes (record_clips.py) -> data/test, puis evaluate.py")


if __name__ == "__main__":
    main()
