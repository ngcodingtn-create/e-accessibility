"""Small, sequential, low-memory check of the cVAE on Slovo (a language the cVAE never saw).

For N signs: one clip by signer A (train) and one clip by a different signer B (test).
  #1  BiGRU trained on signer A only (classic augmentation)
  #2  BiGRU trained on signer A + cVAE variants of signer A (same number of steps)
  #3  BiGRU trained on the cVAE variants only (never sees a real clip)
  #4  BiGRU trained on signer A + 1 other REAL signer          (upper bound for what "another signer" is worth)
  #5  BiGRU trained on signer A + 4 other REAL signers
  #6  BiGRU trained on signer A + rhythm-aware cVAE variants (posture AND timing change)
  #7  BiGRU trained on rhythm-aware cVAE variants only
All tested on signer B: accuracy, macro precision, macro F1, top-5.
One job at a time, no DataLoader worker processes.

    python small_slovo_test.py --signs 200
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import cvae_lib as L
import skel_convert as SC

sys.path.insert(0, str(Path(__file__).resolve().parent / "tounes_sign_ai"))
from tsl.augment import augment  # noqa: E402
from tsl.dataset import feature_stats  # noqa: E402
from tsl.features import build_features, feature_dim, resample  # noqa: E402
from tsl.model import SignNet  # noqa: E402

GROUPS = ("pose", "hands", "shape", "vel")
T = 32


def pick_pairs(data, n_signs, rng, n_extra):
    """Per sign: clip by signer A (train), clip by signer B (test), one clip by each of n_extra OTHER signers."""
    sub = data[data.dataset == "slovo"]
    pairs = []
    for k, idx in sub.groupby("key").indices.items():
        idx = sub.index[idx]
        by_signer = {}
        for i in rng.permutation(idx):
            by_signer.setdefault(data.loc[i, "signer"], i)
        if len(by_signer) < 2 + n_extra:
            continue
        who = rng.permutation(list(by_signer))
        clips = [by_signer[w] for w in who]
        pairs.append((k, clips[0], clips[1], clips[2:2 + n_extra]))
    order = rng.permutation(len(pairs))[:n_signs]
    return [pairs[i] for i in sorted(order)]


def metrics(y, pred, top5, n_classes):
    acc = float((pred == y).mean())
    prec, rec, f1 = [], [], []
    for c in range(n_classes):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        prec.append(p); rec.append(r); f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return dict(accuracy=acc, precision=float(np.mean(prec)), recall=float(np.mean(rec)),
                f1=float(np.mean(f1)), top5=float(np.mean(top5)))


def train_and_test(train_items, test_seqs, test_y, n_classes, a, dev, name):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    real = [it for it in train_items if it["real"]] or train_items
    model = SignNet(feature_dim(GROUPS), n_classes, "gru", 128, 2, 0.4, T)
    mu, sd = feature_stats(real, T, GROUPS, n_aug=3)
    model.mu.copy_(mu); model.sd.copy_(sd)
    model.to(dev)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    steps_per_epoch = int(np.ceil(len(train_items) / a.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=a.epochs, steps_per_epoch=steps_per_epoch)
    t0 = time.time()
    for ep in range(a.epochs):
        order = rng.permutation(len(train_items))
        for s in range(0, len(order), a.batch):
            batch = [train_items[i] for i in order[s:s + a.batch]]
            x = torch.from_numpy(np.stack([build_features(augment(it["seq"], T, rng), GROUPS) for it in batch]))
            y = torch.tensor([it["y"] for it in batch])
            loss = crit(model(x.to(dev)), y.to(dev))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(np.stack([build_features(resample(s, T), GROUPS) for s in test_seqs]))
        logits = model(x.to(dev)).cpu()
    top = logits.topk(5, 1).indices.numpy()
    m = metrics(test_y, top[:, 0], (top == test_y[:, None]).any(1), n_classes)
    print(f"{name:34s} acc {m['accuracy']:.3f}  precision {m['precision']:.3f}  recall {m['recall']:.3f}  "
          f"F1 {m['f1']:.3f}  top5 {m['top5']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signs", type=int, default=200)
    ap.add_argument("--cvae", default="cvae_noslovo.pt")
    ap.add_argument("--variants", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=1.5)
    ap.add_argument("--per-sign", type=int, default=20, help="training samples per sign per epoch")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--extra-signers", type=int, default=4, help="real extra signers for rows #4/#5")
    ap.add_argument("--rhythm-cvae", default="cvae_rhythm_noslovo.pt")
    ap.add_argument("--rows", default="12345", help="which table rows to (re)train, e.g. 67")
    ap.add_argument("--gen-method", default="vaeswap_s1.3", help="variant_gen method for rows #8/#9")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.time()

    X, M, data = L.load_built()
    rng = np.random.default_rng(a.seed)
    pairs = pick_pairs(data, a.signs, rng, a.extra_signers)
    rows = sorted({i for _, ia, ib, ex in pairs for i in (ia, ib, *ex)})
    X, M = X[rows].copy(), M[rows].copy()              # keep only the clips we use, free the rest
    pos = {r: j for j, r in enumerate(rows)}
    signers = data["signer"].to_numpy()
    del data
    n = len(pairs)
    print(f"Slovo subset: {n} signs | train = signer A (1 clip/sign) | test = a different signer B (1 clip/sign)")
    print(f"distinct signers: A {len({signers[ia] for _, ia, _, _ in pairs})}, "
          f"B {len({signers[ib] for _, _, ib, _ in pairs})} | {a.extra_signers} extra real signers per sign\n")

    item = lambda i, c, real=True: dict(seq=SC.to_classifier(X[pos[i]], M[pos[i]]), y=c, real=real)
    A = [item(ia, c) for c, (_, ia, _, _) in enumerate(pairs)]
    test_seqs = [SC.to_classifier(X[pos[ib]], M[pos[ib]]) for _, _, ib, _ in pairs]
    test_y = np.arange(n)

    out = L.ROOT / f"small_slovo_test_v2{'_clean' if L.CLEAN else ''}_s{a.seed}.json"
    results = json.load(open(out))["results"] if out.exists() else {}     # rows not re-run are kept
    run = lambda r: r in a.rows
    half = a.per_sign // 2

    if run("1"):
        results["1_signerA_only"] = train_and_test(A * a.per_sign, test_seqs, test_y, n, a, dev,
                                                   "#1 signer A only")
    if run("2") or run("3"):
        cvae, _ = L.load_cvae(L.ROOT / a.cvae, dev)
        torch.manual_seed(a.seed)
        V = []
        for c, (_, ia, _, _) in enumerate(pairs):
            x = torch.from_numpy(X[pos[ia]].reshape(L.SEQ_LEN, L.FEAT)).to(dev)
            mx = torch.from_numpy(M[pos[ia]]).to(dev)
            d = cvae.sample_delta(x, mx, n=a.variants, temperature=a.temperature)
            v = (x[None] + d).cpu().numpy().reshape(a.variants, L.SEQ_LEN, L.N_PTS, 3)
            V += [dict(seq=SC.to_classifier(vk, M[pos[ia]]), y=c, real=False) for vk in v]
        del cvae
        print(f"generated {len(V)} VAE variants ({a.variants} per signer-A clip, temperature {a.temperature})")
        if run("2"):
            results["2_signerA_plus_vae"] = train_and_test(A * half + V * max(1, round(half / a.variants)),
                                                           test_seqs, test_y, n, a, dev, "#2 signer A + VAE variants")
        if run("3"):
            results["3_vae_only"] = train_and_test(V * max(1, round(a.per_sign / a.variants)), test_seqs, test_y,
                                                   n, a, dev, "#3 VAE variants only")
    for row, k in (("4", 1), ("5", a.extra_signers)):     # real other signers, same samples per sign per epoch
        if run(row):
            Rl = A + [item(e, c) for c, (_, _, _, ex) in enumerate(pairs) for e in ex[:k]]
            results[f"{row}_signerA_plus_{k}_real"] = train_and_test(
                Rl * max(1, round(a.per_sign / (1 + k))), test_seqs, test_y, n, a, dev,
                f"#{row} signer A + {k} real signer{'s' if k > 1 else ''}")
    if run("6") or run("7"):
        import cvae_rhythm as RV
        rv, _ = RV.load(L.ROOT / a.rhythm_cvae, dev)
        torch.manual_seed(a.seed)
        W = []
        for c, (_, ia, _, _) in enumerate(pairs):
            x = torch.from_numpy(X[pos[ia]].reshape(L.SEQ_LEN, L.FEAT)).to(dev)
            mx = torch.from_numpy(M[pos[ia]]).to(dev)
            v, mv, _ = rv.sample(x, mx, n=a.variants, temperature=a.temperature)
            v = v.cpu().numpy().reshape(a.variants, L.SEQ_LEN, L.N_PTS, 3)
            mv = mv.cpu().numpy()
            W += [dict(seq=SC.to_classifier(vk, mk), y=c, real=False) for vk, mk in zip(v, mv)]
        del rv
        print(f"generated {len(W)} rhythm-VAE variants ({a.variants} per signer-A clip)")
        if run("6"):
            results["6_signerA_plus_rhythm_vae"] = train_and_test(
                A * half + W * max(1, round(half / a.variants)), test_seqs, test_y, n, a, dev,
                "#6 signer A + rhythm-VAE variants")
        if run("7"):
            results["7_rhythm_vae_only"] = train_and_test(W * max(1, round(a.per_sign / a.variants)), test_seqs,
                                                          test_y, n, a, dev, "#7 rhythm-VAE variants only")
    if run("8") or run("9"):
        from variant_gen import Generator
        gen, g_rng = Generator(a.gen_method, dev, a.temperature), np.random.default_rng(a.seed + 1)
        torch.manual_seed(a.seed)
        G = []
        for c, (_, ia, _, _) in enumerate(pairs):
            v, mv = gen.sample(X[pos[ia]], M[pos[ia]], a.variants, g_rng)
            G += [dict(seq=SC.to_classifier(vk, mk), y=c, real=False) for vk, mk in zip(v, mv)]
        gen.close()
        print(f"generated {len(G)} '{a.gen_method}' variants ({a.variants} per signer-A clip)")
        if run("8"):
            results[f"8_signerA_plus_{a.gen_method}"] = train_and_test(
                A * half + G * max(1, round(half / a.variants)), test_seqs, test_y, n, a, dev,
                f"#8 signer A + {a.gen_method}")
        if run("9"):
            results[f"9_{a.gen_method}_only"] = train_and_test(
                G * max(1, round(a.per_sign / a.variants)), test_seqs, test_y, n, a, dev, f"#9 {a.gen_method} only")
    if dev == "cuda":
        torch.cuda.empty_cache()
    json.dump(dict(args=vars(a), n_signs=n, results=results), open(out, "w"), indent=1)
    print(f"\nchance level: {1 / n:.3f} | total {time.time() - t_start:.0f}s | saved {out}")

if __name__ == "__main__":
    main()
