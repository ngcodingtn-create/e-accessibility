"""Test de bon fonctionnement SANS tes vidéos ni caméra (données synthétiques).

    python smoke_test.py

Vérifie : lecture des labels, features, augmentation, 3 architectures, entraînement, DTW, segmenteur.
"""
import numpy as np
import torch

from tsl import config as C
from tsl.augment import augment
from tsl.dataset import SignDataset, feature_stats
from tsl.dtw import DTWClassifier
from tsl.features import (ALL_GROUPS, N_FACE, N_POINTS, SL_FACE, SL_LH, SL_RH, build_features, feature_dim,
                          resample)
from tsl.labels import parse_video_name
from tsl.model import SignNet
from tsl.segmenter import Segmenter, activity_mask, trim_bounds


def fake_sign(c, rng, n_frames=None):
    """Signe synthétique : trajectoire de la main droite propre à la classe c."""
    r = np.random.default_rng(1000 + c)
    freq, ph, amp = r.uniform(0.8, 2.5, 2), r.uniform(0, 6, 2), r.uniform(0.3, 0.8, 2)
    shape = r.normal(0, 0.15, (21, 2)) + np.arange(21)[:, None] * 0.02
    mouth = r.normal(0, 0.05, (N_FACE, 2))
    n = n_frames or int(rng.integers(40, 60))
    t = np.linspace(0, 1, n)
    x = np.full((n, N_POINTS, 2), np.nan, np.float32)
    pose = np.array([[0, -0.8], [-0.5, 0], [0.5, 0], [-0.7, 0.9], [0.7, 0.9], [-0.6, 1.5], [0.6, 1.5], [-0.3, 2], [0.3, 2]])
    x[:, :9] = pose
    wrist = np.stack([0.4 + amp[0] * np.sin(2 * np.pi * freq[0] * t + ph[0]),
                      0.6 + amp[1] * np.sin(2 * np.pi * freq[1] * t + ph[1])], 1)
    x[:, SL_RH] = wrist[:, None, :] + shape[None]
    x[:, SL_LH] = np.array([-0.6, 1.4]) + shape[None] * np.array([-1, 1])
    x[:, SL_FACE] = np.array([0, -0.8]) + mouth[None] + 0.2 * rng.normal(size=(1, 1, 2))
    return (x + rng.normal(0, 0.004, x.shape)).astype(np.float32)


def main():
    # 1) labels
    for name in ["0135_سِيدِي_بُوشعِيد_17304480743.mp4", "0143_شهر_(v._1)_1730426380.mp4", "1789882_سينما_0136mp4.1789"]:
        print("label :", parse_video_name(name))
    assert parse_video_name("0135_سِيدِي_بُوشعِيد_17304480743.mp4")["label"] == "سيدي بوشعيد"

    # 2) features
    rng = np.random.default_rng(0)
    s = fake_sign(0, rng)
    print("séquence", s.shape, "| features", build_features(resample(s, 32)).shape, "| dim", feature_dim())
    for g in [ALL_GROUPS, ("pose", "hands", "shape"), ("pose", "hands", "face", "vel")]:
        assert build_features(resample(s, 32), g).shape == (32, feature_dim(g))
    a = augment(s, 32, rng)
    assert a.shape == (32, N_POINTS, 2) and np.isfinite(build_features(a)).all()

    # 3) entraînement rapide : 3 architectures, 12 classes, 1 seule vidéo par classe (comme SooSL)
    K = 12
    items = [dict(seq=fake_sign(c, rng), y=c, label=str(c)) for c in range(K)]
    test = [dict(seq=fake_sign(c, np.random.default_rng(99 + c)), y=c) for c in range(K) for _ in range(2)]
    for arch in ["gru", "lstm", "transformer"]:
        torch.manual_seed(0)
        m = SignNet(feature_dim(), K, arch, 64, 2, 0.3, 32)
        m.mu.copy_(feature_stats(items, 32, ALL_GROUPS, 4)[0])
        m.sd.copy_(feature_stats(items, 32, ALL_GROUPS, 4)[1])
        opt = torch.optim.AdamW(m.parameters(), 3e-3)
        ld = torch.utils.data.DataLoader(SignDataset(items, 32, ALL_GROUPS, True, 16), batch_size=32, shuffle=True)
        for ep in range(6):
            m.train()
            for x, y in ld:
                opt.zero_grad()
                torch.nn.functional.cross_entropy(m(x), y).backward()
                opt.step()
        m.eval()
        x, y = next(iter(torch.utils.data.DataLoader(SignDataset(test, 32, ALL_GROUPS, False), batch_size=100)))
        acc = (m(x).argmax(1) == y).float().mean().item()
        print(f"{arch:12s} précision sur clips synthétiques inconnus : {acc:.0%}")

    # 4) DTW
    clf = DTWClassifier(items, 32)
    ok = sum(int(np.argmin(clf.scores(t["seq"], K)) == t["y"]) for t in test)
    print(f"DTW          précision : {ok / len(test):.0%}")

    # 5) segmenteur : repos(20) - signe(30) - repos(15) - signe(25) - repos(15)
    act = [False] * 20 + [True] * 30 + [False] * 15 + [True] * 25 + [False] * 15
    seg, out = Segmenter(), []
    for i, a_ in enumerate(act):
        r = seg.push(i, a_)
        if r is not None:
            out.append((r[0], r[-1], len(r)))
    print("segments détectés (début, fin, longueur) :", out)
    assert len(out) == 2 and out[0][0] <= 20 and out[0][1] >= 49
    print("trim_bounds :", trim_bounds(np.array(act)))
    print("\nTOUT EST OK")


if __name__ == "__main__":
    main()
