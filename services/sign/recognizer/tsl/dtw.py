"""Baseline sans entraînement : plus proche voisin avec DTW (Dynamic Time Warping).
Utile avec 1 exemple par signe : sert de score de référence à battre par le GRU."""
import numpy as np

from .features import build_features, resample

GROUPS = ("pose", "hands", "shape")


def seq_features(seq, T=32):
    return build_features(resample(seq, T), GROUPS)


def dtw_distance(a, b, band=8):
    n, m = len(a), len(b)
    cost = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            D[i, j] = cost[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[n, m] / (n + m)


class DTWClassifier:
    def __init__(self, items, T=32):
        self.T = T
        self.refs = [(seq_features(it["seq"], T), it["y"]) for it in items]

    def scores(self, seq, n_classes):
        f = seq_features(seq, self.T)
        best = np.full(n_classes, np.inf)
        for r, y in self.refs:
            best[y] = min(best[y], dtw_distance(f, r))
        return best                      # distance minimale par classe (plus petit = meilleur)
