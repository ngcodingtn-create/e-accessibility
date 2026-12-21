"""Data augmentation sur les keypoints normalisés (séquence COMPLÈTE conservée).

Chaque appel renvoie une variante plausible du même signe : (T, P, 2) avec NaN.
Rien n'est supprimé au milieu du geste (seulement 1-3 images de détection perdue, puis re-comblées).
"""
import numpy as np

from . import config as C
from .features import IDX_L_SH, IDX_R_SH, N_POINTS, SL_LH, SL_RH, fill_gaps, sample_at


def time_positions(t_in, t_out, rng, strength):
    """Positions d'échantillonnage à vitesse variable (signe plus rapide ici, plus lent là)."""
    k = 5
    mult = rng.uniform(1 - strength, 1 + strength, size=k)
    speeds = np.interp(np.linspace(0, 1, t_out - 1), np.linspace(0, 1, k), mult)
    pos = np.concatenate([[0.0], np.cumsum(speeds)])
    return pos / pos[-1] * (t_in - 1)


def augment(seq, T, rng, a=None):
    a = a or C.AUG
    n = len(seq)
    # 1) recadrage temporel léger (début / fin un peu différents)
    if n > 8:
        c0 = int(rng.uniform(0, a["crop"]) * n)
        c1 = int(rng.uniform(0, a["crop"]) * n)
        seq = seq[c0:n - c1]
    # 2) vitesse variable + rééchantillonnage à T images
    x = sample_at(seq, time_positions(len(seq), T, rng, a["warp"]))
    # 3) rotation / cisaillement 2D (caméra penchée, signeur incliné), appliqués à tous les points
    th = np.deg2rad(rng.uniform(-a["rot"], a["rot"]))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    Sh = np.array([[1.0, rng.uniform(-a["shear"], a["shear"])], [0.0, 1.0]])
    x = x @ (R @ Sh).T + rng.uniform(-a["shift"], a["shift"], size=2)
    # 4) longueur des bras / amplitude du geste (sauf épaules, qui restent à ±0.5 par construction)
    reach = rng.uniform(1 - a["reach"], 1 + a["reach"]) * np.array([1.0, rng.uniform(1 - a["aniso"], 1 + a["aniso"])])
    mask = np.ones(N_POINTS, bool)
    mask[[IDX_L_SH, IDX_R_SH]] = False
    x[:, mask] *= reach
    # 5) taille des mains (autour du poignet)
    for sl in (SL_LH, SL_RH):
        f = rng.uniform(1 - a["hand_scale"], 1 + a["hand_scale"])
        h = x[:, sl]
        x[:, sl] = h[:, :1] + (h - h[:, :1]) * f
    # 6) bruit de détection
    x = x + rng.normal(0, a["noise"], x.shape)
    # 7) courte perte de détection d'une main (puis comblée comme en temps réel)
    for sl in (SL_LH, SL_RH):
        if rng.random() < a["dropout_p"]:
            L = int(rng.integers(1, a["dropout_len"] + 1))
            s = int(rng.integers(0, max(T - L, 1)))
            x[s:s + L, sl] = np.nan
    return fill_gaps(x.astype(np.float32), max_gap=a["dropout_len"])
