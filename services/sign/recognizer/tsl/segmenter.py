"""Détection du début / de la fin d'un signe.

Même règle d'activité (`frame_active`) utilisée :
  - hors-ligne pour découper les vidéos d'entraînement (trim_bounds),
  - en temps réel dans `Segmenter` -> le modèle voit les mêmes segments dans les deux cas.
"""
from collections import deque

import numpy as np

from . import config as C
from .features import IDX_L_WR, IDX_R_WR, SL_LH, SL_RH


def _hand_wrists(norm):
    """Poignets issus des modèles de main (pour tester 'main levée')."""
    out = []
    for sl, pose_idx in ((SL_LH, IDX_L_WR), (SL_RH, IDX_R_WR)):
        w = norm[sl.start]
        if np.isnan(w[0]):
            w = norm[pose_idx]
        out.append(None if np.isnan(w[0]) else w)
    return out


def frame_active(norm, prev):
    """True si une main est levée OU bouge. `norm` = image normalisée (P,2) ou None."""
    if norm is None:
        return False
    # 1) main levée (y croît vers le bas ; 0 = niveau des épaules)
    if any(w is not None and w[1] < C.Y_RAISED for w in _hand_wrists(norm)):
        return True
    # 2) poignet en mouvement (on utilise les poignets de la pose : source stable d'une image à l'autre)
    if prev is not None:
        for i in (IDX_L_WR, IDX_R_WR):
            a, b = norm[i], prev[i]
            if not (np.isnan(a[0]) or np.isnan(b[0])) and np.linalg.norm(a - b) > C.V_MOVE:
                return True
    return False


def activity_mask(norm_seq):
    prev, m = None, np.zeros(len(norm_seq), bool)
    for i, f in enumerate(norm_seq):
        m[i] = frame_active(f, prev)
        prev = f
    return m


def trim_bounds(mask, pad=None, gap=None, min_run=None):
    """(début, fin, trouvé) : du premier au dernier geste actif, avec marge. Sinon toute la vidéo."""
    pad = C.PAD if pad is None else pad
    gap = C.GAP_CLOSE if gap is None else gap
    min_run = C.MIN_RUN if min_run is None else min_run
    n = len(mask)
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return 0, n, False
    runs, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p - 1 > gap:
            runs.append((s, p))
            s = i
        p = i
    runs.append((s, p))
    runs = [r for r in runs if r[1] - r[0] + 1 >= min_run]
    if not runs:
        return 0, n, False
    return max(runs[0][0] - pad, 0), min(runs[-1][1] + pad + 1, n), True


class Segmenter:
    """Machine à états : REPOS -> SIGNE -> (segment complet) -> REPOS.

    Au repos on garde les `pre` dernières images ; quand le geste est détecté, ces images sont
    recopiées dans le segment -> le début du signe n'est pas perdu."""

    def __init__(self, pre=None, start_confirm=None, end_wait=None, min_len=None, max_len=None):
        self.pre_n = C.PRE if pre is None else pre
        self.start_confirm = C.START_CONFIRM if start_confirm is None else start_confirm
        self.end_wait = C.END_WAIT if end_wait is None else end_wait
        self.min_len = C.MIN_LEN if min_len is None else min_len
        self.max_len = C.MAX_LEN if max_len is None else max_len
        self.reset()

    def reset(self):
        self.pre = deque(maxlen=self.pre_n + self.start_confirm)
        self.seg, self.in_sign, self.run, self.rest = [], False, 0, 0

    def push(self, frame, active):
        """Ajoute une image. Renvoie la liste d'images du signe quand il se termine, sinon None."""
        if not self.in_sign:
            self.pre.append(frame)
            self.run = self.run + 1 if active else 0
            if self.run >= self.start_confirm:
                self.in_sign, self.seg, self.rest = True, list(self.pre), 0
            return None
        self.seg.append(frame)
        self.rest = 0 if active else self.rest + 1
        if self.rest >= self.end_wait or len(self.seg) >= self.max_len:
            seg = self.seg[:-self.rest] if self.rest else self.seg      # on retire les images de repos
            self.reset()
            if len(seg) >= self.min_len:
                return seg
        return None
