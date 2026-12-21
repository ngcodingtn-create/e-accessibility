"""Keypoints MediaPipe -> séquences normalisées -> vecteurs de features.

Format d'une séquence : tableau (T, P, 2) float32, NaN = point non détecté.
Les P points sont rangés ainsi :  [pose(9) | main gauche(21) | main droite(21) | visage(N_FACE)]
"""
import numpy as np

from . import config as C

# ---------------------------------------------------------------- points choisis
POSE_IDS = [0, 11, 12, 13, 14, 15, 16, 23, 24]   # nez, épaules, coudes, poignets, hanches
N_POSE = len(POSE_IDS)
IDX_L_SH, IDX_R_SH = 1, 2                         # épaules dans le sous-ensemble pose
IDX_L_WR, IDX_R_WR = 5, 6                         # poignets dans le sous-ensemble pose

_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 185, 40,
         39, 37, 0, 267, 269, 270, 409, 415, 310, 311, 312, 13, 82, 81, 42, 183, 78]
_L_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]
_R_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
_L_BROW = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
_R_BROW = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
_ANCHORS = [10, 152, 234, 454]                    # front, menton, côtés du visage (échelle / orientation)
FACE_IDS = sorted(set(_LIPS + _L_EYE + _R_EYE + _L_BROW + _R_BROW + _ANCHORS))
N_FACE = len(FACE_IDS)

SL_POSE = slice(0, N_POSE)
SL_LH = slice(N_POSE, N_POSE + 21)
SL_RH = slice(N_POSE + 21, N_POSE + 42)
SL_FACE = slice(N_POSE + 42, N_POSE + 42 + N_FACE)
N_POINTS = N_POSE + 42 + N_FACE

ALL_GROUPS = ("pose", "hands", "shape", "face", "vel")


# ---------------------------------------------------------------- MediaPipe (image -> points)
def _lm(lms, ids, w, h, min_vis=None):
    out = np.full((len(ids), 2), np.nan, np.float32)
    if lms is None:
        return out
    arr = np.array([(p.x * w, p.y * h, p.visibility) for p in lms.landmark], np.float32)[ids]
    xy = arr[:, :2].copy()
    if min_vis is not None:
        xy[arr[:, 2] < min_vis] = np.nan
    return xy


class FrameExtractor:
    """Une image BGR -> tableau (N_POINTS, 2) en pixels (NaN si non détecté)."""

    def __init__(self, complexity=1, det_conf=0.5, track_conf=0.5):
        import cv2
        import mediapipe as mp
        if not hasattr(mp, "solutions"):
            raise SystemExit("mediapipe trop récent (pas de mp.solutions). Installe :  pip install mediapipe==0.10.14")
        self.cv2 = cv2
        self.mp = mp
        self.holistic = mp.solutions.holistic.Holistic(
            static_image_mode=False, model_complexity=complexity, smooth_landmarks=True,
            min_detection_confidence=det_conf, min_tracking_confidence=track_conf)
        self.results = None

    def process(self, bgr):
        h, w = bgr.shape[:2]
        res = self.holistic.process(self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB))
        self.results = res
        out = np.full((N_POINTS, 2), np.nan, np.float32)
        out[SL_POSE] = _lm(res.pose_landmarks, POSE_IDS, w, h, min_vis=0.3)
        out[SL_LH] = _lm(res.left_hand_landmarks, list(range(21)), w, h)
        out[SL_RH] = _lm(res.right_hand_landmarks, list(range(21)), w, h)
        out[SL_FACE] = _lm(res.face_landmarks, FACE_IDS, w, h)
        return out

    def close(self):
        self.holistic.close()


# ---------------------------------------------------------------- normalisation
def interp_nan_1d(y):
    ok = ~np.isnan(y)
    if ok.all() or not ok.any():
        return y
    x = np.arange(len(y))
    return np.interp(x, x[ok], y[ok])


def normalize_sequence(raw):
    """Pixels -> unités 'largeur d'épaules', origine = milieu des épaules (par image).
    Renvoie None si les épaules ne sont presque jamais visibles."""
    raw = np.asarray(raw, np.float32)
    ls, rs = raw[:, IDX_L_SH], raw[:, IDX_R_SH]
    width = np.linalg.norm(ls - rs, axis=-1)
    ok = ~np.isnan(width)
    if ok.sum() < max(3, 0.3 * len(raw)):
        return None
    scale = float(np.median(width[ok]))
    if scale < 1e-3:
        return None
    center = (ls + rs) / 2
    center = np.stack([interp_nan_1d(center[:, 0]), interp_nan_1d(center[:, 1])], 1)
    return ((raw - center[:, None, :]) / scale).astype(np.float32)


class OnlineNormalizer:
    """Version image par image (temps réel) : centre et échelle lissés par moyenne exponentielle."""

    def __init__(self, alpha=0.3):
        self.alpha, self.c, self.s = alpha, None, None

    def __call__(self, raw):
        ls, rs = raw[IDX_L_SH], raw[IDX_R_SH]
        if not (np.isnan(ls).any() or np.isnan(rs).any()):
            c, s = (ls + rs) / 2, float(np.linalg.norm(ls - rs))
            if s > 1e-3:
                if self.c is None:
                    self.c, self.s = c, s
                else:
                    self.c = (1 - self.alpha) * self.c + self.alpha * c
                    self.s = (1 - self.alpha) * self.s + self.alpha * s
        if self.c is None:
            return None
        return ((raw - self.c) / self.s).astype(np.float32)


def fill_gaps(seq, max_gap=None):
    """Comble par interpolation les trous courts de détection des mains / du visage."""
    max_gap = C.FILL_GAP if max_gap is None else max_gap
    out = seq.copy()
    for sl in (SL_LH, SL_RH, SL_FACE):
        g = out[:, sl]                                   # vue : modifie `out`
        present = ~np.isnan(g).any(axis=(1, 2))
        n, i = len(present), 0
        while i < n:
            if present[i]:
                i += 1
                continue
            j = i
            while j < n and not present[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap:
                a, b = g[i - 1].copy(), g[j].copy()
                for k in range(i, j):
                    t = (k - (i - 1)) / (j - (i - 1))
                    g[k] = (1 - t) * a + t * b
            i = j
    return out


def sample_at(seq, pos):
    """Échantillonne la séquence à des positions fractionnaires (interpolation linéaire, NaN gérés)."""
    n = len(seq)
    pos = np.clip(np.asarray(pos, np.float64), 0, n - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (pos - lo).astype(np.float32)[:, None, None]
    a, b = seq[lo], seq[hi]
    va, vb = ~np.isnan(a), ~np.isnan(b)
    out = np.where(va & vb, (1 - w) * a + w * b, np.where(va, a, np.where(vb, b, np.nan)))
    return out.astype(np.float32)


def resample(seq, T=None):
    T = T or C.T
    return sample_at(seq, np.linspace(0, len(seq) - 1, T))


def prepare_sequence(raw):
    """Pixels bruts (T0,P,2) -> séquence normalisée sans trous courts. None si inutilisable."""
    norm = normalize_sequence(raw)
    return None if norm is None else fill_gaps(norm)


# ---------------------------------------------------------------- features
def _present(g):
    return (~np.isnan(g).any(axis=(1, 2))).astype(np.float32)


def _hand_shape(h):
    """Forme de la main : points relatifs au poignet, divisés par la taille de la paume."""
    size = np.linalg.norm(h[:, 9] - h[:, 0], axis=-1)
    rel = (h - h[:, :1]) / np.maximum(size, 1e-3)[:, None, None]
    return np.nan_to_num(rel)


def _face_local(f):
    """Visage dans son propre repère (centré, échelle = étendue du visage) : bouche, yeux, sourcils."""
    out = np.zeros_like(f)
    pres = ~np.isnan(f).any(axis=(1, 2))
    if pres.any():
        ff = f[pres]
        rel = ff - ff.mean(axis=1, keepdims=True)
        s = np.sqrt((rel ** 2).sum(-1).mean(-1))[:, None, None]
        out[pres] = rel / np.maximum(s, 1e-3)
    return out


def build_features(x, groups=ALL_GROUPS):
    """x : (T, P, 2) avec NaN  ->  (T, D) float32."""
    T = len(x)
    parts = []
    if "pose" in groups:
        parts.append(np.nan_to_num(x[:, SL_POSE]).reshape(T, -1))
    if "hands" in groups:
        parts.append(np.nan_to_num(x[:, SL_LH.start:SL_RH.stop]).reshape(T, -1))
    if "shape" in groups:
        parts.append(_hand_shape(x[:, SL_LH]).reshape(T, -1))
        parts.append(_hand_shape(x[:, SL_RH]).reshape(T, -1))
    if "face" in groups:
        parts.append(_face_local(x[:, SL_FACE]).reshape(T, -1))
    pres = [_present(x[:, SL_LH]), _present(x[:, SL_RH])]
    if "face" in groups:
        pres.append(_present(x[:, SL_FACE]))
    parts.append(np.stack(pres, 1))
    if "vel" in groups:
        k = x[:, SL_POSE.start:SL_RH.stop]
        vel = np.nan_to_num(np.diff(k, axis=0, prepend=k[:1]))     # 0 si un des 2 points manque
        parts.append(vel.reshape(T, -1))
    return np.concatenate(parts, axis=1).astype(np.float32)


def feature_dim(groups=ALL_GROUPS):
    return build_features(np.zeros((3, N_POINTS, 2), np.float32), groups).shape[1]
