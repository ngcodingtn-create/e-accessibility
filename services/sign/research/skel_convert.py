"""Convert between the cVAE skeleton format and the tounes_sign_ai classifier format.

cVAE:        (T, 59, 3)  [pose 0-16 | left hand 21 | right hand 21], 0 + mask for missing
classifier:  (T, 147, 2) [pose 9 (ids 0,11-16,23,24) | left hand | right hand | face 96], NaN for missing
Both use shoulder-width units centred on the shoulder midpoint, y down, signer's left = MediaPipe left.
"""
import sys
from pathlib import Path

import numpy as np

import cvae_lib as L

sys.path.insert(0, str(Path(__file__).resolve().parent / "tounes_sign_ai"))
from tsl import features as F  # noqa: E402

POSE_MAP = [0, 11, 12, 13, 14, 15, 16]      # classifier pose slots 0-6 <- cVAE pose ids; slots 7-8 (hips) absent


def to_classifier(kp, valid):
    """cVAE (T,59,3) + valid (T,3) -> classifier (T,147,2) with NaN (no hips, no face)."""
    T = len(kp)
    out = np.full((T, F.N_POINTS, 2), np.nan, np.float32)
    out[:, :len(POSE_MAP)] = kp[:, POSE_MAP, :2]
    lh, rh = kp[:, L.L_HAND, :2].copy(), kp[:, L.R_HAND, :2].copy()
    lh[~valid[:, 1]] = np.nan
    rh[~valid[:, 2]] = np.nan
    out[:, F.SL_LH], out[:, F.SL_RH] = lh, rh
    return out


def delta_to_classifier(delta):
    """cVAE displacement (T,59,3) -> classifier displacement (T,147,2) for every classifier point."""
    T = len(delta)
    d = np.zeros((T, F.N_POINTS, 2), np.float32)
    d[:, :len(POSE_MAP)] = delta[:, POSE_MAP, :2]
    d[:, 7:9] = delta[:, [11, 12], :2].mean(1, keepdims=True)    # hips follow the shoulders
    d[:, F.SL_LH] = delta[:, L.L_HAND, :2]
    d[:, F.SL_RH] = delta[:, L.R_HAND, :2]
    d[:, F.SL_FACE] = delta[:, None, 0, :2]                      # face follows the nose
    return d


def resample_time(arr, u):
    """arr (64, ...) sampled at fractional frame positions u (clipped to the edges)."""
    u = np.clip(u, 0, len(arr) - 1)
    i0 = np.floor(u).astype(int)
    i1 = np.minimum(i0 + 1, len(arr) - 1)
    w = (u - i0).reshape(-1, *([1] * (arr.ndim - 1)))
    return (1 - w) * arr[i0] + w * arr[i1]
