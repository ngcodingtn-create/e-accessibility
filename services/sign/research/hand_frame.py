"""Hand-local coordinates, so a hand-shape difference can be moved from one person's hand to another's.

Per hand and frame:  origin = wrist (point 0)
                     u = wrist -> middle-finger knuckle (point 9), normalised   (along the palm)
                     v = index knuckle (5) - pinky knuckle (17), made orthogonal to u   (across the palm)
                     w = u x v                                                    (palm normal)
                     scale = |wrist -> point 9|                                   (hand size)
local(p) = R^T (p - origin) / scale     for the 20 non-wrist points.
A donor's hand-shape difference is averaged in THEIR local frame, then rebuilt in signer A's frame frame-by-frame:
    delta_global(t) = scale_A(t) * R_A(t) @ offset_local
so fingers keep a hand-like geometry whatever the orientation of either hand. Works on torch tensors.
"""
import torch
import torch.nn.functional as F

import cvae_lib as L

HANDS = ((1, L.L_HAND), (2, L.R_HAND))


def _frame(h):
    """h (...,21,3) -> origin (...,1,3), R (...,3,3) columns u,v,w, scale (...,1,1)."""
    o = h[..., :1, :]
    u = F.normalize(h[..., 9, :] - h[..., 0, :], dim=-1, eps=1e-6)
    t = h[..., 5, :] - h[..., 17, :]
    v = F.normalize(t - (t * u).sum(-1, keepdim=True) * u, dim=-1, eps=1e-6)
    w = torch.cross(u, v, dim=-1)
    R = torch.stack([u, v, w], -1)
    scale = (h[..., 9, :] - h[..., 0, :]).norm(dim=-1).clamp(min=1e-3)[..., None, None]
    return o, R, scale


def to_local(x):
    """x (B,T,FEAT) -> (B,T,2,20,3) local hand shapes."""
    x = x.reshape(*x.shape[:2], L.N_PTS, 3)
    out = []
    for _, sl in HANDS:
        h = x[:, :, sl]
        o, R, s = _frame(h)
        out.append(((h[:, :, 1:] - o) @ R) / s)                 # row-vector form of R^T (p - o)
    return torch.stack(out, 2)


def pair_offset(x, mx, y, my):
    """mean local hand-shape difference y - x over frames where both see the hand -> (B,2,20,3)."""
    lx, ly = to_local(x), to_local(y)
    both = torch.stack([mx[..., i] & my[..., i] for i, _ in HANDS], 2).float()[..., None, None]   # (B,T,2,1,1)
    return ((ly - lx) * both).sum(1) / both.sum(1).clamp(min=1)


def local_delta(x, off):
    """rebuild a local offset (B,2,20,3) in x's own hand frames -> global delta (B,T,FEAT)."""
    xr = x.reshape(*x.shape[:2], L.N_PTS, 3)
    d = torch.zeros_like(xr)
    for k, (_, sl) in enumerate(HANDS):
        _, R, s = _frame(xr[:, :, sl])
        d[:, :, sl.start + 1:sl.stop] = (off[:, None, k] @ R.transpose(-1, -2)) * s
    return d.reshape(x.shape)
