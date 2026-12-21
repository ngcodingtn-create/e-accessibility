"""Skeleton cVAE v2: shared code for train_cvae.py, proxy_eval.py and augment_tunsl.py.

Changes from sign_skeleton_cvae.ipynb (v1):
  * fill_gaps: pose gaps of any length are interpolated (v1 marked long pose gaps valid but left zeros)
  * load_normalized also returns the time window it covers (to map δ back onto other skeleton formats)
  * DTW is batched on the GPU and computed ONCE for every pair (v1: pure-Python DTW inside every batch)
  * DTW cost uses arms + hands only where both hands are visible (v1 matched missing hands = zeros)
  * aligned target averages only VISIBLE frames, mask = any visible (v1 averaged zeros in, mask = OR)
  * encoder sees y - x and both masks, decoder sees x's mask; stronger free bits, lower β (z was ~unused)
"""
from pathlib import Path

import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
SKEL_DIR = ROOT / "skeletons"
DATA_DIR = ROOT / "datasets"
TRAIN_DATASETS = ["asl_citizen", "slovo", "include"]
TARGET_DATASET = "tunsl_soosl"

N_POSE, N_HAND = 17, 21
N_PTS = N_POSE + 2 * N_HAND
L_HAND = slice(N_POSE, N_POSE + N_HAND)
R_HAND = slice(N_POSE + N_HAND, N_PTS)
L_WRIST, R_WRIST, L_SHOULDER, R_SHOULDER = 15, 16, 11, 12
FEAT = N_PTS * 3
TARGET_FPS, SEQ_LEN, MAX_GAP = 25, 64, 10


# ------------------------------------------------------------------ normalization
def _interp_part(kp, valid_col, sl, max_gap):
    idx = np.flatnonzero(valid_col)
    out_valid = valid_col.copy()
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a and (max_gap is None or b - a <= max_gap + 1):
            w = np.linspace(0, 1, b - a + 1)[1:-1, None, None]
            kp[a + 1:b, sl] = (1 - w) * kp[a, sl] + w * kp[b, sl]
            out_valid[a + 1:b] = True
    return out_valid


def fill_gaps(kp, present):
    kp = kp.copy()
    valid = present.copy()
    idx = np.flatnonzero(present[:, 0])
    if len(idx):                       # pose: every gap interpolated, edges held -> really valid everywhere
        _interp_part(kp, present[:, 0], slice(0, N_POSE), None)
        kp[:idx[0], :N_POSE] = kp[idx[0], :N_POSE]
        kp[idx[-1] + 1:, :N_POSE] = kp[idx[-1], :N_POSE]
        valid[:, 0] = True
    for sl, i in ((L_HAND, 1), (R_HAND, 2)):
        if present[:, i].any():
            valid[:, i] = _interp_part(kp, present[:, i], sl, MAX_GAP)
    return kp, valid


def body_normalize(kp, valid):
    sh_l, sh_r = kp[:, L_SHOULDER], kp[:, R_SHOULDER]
    center = np.median((sh_l + sh_r) / 2, axis=0)
    scale = np.median(np.linalg.norm((sh_l - sh_r)[:, :2], axis=1)) + 1e-6
    out = (kp - center) / scale
    out[~valid[:, 1], L_HAND] = 0
    out[~valid[:, 2], R_HAND] = 0
    return out.astype(np.float32)


def trim_idle(kp, valid, margin=3):
    idx = np.flatnonzero(valid[:, 1] | valid[:, 2])
    if len(idx) == 0:
        return kp, valid, (0, len(kp))
    a, b = max(idx[0] - margin, 0), min(idx[-1] + margin + 1, len(kp))
    return kp[a:b], valid[a:b], (a, b)


def resample(kp, valid, n):
    T = len(kp)
    src = np.linspace(0, T - 1, n)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (src - i0)[:, None, None]
    return ((1 - w) * kp[i0] + w * kp[i1]).astype(np.float32), valid[i0] & valid[i1]


def load_normalized(npz_path, seq_len=SEQ_LEN):
    """-> kp (seq_len, 59, 3), valid (seq_len, 3), window (t_start, t_end) in seconds, or None."""
    d = np.load(npz_path)
    kp, present, fps = d["kp"], d["present"], float(d["fps"])
    if len(kp) < 2 or not present[:, 0].any():
        return None
    kp, valid = fill_gaps(kp, present)
    kp, valid, (a, b) = trim_idle(kp, valid)
    if len(kp) < 2:
        return None
    kp = body_normalize(kp, valid)
    n_target = max(int(round(len(kp) * TARGET_FPS / fps)), 2)
    kp, valid = resample(kp, valid, n_target)
    kp, valid = resample(kp, valid, seq_len)
    return kp, valid, (a / fps, (b - 1) / fps)


def skel_path(dataset, video_path):
    return SKEL_DIR / dataset / (Path(video_path).stem + ".npz")


def build_normalized(out_npz=ROOT / "normalized_v2.npz", out_csv=ROOT / "normalized_v2_meta.csv",
                     min_hand_ratio=0.5):
    meta = pd.read_csv(DATA_DIR / "metadata.csv", dtype=str, keep_default_na=False)
    meta = meta[meta.dataset.isin(TRAIN_DATASETS + [TARGET_DATASET])].reset_index(drop=True)
    meta["key"] = meta["dataset"] + "/" + meta["sign"]
    X, M, W, keep = [], [], [], []
    for i, r in enumerate(meta.itertuples()):
        p = skel_path(r.dataset, r.path)
        if not p.exists():
            continue
        out = load_normalized(p)
        if out is None:
            continue
        kp, valid, win = out
        if (valid[:, 1] | valid[:, 2]).mean() < min_hand_ratio:
            continue
        X.append(kp); M.append(valid); W.append(win); keep.append(i)
    data = meta.iloc[keep].reset_index(drop=True)
    data["t_start"] = [w[0] for w in W]
    data["t_end"] = [w[1] for w in W]
    X, M = np.stack(X), np.stack(M)
    np.savez_compressed(out_npz, X=X, M=M)
    data.to_csv(out_csv, index=False)
    return X, M, data


CLEAN = os.environ.get("LST_CLEAN") == "1"          # use tracking-failure-repaired clips (clip_quality.py)


def load_built(npz=None, csv=ROOT / "normalized_v2_meta.csv"):
    npz = npz or ROOT / ("normalized_v2_clean.npz" if CLEAN else "normalized_v2.npz")
    d = np.load(npz)
    return d["X"], d["M"], pd.read_csv(csv, dtype={"signer": str, "sign": str, "video_id": str},
                                       keep_default_na=False)


# ------------------------------------------------------------------ pairs + batched DTW
def make_pairs(data, datasets):
    """All ordered (a, b): same key, different signer ('unknown' signer: just a different video)."""
    signers = data["signer"].to_numpy()
    sub = data[data.dataset.isin(datasets)]
    pairs, keys = [], []
    for k, idx in sub.groupby("key").indices.items():
        idx = sub.index[idx]
        for a in idx:
            for b in idx:
                if a != b and (signers[a] != signers[b] or signers[a] == "unknown"):
                    pairs.append((a, b)); keys.append(k)
    return np.array(pairs, dtype=np.int64).reshape(-1, 2), np.array(keys)


HAND_MISMATCH = 0.5   # DTW cost when a hand is visible in one frame and not the other


def _dtw_cost(xa, ma, xb, mb):
    # xa, xb: (B, T, 59, 3) ; ma, mb: (B, T, 3) bool -> cost (B, T, T)
    arm = lambda x: x[:, :, 11:17, :2]
    c = (arm(xa)[:, :, None] - arm(xb)[:, None]).norm(dim=-1).mean(-1)
    for sl, i in ((L_HAND, 1), (R_HAND, 2)):
        d = (xa[:, :, sl, :2][:, :, None] - xb[:, :, sl, :2][:, None]).norm(dim=-1).mean(-1)
        va, vb = ma[:, :, None, i], mb[:, None, :, i]
        c = c + torch.where(va & vb, d, torch.zeros_like(d)) + HAND_MISMATCH * (va ^ vb).float()
    return c


def dtw_bounds(X, M, pairs, device, chunk=512):
    """For each pair (a, b) and each frame i of a: the range [lo, hi] of b-frames DTW matches to it."""
    T = X.shape[1]
    los, his = [], []
    Xt, Mt = torch.from_numpy(X), torch.from_numpy(M)
    for s in range(0, len(pairs), chunk):
        p = pairs[s:s + chunk]
        xa, xb = Xt[p[:, 0]].to(device), Xt[p[:, 1]].to(device)
        ma, mb = Mt[p[:, 0]].to(device), Mt[p[:, 1]].to(device)
        cost = _dtw_cost(xa, ma, xb, mb)
        B = len(p)
        acc = torch.full((B, T + 1, T + 1), float("inf"), device=device)
        acc[:, 0, 0] = 0
        for d in range(2, 2 * T + 1):                  # anti-diagonals i + j = d (1-based)
            i = torch.arange(max(1, d - T), min(T, d - 1) + 1, device=device)
            j = d - i
            best = torch.minimum(torch.minimum(acc[:, i - 1, j], acc[:, i, j - 1]), acc[:, i - 1, j - 1])
            acc[:, i, j] = cost[:, i - 1, j - 1] + best
        acc = acc.cpu().numpy()
        lo = np.full((B, T), T, np.int64)
        hi = np.full((B, T), -1, np.int64)
        for n in range(B):                             # backtrack (≤ 2T steps per pair)
            i = j = T
            a = acc[n]
            while i > 0 and j > 0:
                lo[n, i - 1] = min(lo[n, i - 1], j - 1)
                hi[n, i - 1] = max(hi[n, i - 1], j - 1)
                step = np.argmin((a[i - 1, j - 1], a[i - 1, j], a[i, j - 1]))
                if step == 0:
                    i, j = i - 1, j - 1
                elif step == 1:
                    i -= 1
                else:
                    j -= 1
        los.append(lo); his.append(hi)
    return np.concatenate(los), np.concatenate(his)


def coord_mask(m):
    """(B, T, 3) part mask -> (B, T, FEAT) float per-coordinate mask."""
    m = m.float()
    parts = torch.cat([m[..., :1].expand(*m.shape[:2], N_POSE),
                       m[..., 1:2].expand(*m.shape[:2], N_HAND),
                       m[..., 2:3].expand(*m.shape[:2], N_HAND)], -1)
    return parts.repeat_interleave(3, -1)


def aligned_targets(Xf, Mb, b, lo, hi):
    """Warp y = Xf[b] onto x's timeline: frame i = mean of VISIBLE y-frames lo[i]..hi[i] (per body part)."""
    y = Xf[b]                                       # (B, T, F)
    m = Mb[b].float()                               # (B, T, 3)
    mf = coord_mask(m)
    pad = lambda t: torch.cat([torch.zeros_like(t[:, :1]), t], 1).cumsum(1)
    cy, cmf, cm = pad(y * mf), pad(mf), pad(m)
    g = lambda c, idx: c.gather(1, idx[..., None].expand(-1, -1, c.shape[-1]))
    s = g(cy, hi + 1) - g(cy, lo)
    n = g(cmf, hi + 1) - g(cmf, lo)
    npart = g(cm, hi + 1) - g(cm, lo)
    return s / n.clamp(min=1), npart > 0


# ------------------------------------------------------------------ model
class Encoder(nn.Module):
    def __init__(self, hidden=256, z_dim=32):
        super().__init__()
        self.rnn = nn.GRU(3 * FEAT + 6, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.mu = nn.Linear(2 * hidden, z_dim)
        self.logvar = nn.Linear(2 * hidden, z_dim)

    def forward(self, x, mx, y, my):
        diff = (y - x) * coord_mask(my) * coord_mask(mx)
        h, _ = self.rnn(torch.cat([x, y, diff, mx.float(), my.float()], -1))
        h = h.mean(1)
        return self.mu(h), self.logvar(h).clamp(-8, 8)


class Decoder(nn.Module):
    def __init__(self, hidden=256, z_dim=32):
        super().__init__()
        self.z_proj = nn.Linear(z_dim, 64)
        self.rnn = nn.GRU(FEAT + 3 + 64, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.out = nn.Linear(2 * hidden, FEAT)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, mx, z):
        zt = self.z_proj(z)[:, None].expand(-1, x.shape[1], -1)
        h, _ = self.rnn(torch.cat([x, mx.float(), zt], -1))
        return self.out(h)


class SkeletonCVAE(nn.Module):
    def __init__(self, hidden=256, z_dim=32):
        super().__init__()
        self.z_dim = z_dim
        self.enc = Encoder(hidden, z_dim)
        self.dec = Decoder(hidden, z_dim)

    def forward(self, x, mx, y, my):
        mu, logvar = self.enc(x, mx, y, my)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        delta = self.dec(x, mx, z)
        return x + delta, delta, mu, logvar

    @torch.no_grad()
    def sample_delta(self, x, mx, n=10, temperature=1.0):
        """x: (T, FEAT), mx: (T, 3) -> δ (n, T, FEAT)"""
        xs, ms = x[None].expand(n, -1, -1), mx[None].expand(n, -1, -1)
        z = torch.randn(n, self.z_dim, device=x.device) * temperature
        return self.dec(xs, ms, z)


def delta_weights(device):
    finger = [i for s in (N_POSE, N_POSE + N_HAND) for i in range(s + 1, s + N_HAND)]
    w = torch.ones(N_PTS)
    w[finger] = 4.0
    w[[N_POSE, N_POSE + N_HAND]] = 2.0
    return w.repeat_interleave(3).to(device)


def cvae_loss(y_hat, y, delta, mu, logvar, my, beta, lam_delta, free_bits, dw):
    mask = coord_mask(my)
    recon = ((y_hat - y) ** 2 * mask).sum() / mask.sum().clamp(min=1)
    kl_dim = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).mean(0)
    kl = torch.clamp(kl_dim, min=free_bits).sum()
    dpen = ((delta ** 2) * dw).mean()
    return recon + beta * kl + lam_delta * dpen, dict(recon=recon.item(), kl=kl_dim.sum().item(), delta=dpen.item())


def load_cvae(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = SkeletonCVAE(ck["hidden"], ck["z_dim"]).to(device)
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck
