"""Rhythm-aware skeleton cVAE: same spatial δ as cvae_lib (posture / reach / hand position), plus a learned
TIME WARP (where a signer speeds up, slows down or holds).

Training pairs (x = signer A, y = signer B, same sign):
  * spatial target: y aligned onto x's timeline by DTW (as before)
  * rhythm target:  the DTW frame map itself, g[j] = which x-frame y's frame j corresponds to.
    v1/v2 computed this map and threw it away; here the decoder learns to generate it.
z is split in two: z_style -> δ, z_rhythm -> time warp, so each part can be checked on its own.

Generation:  variant = (x + δ) replayed along the generated time map g  (monotone by construction).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cvae_lib as L

T = L.SEQ_LEN


def warp_targets(lo, hi, chunk=4096, smooth=5):
    """DTW bounds (x-frame i -> y-frames lo..hi) -> inverse map g (N, T): y-frame j -> x-frame (float)."""
    out = np.zeros(lo.shape, np.float32)
    I = np.arange(T, dtype=np.float32)
    J = np.arange(T)
    for s in range(0, len(lo), chunk):
        a, b = lo[s:s + chunk], hi[s:s + chunk]
        inr = (J[None, None, :] >= a[:, :, None]) & (J[None, None, :] <= b[:, :, None])   # (n, i, j)
        cnt = inr.sum(1)
        g = (inr * I[None, :, None]).sum(1) / np.maximum(cnt, 1)
        if smooth > 1:                                    # DTW paths are stair-shaped: smooth, keep monotone
            k = np.ones(smooth) / smooth
            pad = np.pad(g, ((0, 0), (smooth // 2, smooth // 2)), mode="edge")
            g = np.stack([np.convolve(r, k, mode="valid") for r in pad])
            g = np.maximum.accumulate(g, axis=1)
        g = (g - g[:, :1]) / np.maximum(g[:, -1:] - g[:, :1], 1e-3) * (T - 1)   # exact ends 0 .. T-1
        out[s:s + chunk] = g
    return out


def apply_warp(seq, mask, g):
    """Replay seq (B, T, F) / part mask (B, T, 3) at fractional frames g (B, T)."""
    g = g.clamp(0, T - 1)
    i0 = g.floor().long()
    i1 = (i0 + 1).clamp(max=T - 1)
    w = (g - i0.float())[..., None]
    take = lambda t, i: t.gather(1, i[..., None].expand(-1, -1, t.shape[-1]))
    out = (1 - w) * take(seq, i0) + w * take(seq, i1)
    m = take(mask.long(), i0).bool() & take(mask.long(), i1).bool()
    return out, m


class Encoder(nn.Module):
    def __init__(self, hidden=256, z_style=24, z_rhythm=8):
        super().__init__()
        self.rnn = nn.GRU(3 * L.FEAT + 6 + 1, hidden, num_layers=2, batch_first=True, bidirectional=True,
                          dropout=0.1)
        self.head = nn.Linear(2 * hidden, 2 * (z_style + z_rhythm))

    def forward(self, x, mx, y, my, g):
        diff = (y - x) * L.coord_mask(my) * L.coord_mask(mx)
        dg = ((g - torch.arange(T, device=g.device)) / T)[..., None]          # rhythm offset per frame
        h, _ = self.rnn(torch.cat([x, y, diff, mx.float(), my.float(), dg], -1))
        mu, logvar = self.head(h.mean(1)).chunk(2, -1)
        return mu, logvar.clamp(-8, 8)


class RhythmHead(nn.Module):
    """x (content) + z_rhythm -> positive per-frame speeds -> monotone time map g with g[0]=0, g[-1]=T-1."""

    def __init__(self, z_rhythm=8, hidden=128):
        super().__init__()
        self.z_proj = nn.Linear(z_rhythm, 32)
        self.rnn = nn.GRU(L.FEAT + 3 + 32, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)      # start at the identity map

    def forward(self, x, mx, zr):
        zt = self.z_proj(zr)[:, None].expand(-1, x.shape[1], -1)
        h, _ = self.rnn(torch.cat([x, mx.float(), zt], -1))
        speed = F.softplus(self.out(h)[..., 0] + 0.5413)                     # softplus(0.5413) = 1
        c = torch.cumsum(speed, 1) - speed[:, :1]
        return c / c[:, -1:].clamp(min=1e-3) * (T - 1)


class RhythmCVAE(nn.Module):
    def __init__(self, hidden=256, z_style=24, z_rhythm=8):
        super().__init__()
        self.z_style, self.z_rhythm = z_style, z_rhythm
        self.z_dim = z_style + z_rhythm
        self.enc = Encoder(hidden, z_style, z_rhythm)
        self.dec = L.Decoder(hidden, z_style)                                # spatial δ (unchanged design)
        self.rhythm = RhythmHead(z_rhythm)

    def split(self, z):
        return z[:, :self.z_style], z[:, self.z_style:]

    def forward(self, x, mx, y, my, g):
        mu, logvar = self.enc(x, mx, y, my, g)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        zs, zr = self.split(z)
        return self.dec(x, mx, zs), self.rhythm(x, mx, zr), mu, logvar

    @torch.no_grad()
    def sample(self, x, mx, n=10, temperature=1.0, z=None):
        """x (T, FEAT), mx (T, 3) -> variants (n, T, FEAT), masks (n, T, 3), time maps (n, T)"""
        xs, ms = x[None].expand(n, -1, -1), mx[None].expand(n, -1, -1)
        if z is None:
            z = torch.randn(n, self.z_dim, device=x.device) * temperature
        zs, zr = self.split(z)
        g = self.rhythm(xs, ms, zr)
        v, m = apply_warp(xs + self.dec(xs, ms, zs), ms, g)
        return v, m, g


def loss_fn(delta, g_hat, x, y, my, g, mu, logvar, beta, lam_delta, lam_rhythm, free_bits, dw):
    mask = L.coord_mask(my)
    recon = (((x + delta - y) ** 2) * mask).sum() / mask.sum().clamp(min=1)
    rhythm = (((g_hat - g) / T) ** 2).mean() * 100                         # in (% of the clip)^2 / 100
    kl_dim = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).mean(0)
    kl = torch.clamp(kl_dim, min=free_bits).sum()
    dpen = ((delta ** 2) * dw).mean()
    loss = recon + lam_rhythm * rhythm + beta * kl + lam_delta * dpen
    return loss, dict(recon=recon.item(), rhythm=rhythm.item(), kl=kl_dim.sum().item(), delta=dpen.item())


def load(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = RhythmCVAE(ck["hidden"], ck["z_style"], ck["z_rhythm"]).to(device)
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck
