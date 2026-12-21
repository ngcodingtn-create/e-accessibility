"""Ways to turn one clip of signer A into variants that differ like REAL other people do.

  vae        old cVAE (posture only)                      cvae_noslovo.pt
  rhythm     rhythm-aware cVAE (posture + timing)         cvae_rhythm_noslovo.pt
  rhythmT3   same, sampled at temperature 3 (just more noise, for comparison)
  swap       "signer-style swap": borrow a REAL difference between two people doing the same sign
             in OTHER languages (ASL Citizen + INCLUDE, never Slovo) and apply it to A:
               offset  = that person's constant shift per point (body size, posture, reach, hand-shape habit)
               warp    = that person's timing (from the DTW path of the pair)
               vis     = frames where that person's hand dropped out of view while the other's didn't
               resid   = the time-varying part of the difference (sign-specific, so optional)
The bank is built once (DTW on a few thousand pairs, seconds) and cached in swap_bank.npz.
"""
from pathlib import Path

import numpy as np
import torch

import cvae_lib as L
import cvae_rhythm as RV

BANK_RAW, BANK_CLEAN = L.ROOT / "swap_bank.npz", L.ROOT / "swap_bank_clean.npz"
BANK = BANK_CLEAN if L.CLEAN else BANK_RAW
T = L.SEQ_LEN


def build_bank(n_pairs=2000, seed=0, device="cuda", datasets=("asl_citizen", "include")):
    X, M, data = L.load_built()
    pairs, _ = L.make_pairs(data, list(datasets))
    del data
    if L.CLEAN:                                        # skip clips whose tracking is mostly broken
        usable = np.load(L.ROOT / "normalized_v2_clean.npz")["usable"]
        pairs = pairs[usable[pairs[:, 0]] & usable[pairs[:, 1]]]
    rng = np.random.default_rng(seed)
    pairs = pairs[rng.choice(len(pairs), min(n_pairs, len(pairs)), replace=False)]
    uniq, inv = np.unique(pairs, return_inverse=True)
    Xs = X[uniq].reshape(len(uniq), T, L.N_PTS, 3).astype(np.float32)
    Ms = M[uniq].astype(bool)
    del X, M
    p = inv.reshape(-1, 2)
    lo, hi = L.dtw_bounds(Xs, Ms, p, device, chunk=256)
    if device == "cuda":
        torch.cuda.empty_cache()
    Xf = torch.from_numpy(Xs.reshape(len(Xs), T, L.FEAT))
    Mt = torch.from_numpy(Ms)
    y_al, my_al = L.aligned_targets(Xf, Mt, torch.from_numpy(p[:, 1]), torch.from_numpy(lo), torch.from_numpy(hi))
    x = Xf[p[:, 0]]
    both = Mt[p[:, 0]] & my_al                                         # (B,T,3)
    cm = L.coord_mask(both)                                            # (B,T,F)
    d = (y_al - x) * cm
    off = d.sum(1) / cm.sum(1).clamp(min=1)                            # (B,F) constant per coordinate
    resid = (d - off[:, None]) * cm
    g = torch.from_numpy(RV.warp_targets(lo, hi))                      # variant frame j -> source frame
    px_w, pm_w = RV.apply_warp(x, Mt[p[:, 0]], g)                       # first person's visibility on 2nd's timeline
    drop = pm_w[..., 1:] & ~Mt[p[:, 1]][..., 1:]                        # hand seen in person 1, lost in person 2
    import hand_frame as HF
    shape_local = HF.pair_offset(x, Mt[p[:, 0]], y_al, my_al)          # (B,2,20,3) in the hand's own frame
    np.savez_compressed(BANK, off=off.numpy().astype(np.float32), resid=resid.numpy().astype(np.float16),
                        g=g.numpy().astype(np.float32), drop=drop.numpy(),
                        shape_local=shape_local.numpy().astype(np.float32))
    print(f"swap bank: {len(p)} real pairs from {datasets} -> {BANK.name}")


class Swap:
    def __init__(self, resid=False, vis=True, scale=1.0):
        if not BANK.exists():
            build_bank()
        b = np.load(BANK)
        self.off, self.g, self.drop = b["off"], b["g"], b["drop"]
        self.res = b["resid"].astype(np.float32) if resid else None
        self.vis, self.scale = vis, scale

    def sample(self, x, m, n, rng):
        """x (T,59,3), m (T,3) numpy -> variants (n,T,59,3), masks (n,T,3)."""
        k = rng.choice(len(self.off), n, replace=False)
        xf = np.repeat(x.reshape(1, T, L.FEAT), n, 0)
        d = np.repeat(self.off[k][:, None], T, 1)
        if self.res is not None:
            d = d + self.res[k]
        cm = L.coord_mask(torch.from_numpy(np.repeat(m[None], n, 0))).numpy()
        v = torch.from_numpy((xf + self.scale * d * cm).astype(np.float32))
        mm = torch.from_numpy(np.repeat(m[None], n, 0))
        v, mm = RV.apply_warp(v, mm, torch.from_numpy(self.g[k]))
        mm = mm.numpy()
        if self.vis:
            mm[..., 1:] &= ~self.drop[k]
        return v.numpy().reshape(n, T, L.N_PTS, 3), mm


class Generator:
    """One interface for every method: gen.sample(x, m, n, rng) -> (variants, masks), numpy."""

    def __init__(self, method, device, temperature=1.5):
        self.method, self.dev = method, device
        if method == "vae":
            self.m, _ = L.load_cvae(L.ROOT / "cvae_noslovo.pt", device)
        elif method.startswith("rhythm"):
            self.m, _ = RV.load(L.ROOT / "cvae_rhythm_noslovo.pt", device)
            temperature = 3.0 if method == "rhythmT3" else temperature
        elif method.startswith("swap"):
            self.m = Swap(resid="resid" in method, vis="novis" not in method)
        elif method.startswith("adv"):              # adversarial style generator (gen_adv.py); adv2 = hand-local
            import gen_adv
            v2 = method.startswith("adv2")
            self.m = gen_adv.load(L.ROOT / ("gen_adv2_noslovo.pt" if v2 else "gen_adv_noslovo.pt"), device)
            b = np.load(BANK_CLEAN if v2 else BANK_RAW)
            self.off = torch.from_numpy(b["off"]).to(device); self.drop = torch.from_numpy(b["drop"]).to(device)
            self.loc = torch.from_numpy(b["shape_local"]).to(device) if v2 else None
            temperature = 1.0
        elif method.startswith("vaeswap"):          # VAE shift toward a typical signer + a borrowed real style
            self.m, _ = L.load_cvae(L.ROOT / "cvae_noslovo.pt", device)
            self.sw = Swap(scale=float(method.split("_s")[1]) if "_s" in method else 1.0)
        self.t = temperature

    @torch.no_grad()
    def sample(self, x, m, n, rng):
        if self.method.startswith("swap"):
            return self.m.sample(x, m, n, rng)
        if self.method.startswith("adv"):
            k = torch.from_numpy(rng.choice(len(self.off), n, replace=False)).to(self.dev)
            keep = torch.from_numpy(rng.random(n) < 0.5).to(self.dev)[:, None, None]
            xt = torch.from_numpy(np.repeat(x.reshape(1, T, L.FEAT), n, 0)).to(self.dev)
            mt = torch.from_numpy(np.repeat(m[None], n, 0)).to(self.dev)
            loc = self.loc[k] if self.loc is not None else None
            v, mv, _, _ = self.m.generate(xt, mt, self.off[k], self.drop[k] & keep, self.t, loc=loc)
            return v.cpu().numpy().reshape(n, T, L.N_PTS, 3), mv.cpu().numpy()
        xt = torch.from_numpy(x.reshape(T, L.FEAT)).to(self.dev)
        mt = torch.from_numpy(m).to(self.dev)
        if self.method == "vae" or self.method.startswith("vaeswap"):
            v = (xt[None] + self.m.sample_delta(xt, mt, n=n, temperature=self.t)).cpu().numpy()
            v = v.reshape(n, T, L.N_PTS, 3)
            if self.method == "vae":
                return v, np.repeat(m[None], n, 0)
            out = [self.sw.sample(vk, m, 1, rng) for vk in v]
            return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
        v, mv, _ = self.m.sample(xt, mt, n=n, temperature=self.t)
        return v.cpu().numpy().reshape(n, T, L.N_PTS, 3), mv.cpu().numpy()

    def close(self):
        del self.m
        if self.dev == "cuda":
            torch.cuda.empty_cache()
