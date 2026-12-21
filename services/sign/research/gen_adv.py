"""Adversarial style generator: VAE + learned signer-style swap, judged by a same-sign critic and a realism critic,
pushed to real-sized variety by a spread loss. Trained on ASL Citizen + INCLUDE only (Slovo held out, TunSL unseen).

Generator (warm-started from cvae_rhythm_noslovo.pt)
  style encoder : donor offset (a REAL person-to-person difference from the swap bank) -> s (32)
  decoder       : existing BiGRU decoder, conditioned on [z_style (24), s (32)]          -> sign-aware delta
  part gates    : MLP([s, pooled source]) -> 3 sigmoids: how much of the donor's arm pose / hand position /
                  hand shape to apply directly
  rhythm head   : existing monotone time map from z_rhythm (8)
  visibility    : the donor's real hand-out-of-view frames, applied with probability 0.5
  variant = warp(A + delta + gates * donor_offset, g)

Critics
  same-sign critic (sign_critic.pt, frozen): triplet loss, variant closer to its own sign than to other signs
  realism critic  (trained here): pair discriminator, (A, real other signer) vs (A, variant), hinge loss,
                  spectral norm, patch outputs over time

Spread loss (K variants per source): per-part distance from A and between variants matched to real signers
  (log-ratio), direction diversity (cosine between variant deltas <= 0.45), bone-length stability.

    python gen_adv.py --steps 6000 --out gen_adv_noslovo.pt
"""
import argparse
import time
from itertools import combinations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

import cvae_lib as L
import cvae_rhythm as R
import sign_critic as SCR
import variant_gen as VG
import hand_frame as HF

T = L.SEQ_LEN
P3 = (L.N_PTS, 3)
ARM = list(range(11, 17))
HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12)] + \
        [(a + o, b + o) for o in (L.N_POSE, L.N_POSE + L.N_HAND) for a, b in HAND_BONES]


# ------------------------------------------------------------------ geometry helpers
def snorm(v):
    """euclidean norm over the last dim with a finite gradient at 0."""
    return (v.pow(2).sum(-1) + 1e-8).sqrt()


def split_offset(off):
    """donor offset (B,FEAT) -> arm/pose part, hand-position part, hand-shape part, each (B,59,3)."""
    o = off.view(-1, *P3)
    arm = torch.zeros_like(o); arm[:, :L.N_POSE] = o[:, :L.N_POSE]
    pos = torch.zeros_like(o); shape = torch.zeros_like(o)
    for sl in (L.L_HAND, L.R_HAND):
        w = o[:, sl.start:sl.start + 1]
        pos[:, sl] = w.expand(-1, L.N_HAND, -1)
        shape[:, sl] = o[:, sl] - w
    return arm, pos, shape


def part_dist(a, b, ma, mb):
    """mean xy distance per part (arm, wrist, shape) between (B,T,FEAT) clips -> (B,3), masked."""
    a, b = a.view(*a.shape[:2], *P3)[..., :2], b.view(*b.shape[:2], *P3)[..., :2]
    m = (ma.float() * mb.float())
    out = [(snorm(a[:, :, ARM] - b[:, :, ARM]).mean(-1) * m[..., 0]).sum(1) / m[..., 0].sum(1).clamp(min=1)]
    wr, sh, cnt = 0, 0, 0
    for sl, i in ((L.L_HAND, 1), (L.R_HAND, 2)):
        ha, hb = a[:, :, sl], b[:, :, sl]
        wr = wr + (snorm(ha[:, :, 0] - hb[:, :, 0]) * m[..., i]).sum(1)
        sh = sh + (snorm((ha[:, :, 1:] - ha[:, :, :1]) - (hb[:, :, 1:] - hb[:, :, :1])).mean(-1)
                   * m[..., i]).sum(1)
        cnt = cnt + m[..., i].sum(1)
    out += [wr / cnt.clamp(min=1), sh / cnt.clamp(min=1)]
    return torch.stack(out, -1)


def bone_jitter(x, m):
    """(B,T,FEAT) -> (B,) mean over bones of std_t(len)/mean_t(len), masked (arm: pose mask, hand: hand mask)."""
    x = x.view(*x.shape[:2], *P3)[..., :2]
    a = torch.tensor([b[0] for b in BONES], device=x.device); b = torch.tensor([b[1] for b in BONES], device=x.device)
    ln = snorm(x[:, :, a] - x[:, :, b])                                   # (B,T,nb)
    part = torch.tensor([0] * 5 + [1] * 21 + [2] * 21, device=x.device)
    w = m.float()[:, :, part]                                                     # (B,T,nb)
    n = w.sum(1).clamp(min=1)
    mu = (ln * w).sum(1) / n
    sd = (((ln - mu[:, None]) ** 2 * w).sum(1) / n + 1e-8).sqrt()
    ok = (w.sum(1) >= 4).float()
    return ((sd / mu.clamp(min=1e-3)) * ok).sum(1) / ok.sum(1).clamp(min=1)


# ------------------------------------------------------------------ generator
class StyleGen(nn.Module):
    def __init__(self, hidden=256, z_style=24, z_rhythm=8, s_dim=32, local_hand=False):
        super().__init__()
        self.local_hand = local_hand          # True: donor hand shape is rebuilt in A's own hand frame (v2)
        self.z_style, self.z_rhythm, self.s_dim = z_style, z_rhythm, s_dim
        self.z_dim = z_style + z_rhythm
        self.enc = R.Encoder(hidden, z_style, z_rhythm)
        self.dec = L.Decoder(hidden, z_style + s_dim)
        self.rhythm = R.RhythmHead(z_rhythm)
        self.style = nn.Sequential(nn.Linear(L.FEAT, 128), nn.GELU(), nn.Linear(128, s_dim))
        self.gate = nn.Sequential(nn.Linear(s_dim + L.FEAT, 64), nn.GELU(), nn.Linear(64, 3))
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)   # gates start at 0.5

    def warm_start(self, ck):
        st = ck["state"]
        own = self.state_dict()
        for k, v in st.items():
            if k == "dec.z_proj.weight":
                own[k].zero_(); own[k][:, :v.shape[1]] = v                       # new style inputs start at zero
            elif k in own and own[k].shape == v.shape:
                own[k].copy_(v)
        self.load_state_dict(own)

    def spatial(self, x, mx, zs, off, gates=None, loc=None):
        """x (B,T,FEAT) + style -> spatial variant u (B,T,FEAT), gates (B,3). loc: donor local hand shape (B,2,20,3)."""
        s = self.style(off)
        if gates is None:
            gates = torch.sigmoid(self.gate(torch.cat([s, x.mean(1)], -1)))
        arm, pos, shape = split_offset(off)
        direct = (gates[:, 0, None, None] * arm + gates[:, 1, None, None] * pos).reshape(len(x), 1, L.FEAT)
        if self.local_hand:
            direct = direct + gates[:, 2, None, None] * HF.local_delta(x, loc)       # per frame, in A's hand frame
        else:
            direct = direct + (gates[:, 2, None, None] * shape).reshape(len(x), 1, L.FEAT)
        delta = self.dec(x, mx, torch.cat([zs, s], -1))
        u = x + delta + direct * L.coord_mask(mx)
        return u, gates

    def forward_recon(self, x, mx, y, my, g, off_true, loc_true=None):
        """VAE path: posterior z + the TRUE offset of this pair (gates = 1) -> reconstruct the aligned other signer."""
        mu, logvar = self.enc(x, mx, y, my, g)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        zs, zr = z[:, :self.z_style], z[:, self.z_style:]
        u, _ = self.spatial(x, mx, zs, off_true, gates=torch.ones(len(x), 3, device=x.device), loc=loc_true)
        return u, self.rhythm(x, mx, zr), mu, logvar

    def generate(self, x, mx, off, drop=None, temperature=1.0, loc=None):
        """Prior path: x (B,T,FEAT), donor offsets (B,FEAT), donor drop (B,T,2) -> v, mv, u, gates."""
        z = torch.randn(len(x), self.z_dim, device=x.device) * temperature
        zs, zr = z[:, :self.z_style], z[:, self.z_style:]
        u, gates = self.spatial(x, mx, zs, off, loc=loc)
        g = self.rhythm(x, mx, zr)
        v, mv = R.apply_warp(u, mx, g)
        if drop is not None:
            mv = mv.clone(); mv[..., 1:] &= ~drop
        return v, mv, u, gates


class RealismCritic(nn.Module):
    """Pair discriminator: (A, other) -> patch logits over time. Real other = real signer, fake = variant."""

    def __init__(self, ch=256):
        super().__init__()
        sn = spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv1d(2 * SCR.IN_DIM, ch, 5, padding=2)), nn.LeakyReLU(0.2),
            sn(nn.Conv1d(ch, ch, 5, stride=2, padding=2)), nn.LeakyReLU(0.2),
            sn(nn.Conv1d(ch, ch, 5, stride=2, padding=2)), nn.LeakyReLU(0.2),
            sn(nn.Conv1d(ch, 1, 3, padding=1)))

    def forward(self, a, ma, b, mb):
        f = torch.cat([SCR.features(a, ma), SCR.features(b, mb)], -1).transpose(1, 2)
        return self.net(f).squeeze(1)


def critic_embed(crit, x, m):
    with torch.backends.cudnn.flags(enabled=False):          # frozen critic, but gradients must flow to the input
        return crit(x, m)


# ------------------------------------------------------------------ evaluation on held-out Slovo
@torch.no_grad()
def evaluate(gen, crit, ev, K=4):
    gen.eval()
    xa, ma, Ereal, real_lab, bank = ev["xa"], ev["ma"], ev["Ereal"], ev["real_lab"], ev["bank"]
    S = len(xa)
    torch.manual_seed(0)
    keep, spread, toA, gates = [], [], [], []
    us = []
    for k in range(K):
        kk = torch.randint(len(bank["off"]), (S,), device=xa.device)
        v, mv, u, gt = gen.generate(xa, ma, bank["off"][kk], bank["drop"][kk] & (torch.rand(S, 1, 1, device=xa.device) < 0.5),
                                    loc=bank["loc"][kk] if bank["loc"] is not None else None)
        e = crit(v, mv)
        keep.append((real_lab[(e @ Ereal.T).argmax(1)] == torch.arange(S, device=xa.device)).float())
        toA.append(part_dist(u, xa, ma, ma)); us.append(u); gates.append(gt)
    for i, j in combinations(range(K), 2):
        spread.append(part_dist(us[i], us[j], ma, ma))
    gen.train()
    sp = torch.stack(spread).mean((0, 1)); ta = torch.stack(toA).mean((0, 1)); gm = torch.cat(gates).mean(0)
    return dict(same_sign=float(torch.stack(keep).mean()), spread_arm=float(sp[0]), spread_wrist=float(sp[1]),
                spread_shape=float(sp[2]), toA_arm=float(ta[0]), toA_wrist=float(ta[1]), toA_shape=float(ta[2]),
                gate_arm=float(gm[0]), gate_pos=float(gm[1]), gate_shape=float(gm[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32, help="sources per step (each sampled K times)")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lam-sign", type=float, default=1.0)
    ap.add_argument("--lam-adv", type=float, default=0.05)
    ap.add_argument("--lam-spread", type=float, default=1.0)
    ap.add_argument("--lam-div", type=float, default=0.5)
    ap.add_argument("--lam-bone", type=float, default=2.0)
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--spread-boost", type=float, default=1.0, help="target = real spread x this")
    ap.add_argument("--out", default="gen_adv_noslovo.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--local-hand", type=int, default=1, help="1: donor hand shape in A's hand frame (v2)")
    a = ap.parse_args()
    a.local_hand = bool(a.local_hand)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"

    X, M, data = L.load_built()
    pairs, keys = L.make_pairs(data, ["asl_citizen", "include"])
    if L.CLEAN:
        usable = np.load(L.ROOT / "normalized_v2_clean.npz")["usable"]
        ok = usable[pairs[:, 0]] & usable[pairs[:, 1]]; pairs, keys = pairs[ok], keys[ok]
    _, lab = np.unique(keys, return_inverse=True)
    import hashlib
    cache = L.ROOT / f"dtw_cache_{hashlib.md5(pairs.tobytes() + str(X.shape).encode()).hexdigest()[:12]}{'_clean' if L.CLEAN else ''}.npz"
    if cache.exists():                                       # same pairs as the rhythm VAE -> reuse its DTW
        d = np.load(cache); lo, hi = d["lo"], d["hi"]
    else:
        lo, hi = L.dtw_bounds(X, M, pairs, dev); np.savez_compressed(cache, lo=lo, hi=hi)
    G = R.warp_targets(lo, hi)
    print(f"{len(pairs)} ASL+INCLUDE pairs, {lab.max() + 1} signs", flush=True)

    # held-out Slovo evaluation set (same 150 signs as the table, seed 0)
    from small_slovo_test import pick_pairs
    picks = pick_pairs(data, 150, np.random.default_rng(0), 4)
    del data
    Xf = torch.from_numpy(X.reshape(len(X), T, L.FEAT)).to(dev); Mb = torch.from_numpy(M).to(dev)
    del X, M
    P = torch.from_numpy(pairs).to(dev); Y = torch.from_numpy(lab).to(dev)
    LO, HI, Gt = (torch.from_numpy(v).to(dev) for v in (lo, hi, G))
    b = np.load(VG.BANK)
    bank = dict(off=torch.from_numpy(b["off"]).to(dev), drop=torch.from_numpy(b["drop"]).to(dev),
                loc=torch.from_numpy(b["shape_local"]).to(dev) if a.local_hand else None)

    crit = SCR.load(device=dev)
    ai = torch.tensor([p[1] for p in picks], device=dev)
    ri = torch.tensor([e for p in picks for e in p[3]], device=dev)
    with torch.no_grad():
        Ereal = crit(Xf[ri], Mb[ri])
    ev = dict(xa=Xf[ai], ma=Mb[ai], Ereal=Ereal,
              real_lab=torch.tensor([c for c, p in enumerate(picks) for _ in p[3]], device=dev), bank=bank)
    with torch.no_grad():
        eA = crit(ev["xa"], ev["ma"])
    ev_A = float((ev["real_lab"][(eA @ ev["Ereal"].T).argmax(1)]
                  == torch.arange(len(ai), device=dev)).float().mean())

    gen = StyleGen(local_hand=a.local_hand).to(dev)
    gen.warm_start(torch.load(L.ROOT / "cvae_rhythm_noslovo.pt", map_location=dev, weights_only=False))
    D = RealismCritic().to(dev)
    opt_g = torch.optim.AdamW(gen.parameters(), lr=a.lr, weight_decay=1e-4, betas=(0.5, 0.9))
    opt_d = torch.optim.AdamW(D.parameters(), lr=a.lr, weight_decay=1e-4, betas=(0.5, 0.9))
    dw = L.delta_weights(dev)
    print(f"Slovo same-sign rate of signer A itself (target to keep): {ev_A:.3f}", flush=True)
    print("step 0 val " + " ".join(f"{k}={v:.3f}" for k, v in evaluate(gen, crit, ev, a.K).items()), flush=True)

    K, B = a.K, a.batch
    t0, logs = time.time(), []
    for step in range(1, a.steps + 1):
        sel = torch.randint(len(P), (B,), device=dev)
        x, mx = Xf[P[sel, 0]], Mb[P[sel, 0]]
        yraw, myraw = Xf[P[sel, 1]], Mb[P[sel, 1]]
        y, my = L.aligned_targets(Xf, Mb, P[sel, 1], LO[sel], HI[sel])
        g = Gt[sel]
        both = L.coord_mask(my) * L.coord_mask(mx)
        off_true = ((y - x) * both).sum(1) / both.sum(1).clamp(min=1)
        loc_true = HF.pair_offset(x, mx, y, my) if a.local_hand else None
        real_d = part_dist(y, x, my, mx).detach().mean(0)                        # real per-part distance A -> B

        # ---- generate K variants per source with random real donors
        xk, mk = x.repeat(K, 1, 1), mx.repeat(K, 1, 1)
        kk = torch.randint(len(bank["off"]), (B * K,), device=dev)
        dmask = bank["drop"][kk] & (torch.rand(B * K, 1, 1, device=dev) < 0.5)
        v, mv, u, gates = gen.generate(xk, mk, bank["off"][kk], dmask,
                                       loc=bank["loc"][kk] if a.local_hand else None)

        # ---- realism critic step
        d_real = D(x, mx, yraw, myraw)
        d_fake = D(xk, mk, v.detach(), mv)
        loss_d = F.relu(1 - d_real).mean() + F.relu(1 + d_fake).mean()
        opt_d.zero_grad(); loss_d.backward(); opt_d.step()

        # ---- generator step
        u_rec, g_hat, mu, logvar = gen.forward_recon(x, mx, y, my, g, off_true, loc_true)
        rec_mask = L.coord_mask(my)
        recon = (((u_rec - y) ** 2) * rec_mask).sum() / rec_mask.sum().clamp(min=1)
        rhythm = (((g_hat - g) / T) ** 2).mean() * 100
        kl_dim = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).mean(0)
        kl = torch.clamp(kl_dim, min=0.1).sum()

        ev_v = critic_embed(crit, v, mv)                                          # (B*K,128)
        with torch.no_grad():
            e_pos = torch.cat([crit(yraw, myraw), crit(x, mx)])                    # real other signer + A
            lab_pos = torch.cat([Y[sel], Y[sel]])
        vl = Y[sel].repeat(K)
        sim = ev_v @ e_pos.T
        same = vl[:, None] == lab_pos[None]
        pos_sim = (sim * same).sum(1) / same.sum(1).clamp(min=1)
        neg_sim = sim.masked_fill(same, -2).max(1).values
        l_sign = F.relu(neg_sim - pos_sim + a.margin).mean()

        l_adv = -D(xk, mk, v, mv).mean()

        gen_d = part_dist(u, xk, mk, mk).view(K, B, 3).mean((0, 1))
        uu = u.view(K, B, T, L.FEAT)
        pair_d = torch.stack([part_dist(uu[i], uu[j], mx, mx) for i, j in combinations(range(K), 2)]).mean((0, 1))
        target = real_d * a.spread_boost
        l_spread = ((torch.log(gen_d + 1e-3) - torch.log(target + 1e-3)) ** 2).sum() + \
                   ((torch.log(pair_d + 1e-3) - torch.log(target + 1e-3)) ** 2).sum()
        dl = ((uu - x[None]) * L.coord_mask(mx)[None]).reshape(K, B, -1)
        dl = F.normalize(dl, dim=-1)
        cos = torch.stack([(dl[i] * dl[j]).sum(-1) for i, j in combinations(range(K), 2)])
        l_div = F.relu(cos - 0.45).mean()
        l_bone = F.relu(bone_jitter(u, mk) - bone_jitter(xk, mk) - 0.01).mean()

        loss_g = recon + rhythm + kl + a.lam_sign * l_sign + a.lam_adv * l_adv + a.lam_spread * l_spread \
            + a.lam_div * l_div + a.lam_bone * l_bone
        opt_g.zero_grad(); loss_g.backward()
        nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        opt_g.step()
        logs.append(dict(recon=recon.item(), rhythm=rhythm.item(), kl=kl_dim.sum().item(), sign=l_sign.item(),
                         adv=l_adv.item(), d=loss_d.item(), spread=l_spread.item(), div=l_div.item(),
                         bone=l_bone.item()))
        if step % 500 == 0 or step == a.steps:
            avg = {k: float(np.mean([l[k] for l in logs])) for k in logs[0]}; logs = []
            evr = evaluate(gen, crit, ev, a.K)
            print(f"step {step:5d} " + " ".join(f"{k}={v:.3f}" for k, v in avg.items()) + f" | {time.time() - t0:.0f}s"
                  + "\n   val " + " ".join(f"{k}={v:.3f}" for k, v in evr.items()), flush=True)
        if step % 2000 == 0 or step == a.steps:
            torch.save(dict(state=gen.state_dict(), args=vars(a), step=step), L.ROOT / a.out)
    print("saved", L.ROOT / a.out, "| real targets (ASL/INCLUDE A->B per part):", [round(float(t), 3) for t in real_d])


def load(path=L.ROOT / "gen_adv_noslovo.pt", device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = StyleGen(local_hand=ck["args"].get("local_hand", False)).to(device); m.load_state_dict(ck["state"]); m.eval()
    return m


if __name__ == "__main__":
    main()
