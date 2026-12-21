"""Same-sign critic: an embedding f(clip) -> 128-d unit vector where the SAME sign by DIFFERENT people lands close
and different signs land far apart (supervised contrastive loss). Trained on ASL Citizen + INCLUDE only, so it has
never seen Slovo (honest check) nor TunSL (where it will be used).

Used for:
  * evaluation: does a variant of A still look like A's sign to a signer-invariant judge?
  * filtering:  keep a variant only if its nearest signer-A clip (one per sign) is its own source
  * training:   triplet loss for the new generator (gen_adv.py), critic frozen

    python sign_critic.py --steps 4000
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cvae_lib as L

T = L.SEQ_LEN
IN_DIM = L.N_PTS * 2 + 40 * 2 + 3 + L.N_PTS * 2


def features(x, m):
    """x (B,T,59,3) or (B,T,FEAT), m (B,T,3) bool -> (B,T,IN_DIM): masked xy, hand shape vs wrist, masks, velocity."""
    x = x.reshape(x.shape[0], x.shape[1], L.N_PTS, 3)[..., :2]
    mf = L.coord_mask(m).reshape(x.shape[0], x.shape[1], L.N_PTS, 3)[..., :2]
    xm = x * mf
    lh, rh = x[:, :, L.L_HAND], x[:, :, L.R_HAND]
    shape = torch.cat([(lh[:, :, 1:] - lh[:, :, :1]) * m[:, :, 1, None, None],
                       (rh[:, :, 1:] - rh[:, :, :1]) * m[:, :, 2, None, None]], 2)
    vel = torch.diff(xm, dim=1, prepend=xm[:, :1]) * mf
    B, Tt = x.shape[:2]
    return torch.cat([xm.reshape(B, Tt, -1), shape.reshape(B, Tt, -1) * 2, m.float(),
                      vel.reshape(B, Tt, -1) * 4], -1)


class SignCritic(nn.Module):
    def __init__(self, hidden=128, dim=128):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(IN_DIM, 256), nn.GELU(), nn.LayerNorm(256), nn.Dropout(0.1))
        self.rnn = nn.GRU(256, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.1)
        self.att = nn.Linear(2 * hidden, 1)
        self.proj = nn.Sequential(nn.Linear(4 * hidden, 256), nn.GELU(), nn.Linear(256, dim))

    def forward(self, x, m):
        h, _ = self.rnn(self.inp(features(x, m)))
        w = torch.softmax(self.att(h), 1)
        pooled = torch.cat([(w * h).sum(1), h.max(1).values], -1)
        return F.normalize(self.proj(pooled), dim=-1)


# ------------------------------------------------------------------ augmentation (GPU, so the critic is robust)
def augment(x, m, gen=None):
    """x (B,T,59,3), m (B,T,3): scale/rotate/shift, random monotone time warp, hand dropout segments, jitter."""
    B, dev = x.shape[0], x.device
    r = lambda *s: torch.rand(*s, device=dev, generator=gen)
    ang = (r(B) - 0.5) * 0.35
    sc = 0.85 + 0.3 * r(B)
    c, s = torch.cos(ang) * sc, torch.sin(ang) * sc
    xy = x[..., :2]
    xy = torch.stack([c[:, None, None] * xy[..., 0] - s[:, None, None] * xy[..., 1],
                      s[:, None, None] * xy[..., 0] + c[:, None, None] * xy[..., 1]], -1)
    xy = xy + (r(B, 1, 1, 2) - 0.5) * 0.2 + torch.randn(xy.shape, device=dev, generator=gen) * 0.01
    x = torch.cat([xy, x[..., 2:]], -1)
    speed = 0.4 + r(B, T)                                      # random monotone time warp
    g = torch.cumsum(speed, 1) - speed[:, :1]
    g = g / g[:, -1:] * (T - 1)
    i0 = g.floor().long().clamp(0, T - 1); i1 = (i0 + 1).clamp(max=T - 1); w = (g - i0.float())
    take = lambda t, i: t.gather(1, i.view(B, T, *([1] * (t.dim() - 2))).expand_as(t))
    x = (1 - w)[..., None, None] * take(x, i0) + w[..., None, None] * take(x, i1)
    m = take(m.long(), i0).bool() & take(m.long(), i1).bool()
    for hand in (1, 2):                                        # hand out-of-view segments
        start = (r(B) * T).long(); ln = (r(B) * 16).long() * (r(B) < 0.3)
        t = torch.arange(T, device=dev)[None]
        drop = (t >= start[:, None]) & (t < (start + ln)[:, None])
        m[:, :, hand] &= ~drop
    return x, m


def supcon(z, labels, tau=0.1):
    sim = z @ z.T / tau
    eye = torch.eye(len(z), device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos = (labels[:, None] == labels[None]) & ~eye
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    return -((logp * pos).sum(1) / pos.sum(1).clamp(min=1)).mean()


@torch.no_grad()
def embed(model, X, M, dev, chunk=256):
    """numpy (N,T,59,3), (N,T,3) -> (N,128) torch on dev."""
    model.eval()
    out = [model(torch.from_numpy(np.ascontiguousarray(X[s:s + chunk])).float().to(dev),
                 torch.from_numpy(np.ascontiguousarray(M[s:s + chunk])).to(dev)) for s in range(0, len(X), chunk)]
    return torch.cat(out)


def load(path=L.ROOT / "sign_critic.pt", device="cuda"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = SignCritic().to(device)
    m.load_state_dict(ck["state"]); m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def slovo_retrieval(model, X, M, data, dev, n_signs=150, seed=0):
    """Held-out language: gallery = signer A clip of each sign; queries = 4 other real signers. Top-1/top-5."""
    from small_slovo_test import pick_pairs
    picks = pick_pairs(data, n_signs, np.random.default_rng(seed), 4)
    ga = embed(model, X[[p[1] for p in picks]], M[[p[1] for p in picks]], dev)
    q_idx = [e for p in picks for e in p[3]]
    qy = torch.tensor([c for c, p in enumerate(picks) for _ in p[3]], device=dev)
    q = embed(model, X[q_idx], M[q_idx], dev)
    top = (q @ ga.T).topk(5, 1).indices
    return float((top[:, 0] == qy).float().mean()), float((top == qy[:, None]).any(1).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=128, help="pairs per batch (2 clips each)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda"
    X, M, data = L.load_built()
    pairs, keys = L.make_pairs(data, ["asl_citizen", "include"])
    _, lab = np.unique(keys, return_inverse=True)
    print(f"{len(pairs)} same-sign/different-signer pairs, {lab.max() + 1} signs (ASL Citizen + INCLUDE)", flush=True)
    Xg = torch.from_numpy(X).to(dev); Mg = torch.from_numpy(M).to(dev)
    P = torch.from_numpy(pairs).to(dev); Y = torch.from_numpy(lab).to(dev)
    model = SignCritic().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    t0, losses = time.time(), []
    for step in range(1, a.steps + 1):
        model.train()
        sel = torch.randint(len(P), (a.batch,), device=dev)
        idx = torch.cat([P[sel, 0], P[sel, 1]])
        x, m = augment(Xg[idx], Mg[idx])
        loss = supcon(model(x, m), torch.cat([Y[sel], Y[sel]]))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); losses.append(loss.item())
        if step % 1000 == 0 or step == a.steps:
            t1, t5 = slovo_retrieval(model, X, M, data, dev)
            print(f"step {step:5d} loss {np.mean(losses):.3f} | Slovo (unseen) other-signer -> signer-A retrieval "
                  f"top1 {t1:.3f} top5 {t5:.3f} | {time.time() - t0:.0f}s", flush=True)
            losses = []
    torch.save(dict(state=model.state_dict(), args=vars(a)), L.ROOT / "sign_critic.pt")
    print("saved sign_critic.pt")


if __name__ == "__main__":
    main()
