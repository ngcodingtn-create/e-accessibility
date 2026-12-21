import numpy as np
import torch
from torch.utils.data import Dataset

from . import config as C
from .augment import augment
from .features import ALL_GROUPS, build_features, resample


class SignDataset(Dataset):
    """items : liste de dict(seq=(T0,P,2), y=int).

    train=True  : chaque accès renvoie une NOUVELLE variante augmentée (repeat = nb de variantes par époque).
    train=False : séquence d'origine rééchantillonnée à T images, sans augmentation.
    fixed_seed  : variantes reproductibles (pseudo-validation).
    """

    def __init__(self, items, T=None, groups=ALL_GROUPS, train=True, repeat=1, fixed_seed=None):
        self.items, self.T, self.groups = items, T or C.T, tuple(groups)
        self.train, self.repeat, self.fixed_seed = train, repeat, fixed_seed

    def __len__(self):
        return len(self.items) * (self.repeat if self.train else 1)

    def __getitem__(self, i):
        it = self.items[i % len(self.items)]
        if self.train:
            rng = np.random.default_rng(None if self.fixed_seed is None else self.fixed_seed + i)
            x = augment(it["seq"], self.T, rng)
        else:
            x = resample(it["seq"], self.T)
        return torch.from_numpy(build_features(x, self.groups)), int(it["y"])


def feature_stats(items, T, groups, n_aug=10, seed=0):
    """Moyenne / écart-type par feature (sur séquences d'origine + variantes augmentées)."""
    rng = np.random.default_rng(seed)
    feats = []
    for it in items:
        feats.append(build_features(resample(it["seq"], T), groups))
        for _ in range(n_aug):
            feats.append(build_features(augment(it["seq"], T, rng), groups))
    f = np.concatenate(feats, 0)
    mu = f.mean(0)
    sd = np.sqrt(f.var(0) + 1e-4)          # plancher doux pour éviter les divisions par ~0
    return torch.from_numpy(mu.astype(np.float32)), torch.from_numpy(sd.astype(np.float32))
