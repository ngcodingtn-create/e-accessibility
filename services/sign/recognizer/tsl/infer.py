"""Chargement du modèle et prédiction (partagé par evaluate.py et realtime.py)."""
import numpy as np
import torch

from .features import build_features, resample
from .model import SignNet


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = SignNet(ck["in_dim"], len(ck["labels"]), arch=ck["arch"], hidden=ck["hidden"],
                    layers=ck["layers"], dropout=ck["dropout"], T=ck["T"])
    model.load_state_dict(ck["state"])
    model.eval().to(device)
    return model, ck


@torch.no_grad()
def predict_proba(model, ck, seqs):
    """seqs : liste de séquences normalisées (T0,P,2). Renvoie (N, n_classes) de probabilités."""
    feats = np.stack([build_features(resample(s, ck["T"]), tuple(ck["groups"])) for s in seqs])
    return torch.softmax(model(torch.from_numpy(feats)), -1).numpy()
