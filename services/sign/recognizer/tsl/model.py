"""Classifieur de signes : lit TOUTE la séquence (T images) et prédit UN signe.

arch = "gru" (recommandé avec peu de données), "lstm", ou "transformer" (à tester si tu pré-entraînes / as beaucoup de clips).
"""
import torch
import torch.nn as nn


class SignNet(nn.Module):
    def __init__(self, in_dim, n_classes, arch="gru", hidden=128, layers=2, dropout=0.4, T=32, in_drop=0.15):
        super().__init__()
        self.arch = arch
        # statistiques des features (remplies à l'entraînement, sauvegardées dans le checkpoint)
        self.register_buffer("mu", torch.zeros(in_dim))
        self.register_buffer("sd", torch.ones(in_dim))
        self.in_drop = nn.Dropout(in_drop)
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout * 0.5))
        if arch in ("gru", "lstm"):
            rnn = nn.GRU if arch == "gru" else nn.LSTM
            self.rnn = rnn(hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                           dropout=dropout if layers > 1 else 0.0)
            out_dim = 2 * hidden
        elif arch == "transformer":
            self.pos = nn.Parameter(torch.randn(1, T, hidden) * 0.02)
            layer = nn.TransformerEncoderLayer(hidden, nhead=4, dim_feedforward=2 * hidden, dropout=dropout,
                                               batch_first=True, norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            out_dim = hidden
        else:
            raise ValueError(arch)
        self.att = nn.Linear(out_dim, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * out_dim, n_classes))

    def forward(self, x):                               # x : (B, T, D)
        x = torch.clamp((x - self.mu) / self.sd, -6, 6)
        h = self.proj(self.in_drop(x))
        if self.arch == "transformer":
            h = self.enc(h + self.pos[:, : h.size(1)])
        else:
            h = self.rnn(h)[0]
        w = torch.softmax(self.att(h), dim=1)           # attention sur le temps : quelles images comptent
        pooled = torch.cat([(w * h).sum(1), h.max(1).values], dim=-1)
        return self.head(pooled)
