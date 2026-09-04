#!/usr/bin/env python
# coding: utf-8
"""
Siamese Neural Network (PyTorch) for the q-state Potts model.

Faithful reimplementation of the original TF1 `nnetwork.py`:

  * two shared-weight CNN encoders (2 conv blocks + GAP -> 128-d),
  * head: |f1 - f2| -> BatchNorm -> Linear(50) -> SiLU -> Linear(1) -> sigmoid.

One intentional cleanup: the original applied a final
sigmoid(BatchNorm(logit)); that is a learned affine logit rescaling that is
absorbed here by the sigmoid head, matching the description in the paper
("Batch Normalization layer and two fully connected layers").
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """CNN encoder: (B, L, L) -> (B, 128)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc = nn.Linear(64, 128)

    def forward(self, x):
        x = x.unsqueeze(1)                     # (B, 1, L, L)
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)                 # (B, 32, L/2, L/2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)                 # (B, 64, L/4, L/4)
        x = x.mean(dim=(2, 3))                 # global average pool -> (B, 64)
        x = F.relu(self.fc(x))                 # (B, 128)
        return x


class Affine(nn.Module):
    """Learnable per-dimension affine transform y = gamma * x + beta.

    This reproduces the behaviour of the original TF1 ``BatchNormalization``
    layers (whose moving mean/variance were never updated and stayed at 0/1,
    so they acted as pure affine transforms rather than real normalisation).
    """

    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return x * self.gamma + self.beta


class Siamese(nn.Module):
    """Two shared encoders + similarity head."""

    def __init__(self, affine_head: bool = True):
        super().__init__()
        self.encoder = Encoder()
        if affine_head:
            self.bn1 = Affine(128)
            self.bn2 = Affine(50)
            self.bn3 = Affine(1)
        else:
            self.bn1 = nn.BatchNorm1d(128)
            self.bn2 = nn.BatchNorm1d(50)
            self.bn3 = None
        self.fc1 = nn.Linear(128, 50)
        self.fc2 = nn.Linear(50, 1)

    def forward(self, x1, x2):
        f1 = self.encoder(x1)
        f2 = self.encoder(x2)
        d = (f1 - f2).abs()
        d = self.bn1(d)
        h = self.fc1(d)
        h = F.silu(self.bn2(h))
        out = self.fc2(h)
        if self.bn3 is not None:
            out = self.bn3(out)          # affine logit rescale (faithful to original)
        return torch.sigmoid(out).squeeze(-1)


def similarity(model, x1, x2, device, chunk=None):
    """Similarity scores for two stacks of configurations, chunked on GPU.

    The chunk size adapts to the linear size L so that the intermediate
    conv activations fit in GPU memory (L=128 needs small chunks).
    """
    model.eval()
    if chunk is None:
        L = x1.shape[1]
        chunk = max(64, (8 * 1024 * 1024) // (L * L))
    outs = []
    with torch.no_grad():
        for a in range(0, len(x1), chunk):
            b = a + chunk
            t1 = torch.from_numpy(x1[a:b]).float().to(device)
            t2 = torch.from_numpy(x2[a:b]).float().to(device)
            outs.append(model(t1, t2).cpu().numpy())
    return np.concatenate(outs)
