#!/usr/bin/env python
# coding: utf-8
"""Regenerate fig/q4_fss_hist.pdf (q=4 FSS histograms at L=16,32,64,128) at each
L's best-balanced (equal-height) temperature with the CURRENT seed0 model."""
import numpy as np
import torch
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from snn import Siamese, similarity

device = "cuda" if torch.cuda.is_available() else "cpu"

def hf(scores):
    h, e = np.histogram(scores, bins=100, range=(0, 1), density=True)
    c = 0.5 * (e[:-1] + e[1:])
    return c, h, h[c < 0.5].max(), h[c > 0.5].max()

# best-balanced (equal-height) temperatures found with the 1300-epoch model on
# RAW histograms (0.0001-grid data, min |left-right|, L/R ~ 1)
panelT = {16: 0.9102, 32: 0.9112, 64: 0.9112, 128: 0.9102}

model = Siamese().to(device)
model.load_state_dict(torch.load("trained_model/snn_q4_L40_seed0.pt",
                                 map_location=device))
model.eval()

fig, axes = plt.subplots(2, 2, figsize=(8, 6.4))
axes = axes.flatten()
labels = "abcd"
for k, L in enumerate([16, 32, 64, 128]):
    d = f"data/q4/L{L}/hist"
    anchor = np.load(f"{d}/2.0000.npz")["config"].astype(np.float32)
    T = panelT[L]
    cfg = np.load(f"{d}/{T:.4f}.npz")["config"].astype(np.float32)
    idx = np.arange(len(cfg)) % len(anchor)
    s = similarity(model, cfg, anchor[idx], device)
    c, sm, l, r = hf(s)
    ax = axes[k]
    ax.bar(c, sm, width=0.01, align="center", color="skyblue",
           edgecolor="black")
    ax.set_xlabel("$S$"); ax.set_ylabel("$P(S)$")
    ax.annotate(f"$L/R={l/r:.2f}$", xy=(0.5, 0.85), xycoords="axes fraction",
                ha="center", fontsize=10)
    ax.text(0.5, -0.17, f"({labels[k]}) $L={L}$, $T={T:.4f}$",
            transform=ax.transAxes, ha="center", va="top", fontsize=11)
fig.tight_layout()
fig.savefig("fig/q4_fss_hist.pdf", bbox_inches="tight")
print("saved fig/q4_fss_hist.pdf")
for L, T in panelT.items():
    print(f"  L={L}: T={T}")
