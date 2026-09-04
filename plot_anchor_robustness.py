#!/usr/bin/env python
# coding: utf-8
"""Anchor-robustness figure for R1 comment 5 (corrected, converged):
P(S) of the SAME all-10000 test configs (q=6, L=40, T=0.8114) computed with
(a) T_a=2.0 anchors under different pairings (bimodal, L/R ~ 1.04, stable) and
(b) an anchor at the L=40 equal-height temperature T_a=0.8114 (same as the
test temperature) (collapses to a single peak, L/R ~ 0.01)."""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from snn import Siamese, similarity

device = "cuda" if torch.cuda.is_available() else "cpu"

def hist(scores):
    h, e = np.histogram(scores, bins=100, range=(0, 1), density=True)
    c = 0.5 * (e[:-1] + e[1:])
    return c, h

def L_R(sm, c):
    L = sm[c < 0.5].max(); R = sm[c > 0.5].max()
    return L, R

model = Siamese().to(device)
model.load_state_dict(torch.load("trained_model/snn_q6_L40_seed0.pt",
                                 map_location=device))
model.eval()
d = "data/q6/L40/hist"
test = np.load(f"{d}/0.8114.npz")["config"].astype(np.float32)  # 10000
rng = np.random.default_rng(1)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

# ---- Panel (a): T_a = 2.0, all test configs, different anchor pairings ----
ax = axes[0]
a2 = np.load(f"{d}/2.0000.npz")["config"].astype(np.float32)
sm_all = []
for i in range(3):
    perm = rng.permutation(len(a2))
    c, sm = hist(similarity(model, test, a2[perm], device))
    sm_all.append(sm)
sm_all = np.array(sm_all)
sm_mean = sm_all.mean(axis=0)
ax.bar(c, sm_mean, width=0.01, align="center", color="skyblue", edgecolor="black")
L, R = L_R(sm_mean, c)
ax.axvline(0.5, color="k", ls=":", lw=1)
ax.annotate("$L$ (ordered)", xy=(0.13, L*0.9), fontsize=9, ha="center", color="C3")
ax.annotate("$R$ (disordered)", xy=(0.88, R*0.9), fontsize=9, ha="center", color="C3")
ax.text(0.5, 0.95, f"$L/R = {L/R:.2f}$", transform=ax.transAxes,
        ha="center", fontsize=11)
ax.text(0.5, -0.17, "(a) $T_a=2.0$", transform=ax.transAxes, ha="center",
        va="top", fontsize=11)
ax.set_xlabel("$S$"); ax.set_ylabel("$P(S)$")
ax.set_xlim(0, 1)

# ---- Panel (b): anchor at the L=40 equal-height temperature T_a = 0.8114 ----
ax = axes[1]
anc = np.load(f"{d}/0.8114.npz")["config"].astype(np.float32)
perm = np.random.default_rng(7).permutation(len(test))
c, sm = hist(similarity(model, test, anc[perm], device))
ax.bar(c, sm, width=0.01, align="center", color="skyblue", edgecolor="black")
L, R = L_R(sm, c)
ax.axvline(0.5, color="k", ls=":", lw=1)
ax.text(0.5, 0.95, f"$L/R = {L/R:.2f}$", transform=ax.transAxes,
        ha="center", fontsize=11)
ax.text(0.5, -0.17, "(b) $T_a=0.8114$", transform=ax.transAxes,
        ha="center", va="top", fontsize=11)
ax.set_xlabel("$S$"); ax.set_ylabel("$P(S)$")
ax.set_xlim(0, 1)

fig.tight_layout()
fig.savefig("fig/anchor_robustness.pdf", bbox_inches="tight")
print("saved fig/anchor_robustness.pdf")
