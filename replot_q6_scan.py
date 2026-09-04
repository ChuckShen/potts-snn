#!/usr/bin/env python
# coding: utf-8
"""Regenerate fig/q6_L40_fig6.pdf — the q=6, L=40 temperature-scan figure for
R1 comment 4, using the CURRENT seed0 model.  Histogram panels (a)--(f) bracket
the equal-height temperature T_eq = 0.8114 (raw-histogram min|L-R| criterion);
panel (g) quantifies the sensitivity using the same raw peak heights."""
import numpy as np
import torch
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from snn import Siamese, similarity

device = "cuda" if torch.cuda.is_available() else "cpu"

def hist(scores):
    h, e = np.histogram(scores, bins=100, range=(0, 1), density=True)
    c = 0.5 * (e[:-1] + e[1:])
    return c, h

model = Siamese().to(device)
model.load_state_dict(torch.load("trained_model/snn_q6_L40_seed0.pt",
                                 map_location=device))
model.eval()
d = "data/q6/L40/hist"
anchor = np.load(f"{d}/2.0000.npz")["config"].astype(np.float32)

Teq = 0.8114
panels = [0.8076, 0.8090, 0.8100, 0.8114, 0.8120, 0.8140]

fig = plt.figure(figsize=(15, 7.0), constrained_layout=True)
gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.30])
hist_axes = [fig.add_subplot(gs[i // 3, i % 3]) for i in range(6)]

# ---- histogram panels (a)--(f) ----
for k, (ax, T) in enumerate(zip(hist_axes, panels)):
    cfg = np.load(f"{d}/{T:.4f}.npz")["config"].astype(np.float32)
    idx = np.arange(len(cfg)) % len(anchor)
    c, sm = hist(similarity(model, cfg, anchor[idx], device))
    ax.bar(c, sm, width=0.01, align="center", color="skyblue",
           edgecolor="black")
    l = sm[c < 0.5].max(); r = sm[c > 0.5].max()
    ax.set_xlim(0, 1)
    ax.set_title(f"({'abcdef'[k]}) $T={T:.4f}$, L/R={l/r:.2f}", fontsize=10)
    if k // 3 == 0:                     # top row: hide x ticks/label
        ax.set_xticks([])
    else:
        ax.set_xlabel("$S$")
    if k % 3 == 0:
        ax.set_ylabel("$P(S)$")

# ---- quantitative data (RAW peak heights; criterion min|L-R|) ----
Ts, Ls, Rs = [], [], []
for f in sorted(os.listdir(d)):
    if not f.endswith(".npz") or f.startswith("2.0000"):
        continue
    T = float(f[:-4])
    if not (0.8076 <= T <= 0.8170):
        continue
    cfg = np.load(f"{d}/{T:.4f}.npz")["config"].astype(np.float32)
    idx = np.arange(len(cfg)) % len(anchor)
    s = similarity(model, cfg, anchor[idx], device)
    h, e = np.histogram(s, bins=100, range=(0, 1), density=True)
    c = 0.5 * (e[:-1] + e[1:])
    Ts.append(T); Ls.append(h[c < 0.5].max()); Rs.append(h[c > 0.5].max())
Ts = np.array(Ts); Ls = np.array(Ls); Rs = np.array(Rs)
LR = Ls / Rs

ax_g1 = fig.add_subplot(gs[0, 3])
ax_g2 = fig.add_subplot(gs[1, 3], sharex=ax_g1)
for ax in (ax_g1, ax_g2):
    ax.axvline(Teq, color="k", ls=":", lw=1)
    ax.axvspan(Teq - 1e-3, Teq + 1e-3, color="gray", alpha=0.15)
ax_g1.set_title("(g)", fontsize=10)
ax_g1.plot(Ts, Ls, "o-", ms=3, color="tab:blue", lw=1, label="Left peak $L$")
ax_g1.plot(Ts, Rs, "o-", ms=3, color="tab:red", lw=1, label="Right peak $R$")
ax_g1.set_yscale("log")
ax_g1.set_ylabel("peak height")
ax_g1.legend(fontsize=9, loc="upper right", framealpha=0.9)
ax_g1.set_ylim(0.3, 200)
ax_g1.set_xticks([])
ax_g2.plot(Ts, LR, "o-", ms=3, color="tab:green", lw=1)
ax_g2.axhline(1.0, color="gray", ls="--", lw=1)
ax_g2.set_yscale("log")
ax_g2.set_ylabel(r"$L/R$")
ax_g2.set_xlabel("$T$")
ax_g2.set_ylim(0.05, 100)

fig.savefig("fig/q6_L40_fig6.pdf", bbox_inches="tight")
print("saved fig/q6_L40_fig6.pdf")

# ---- objective overlap check of axes bounding boxes ----
fig.canvas.draw()
boxes = [ax.get_position() for ax in [*hist_axes, ax_g1, ax_g2]]
noverlap = True
for i in range(len(boxes)):
    for j in range(i + 1, len(boxes)):
        b0, b1 = boxes[i], boxes[j]
        ox = min(b0.x1, b1.x1) - max(b0.x0, b1.x0)
        oy = min(b0.y1, b1.y1) - max(b0.y0, b1.y0)
        if ox > 1e-4 and oy > 1e-4:
            noverlap = False
            print(f"OVERLAP between subplot {i} and {j}: {ox:.4f}x{oy:.4f}")
print("axes bbox overlap: NONE" if noverlap else "axes bbox overlap FOUND")
i_min = int(np.argmin(np.abs(Ls - Rs)))
print(f"raw |L-R| argmin -> T={Ts[i_min]:.4f} "
      f"(L={Ls[i_min]:.2f} R={Rs[i_min]:.2f} L/R={LR[i_min]:.2f})")
