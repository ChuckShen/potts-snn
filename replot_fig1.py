#!/usr/bin/env python
# coding: utf-8
"""Regenerate manuscript Figure 1 (spin configurations) matching the original
manuscript style: no suptitle, panels labelled (a)-(f), L=40, periodic BC,
Wolff MC, dominant spin relabelled to 1.
Panels: (a,b,c) q=3 at T=0.5, 0.995, 2.0; (d,e,f) q=5 at T=0.5, 0.8515, 2.0.
Seeds: q=3 -> 101,102,103; q=5 -> 201,202,203."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wolff import initial_state, wolff_step, relabel_dominant, TC_EXACT

def snapshot(L, q, T, seed, eq=20000, interval=20, n_keep=1):
    rng = np.random.default_rng(seed)
    cfg = initial_state(L, q, rng)
    beta = 1.0 / T
    for _ in range(eq):
        wolff_step(cfg, beta, q, rng)
    for i in range(interval * n_keep):
        wolff_step(cfg, beta, q, rng)
    relabel_dominant(cfg, target=1)
    return cfg

panels = [
    (3, 0.5000, 101), (3, TC_EXACT[3], 102), (3, 2.0000, 103),
    (5, 0.5000, 201), (5, TC_EXACT[5], 202), (5, 2.0000, 203),
]
labels = "abcdef"
L = 40
fig, axes = plt.subplots(2, 3, figsize=(11, 7.2))
axes = axes.flatten()
for ax, (q, T, seed), lab in zip(axes, panels, labels):
    tc = TC_EXACT[q]
    if abs(T - tc) < 1e-9:
        rel = r"\approx T_c"
    else:
        rel = r"<T_c" if T < tc else r">T_c"
    cfg = snapshot(L, q, T, seed)
    ax.imshow(cfg, cmap="tab10", vmin=0, vmax=max(q - 1, 1), aspect="equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.5, -0.17, f"({lab}) $q={q}$, $T={T:.4f}" + rel + "$",
            transform=ax.transAxes, ha="center", va="top", fontsize=11)
fig.tight_layout()
fig.savefig("fig/fig1_configurations.pdf", bbox_inches="tight")
print("saved fig/fig1_configurations.pdf")
