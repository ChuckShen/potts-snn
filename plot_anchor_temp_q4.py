#!/usr/bin/env python
# coding: utf-8
"""R1 comment 9 figure v3: anchor-temperature analysis for q=4 (parallel to q=3,
manuscript Fig.4). 2x3 panels (a)-(f): top q=3, bottom q=4; columns Ta=0.5, 2.0, Tc.
- legend on every panel
- black dashed line = theoretical Tc
- (a)(b)(d)(e): zoomed inset on the <S> vs 1-<S> crossing, red text with the
  SNN critical value (T where <S>=0.5)
- (c)(f) Ta=Tc: only <S>, critical value = peak, red text
Labels below each panel."""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from snn import Siamese, similarity
from wolff import TC_EXACT

device = "cuda" if torch.cuda.is_available() else "cpu"

def model(q):
    m = Siamese().to(device)
    m.load_state_dict(torch.load(f"trained_model/snn_q{q}_L40_seed0.pt",
                                 map_location=device))
    m.eval()
    return m

def curve(q, m, Ta):
    d = f"data/q{q}/L40"
    tc = TC_EXACT[q]
    grid = 0.5 if Ta == 0.5 else (2.0 if Ta == 2.0 else round(tc, 3))
    anchor = np.load(f"{d}/{grid:.3f}.npz")["config"].astype(np.float32)
    ts, ss = [], []
    for f in sorted(os.listdir(d)):
        if not f.endswith(".npz"):
            continue
        T = float(f[:-4])
        cfg = np.load(f"{d}/{f}")["config"].astype(np.float32)
        idx = np.arange(len(cfg)) % len(anchor)
        ss.append(similarity(m, cfg, anchor[idx], device).mean())
        ts.append(T)
    o = np.argsort(ts)
    return np.array(ts)[o], np.array(ss)[o]

def crossing(T, S):
    """T where S crosses 0.5 (the <S>=1-<S> crossing), by linear interpolation."""
    d = S - 0.5
    for i in range(len(T) - 1):
        if d[i] * d[i + 1] <= 0:
            t0, t1 = T[i], T[i + 1]
            s0, s1 = d[i], d[i + 1]
            return t0 + (0 - s0) * (t1 - t0) / (s1 - s0)
    return np.nan

if __name__ == "__main__":
    panels = [(3, 0.5), (3, 2.0), (3, "Tc"), (4, 0.5), (4, 2.0), (4, "Tc")]
    labels = "abcdef"
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8),
                             gridspec_kw={"hspace": 0.35})
    axes = axes.flatten()
    for k, (q, Ta) in enumerate(panels):
        m = model(q)
        tc = TC_EXACT[q]
        T, S = curve(q, m, Ta)
        ax = axes[k]
        ax.plot(T, S, "-", lw=1.4, color="C0", label=r"$\langle S\rangle$")
        if Ta == "Tc":
            ipk = int(np.argmax(S))
            tc_snn = T[ipk]
            ax.plot(T[ipk], S[ipk], "o", color="C3", ms=6)
            ax.plot(T, S, "-", lw=1.4, color="C0")  # only S
            ax.annotate(r"$T_c^{\mathrm{SNN}}=%.4f$" % tc_snn,
                        xy=(tc_snn, S[ipk]), xycoords="data",
                        xytext=(0.95, 0.55), textcoords="axes fraction",
                        ha="right", va="bottom",
                        fontsize=9, color="C3",
                        arrowprops=dict(arrowstyle="->", color="C3", lw=1))
        else:
            ax.plot(T, 1 - S, "-", lw=1.4, color="C1", label=r"$1-\langle S\rangle$")
            tc_snn = crossing(T, S)
            # mark crossing point
            idx = int(np.argmin(np.abs(T - tc_snn)))
            ax.plot(tc_snn, 0.5, "o", color="C3", ms=6, zorder=5)
            # zoomed inset on the <S>/1-<S> crossing region (true local zoom)
            hw = 0.10                  # half-width in T around the crossing
            axin = ax.inset_axes([0.562, 0.50, 0.326, 0.43])
            axin.plot(T, S, "-", color="C0", lw=1.3)
            axin.plot(T, 1 - S, "-", color="C1", lw=1.3)
            axin.axhline(0.5, color="k", ls=":", lw=0.8)
            axin.axvline(tc_snn, color="C3", ls="--", lw=0.8)
            axin.plot(tc_snn, 0.5, "o", color="C3", ms=4)
            axin.set_xlim(tc_snn - hw, tc_snn + hw)
            axin.set_ylim(0.38, 0.62)
            axin.set_xticks([])
            axin.set_yticks([])
            # short straight arrow from the crossing to the inset corner
            ax.annotate("", xy=(0.575, 0.55), xycoords="axes fraction",
                        xytext=(tc_snn, 0.5), textcoords="data",
                        arrowprops=dict(arrowstyle="-|>", color="C3", lw=1.4,
                                        shrinkA=6, shrinkB=4),
                        zorder=12)
            # red text below the inset
            ax.text(0.98, 0.33, r"$T_c^{\mathrm{SNN}}=%.4f$" % tc_snn,
                    transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=10, color="C3")
        ax.axvline(tc, color="k", ls="--", lw=1)
        ax.set_xlabel("$T$")
        if k % 3 == 0:
            ax.set_ylabel("similarity")
        if Ta == "Tc":
            ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.20))
        else:
            ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.10))
        ta = r"$T_a=0.5$" if Ta == 0.5 else (r"$T_a=2.0$" if Ta == 2.0 else r"$T_a=T_c$")
        ax.text(0.5, -0.17, f"({labels[k]}) $q={q}$, {ta}",
                transform=ax.transAxes, ha="center", va="top", fontsize=11)
    fig.savefig("fig/anchor_temperature_q3_q4.pdf", bbox_inches="tight")
    print("saved fig/anchor_temperature_q3_q4.pdf")
