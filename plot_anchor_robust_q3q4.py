#!/usr/bin/env python
# coding: utf-8
"""R1 comment 9: robustness of the similarity distribution P(S) against anchor
choice near T_c, for q=3 (continuous) vs the marginal q=4 (continuous with log
corrections), in parallel.

Fixed test configurations at each q's equal-height temperature
(q=3: T=Tc=0.9950; q=4: T=Tc=0.9102, 10000 configs); anchors drawn from
T_a = 0.5 (deep ordered), T_a = T_c, T_a = 2.0 (deep disordered).
The full scan (including T_c +/- 0.01, 0.02) is printed for the response table.

Key message: deep single-phase anchors give a stable weak-bimodal P(S) with
Pmax/Pmin ~ O(10) (no first-order growth); anchors placed inside the critical
region collapse P(S) to a single peak, for q=3 AND q=4 alike - i.e. this is a
general property of the method (anchor self-similarity at criticality), not a
q=4-specific instability from the marginal log corrections.
"""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from snn import Siamese, similarity
from wolff import TC_EXACT

device = "cuda" if torch.cuda.is_available() else "cpu"


def hist_features(scores, n_bins=100):
    hist, edges = np.histogram(scores, bins=n_bins, range=(0, 1), density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    left = hist[centers < 0.5].max()
    right = hist[centers > 0.5].max()
    valley = hist[(centers > 0.25) & (centers < 0.75)].min()
    return centers, hist, left, right, valley


def scan(q, testT, ta_list):
    """Return {tag: (centers, sm, left, right, valley)} for anchors in ta_list."""
    m = Siamese().to(device)
    m.load_state_dict(torch.load(f"trained_model/snn_q{q}_L40_seed0.pt",
                                 map_location=device))
    m.eval()
    d = f"data/q{q}/L40"
    test = np.load(f"{d}/hist/{testT:.4f}.npz")["config"].astype(np.float32)
    out = {}
    print(f"q={q}  test T={testT:.4f}")
    print(f"{'T_a':>8} {'L':>6} {'R':>6} {'valley':>7} {'L/R':>6} {'Pmax/Pmin':>10}")
    for tag in ta_list:
        anc = np.load(f"{d}/{tag}.npz")["config"].astype(np.float32)
        idx = np.arange(len(test)) % len(anc)
        s = similarity(m, test, anc[idx], device)
        centers, sm, lf, rt, vl = hist_features(s)
        out[tag] = (centers, sm, lf, rt, vl)
        lr = lf / rt if rt > 0 else np.inf
        pmr = max(lf, rt) / vl if vl > 0 else np.inf
        print(f"{tag:>8} {lf:6.3f} {rt:6.3f} {vl:7.3f} {lr:6.2f} {pmr:10.1f}")
    return out


def plot_q(ax, data, tag):
    centers, sm, lf, rt, vl = data[tag]
    ax.bar(centers, sm, width=0.01, align="center", color="skyblue",
           edgecolor="black")
    ax.axvline(0.5, color="k", ls=":", lw=1)
    lr = lf / rt if rt > 0 else np.inf
    pmr = max(lf, rt) / vl if vl > 0 else np.inf
    ax.text(0.5, 0.95,
            f"$L/R={lr:.2f}$,  $P_{{\\max}}/P_{{\\min}}={pmr:.1f}$",
            transform=ax.transAxes, ha="center", va="top", fontsize=10)
    ax.set_xlabel("$S$")
    ax.set_ylabel("$P(S)$")
    ax.set_xlim(0, 1)


q3 = scan(3, 0.9950, ["0.500", "0.950", "0.985", "0.995", "1.005", "2.000"])
q4 = scan(4, 0.9102, ["0.500", "0.850", "0.900", "0.910", "0.920", "2.000"])

fig, axes = plt.subplots(2, 4, figsize=(17.5, 7.8),
                         gridspec_kw={"hspace": 0.35})
axes = axes.flatten()
blabels = "abcdefgh"

cols = [("0.500", r"$T_a=0.5$ (deep ordered)"),
        ("0.950", r"$T_a=0.95$ (near-critical, $<T_c$)"),
        ("0.995", r"$T_a=T_c$"),
        ("2.000", r"$T_a=2.0$ (deep disordered)")]
for j, (tag, ta_label) in enumerate(cols):
    plot_q(axes[j], q3, tag)
    axes[j].text(0.5, -0.17, f"({blabels[j]}) $q=3$, {ta_label}",
                 transform=axes[j].transAxes, ha="center", va="top",
                 fontsize=9)

cols4 = [("0.500", r"$T_a=0.5$ (deep ordered)"),
         ("0.850", r"$T_a=0.85$ (near-critical, $<T_c$)"),
         ("0.910", r"$T_a=T_c$"),
         ("2.000", r"$T_a=2.0$ (deep disordered)")]
for j, (tag, ta_label) in enumerate(cols4):
    plot_q(axes[4 + j], q4, tag)
    axes[4 + j].text(0.5, -0.17, f"({blabels[4 + j]}) $q=4$, {ta_label}",
                     transform=axes[4 + j].transAxes, ha="center", va="top",
                     fontsize=9)

fig.savefig("fig/anchor_robust_q3_q4.pdf", bbox_inches="tight")
print("saved fig/anchor_robust_q3_q4.pdf")
