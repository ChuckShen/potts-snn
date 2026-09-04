#!/usr/bin/env python
# coding: utf-8
"""
Interface-tension sigma_eff(L) averaged over 5 SNN training seeds (error bars).

Usage:
    python interface_tension_seeds.py
"""
from __future__ import annotations

import os

import numpy as np
import torch

from snn import Siamese, similarity
from wolff import TC_EXACT


def hist_features(scores, n_bins=100):
    hist, edges = np.histogram(scores, bins=n_bins, range=(0, 1), density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    sm = np.convolve(hist, np.ones(5) / 5, mode="same")
    rl = hist[centers < 0.5].max()                       # raw left  (T_eq)
    rr = hist[centers > 0.5].max()                       # raw right (T_eq)
    sl = sm[centers < 0.5].max()                         # smooth left  (sigma)
    sr = sm[centers > 0.5].max()                         # smooth right (sigma)
    sv = sm[(centers > 0.25) & (centers < 0.75)].min()   # smooth valley (sigma)
    # floor the valley at the 1-count resolution of N samples (documented lower
    # bound when the true valley is below resolution, e.g. q=8, L=64)
    floor = 1.0 / (len(scores) * (1.0 / n_bins))
    sv = max(sv, floor)
    return rl, rr, sl, sr, sv


def sigma_for(q, L, model, device):
    histdir = f"data/q{q}/L{L}/hist"
    anchor = np.load(f"{histdir}/2.0000.npz")["config"].astype(np.float32)
    files = sorted(f for f in os.listdir(histdir) if f.endswith(".npz")
                   and not f.startswith("2.0000"))
    temps = sorted(float(f[:-4]) for f in files)
    rl_arr, rr_arr, sl_arr, sr_arr, sv_arr = [], [], [], [], []
    for T in temps:
        cfg = np.load(f"{histdir}/{T:.4f}.npz")["config"].astype(np.float32)
        idx = np.arange(len(cfg)) % len(anchor)
        s = similarity(model, cfg, anchor[idx], device)
        rl, rr, sl, sr, sv = hist_features(s)
        rl_arr.append(rl); rr_arr.append(rr)
        sl_arr.append(sl); sr_arr.append(sr); sv_arr.append(sv)
    rl_arr = np.array(rl_arr); rr_arr = np.array(rr_arr)
    sl_arr = np.array(sl_arr); sr_arr = np.array(sr_arr); sv_arr = np.array(sv_arr)
    # equal-height temperature: discrete argmin on raw histograms
    i = int(np.argmin(np.abs(rl_arr - rr_arr)))
    pmax = max(sl_arr[i], sr_arr[i]); pmin = sv_arr[i]
    return np.log(pmax / pmin) / (2 * L)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    q_Ls = {4: [16, 32, 64, 128], 5: [16, 32, 64], 6: [16, 32, 64], 8: [16, 32, 64]}
    seeds = [0, 1, 2, 3, 4]

    rows = []
    for q, Ls in q_Ls.items():
        for L in Ls:
            sigmas = []
            for seed in seeds:
                model = Siamese().to(device)
                model.load_state_dict(torch.load(
                    f"trained_model/snn_q{q}_L40_seed{seed}.pt", map_location=device))
                model.eval()
                sigmas.append(sigma_for(q, L, model, device))
            sigmas = np.array(sigmas)
            print(f"q={q} L={L}: sigma_eff = {sigmas.mean():.5f} +/- {sigmas.std():.5f}")
            rows.append([q, L, sigmas.mean(), sigmas.std()])
    np.savetxt("data/interface_tension_seeds.dat", np.array(rows),
               header="q L sigma_mean sigma_std")


if __name__ == "__main__":
    main()
