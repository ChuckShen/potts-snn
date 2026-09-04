#!/usr/bin/env python
# coding: utf-8
"""
Interface-tension FSS from SNN similarity histograms.

At the equal-height temperature we measure the peak-to-valley ratio of P(S):
    Pmax / Pmin ~ exp[ 2 sigma L ]   (2D, D=2)
so that
    sigma_eff(L) = ln(Pmax/Pmin) / (2L).

Temperature selection uses the RAW histograms (min |left-right|, i.e. the
equal-height point consistent with the response figures); sigma_eff is then
computed from 5-bin-smoothed histograms (to obtain a robust valley estimate;
the raw valley is empty for the strongest first-order case, e.g. q=8, L=64).

For a first-order transition sigma -> const > 0, for a continuous (marginal
q=4) transition sigma -> 0 as L -> infinity.  Uses the L=40-trained SNN
(size-agnostic global-average-pooling encoder) for all L.

Usage:
    python interface_tension.py
"""
from __future__ import annotations

import os

import numpy as np
import torch

from snn import Siamese, similarity
from wolff import TC_EXACT


def load_model(q, seed=0, device="cuda"):
    model = Siamese().to(device)
    model.load_state_dict(torch.load(f"trained_model/snn_q{q}_L40_seed{seed}.pt",
                                     map_location=device))
    model.eval()
    return model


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


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    q_Ls = {4: [16, 32, 64, 128], 5: [16, 32, 64], 6: [16, 32, 64], 8: [16, 32, 64]}
    results = {}

    for q, Ls in q_Ls.items():
        model = load_model(q, device=device)
        tc = TC_EXACT[q]
        results[q] = {}
        for L in Ls:
            histdir = f"data/q{q}/L{L}/hist"
            anchor = np.load(f"{histdir}/2.0000.npz")["config"].astype(np.float32)
            files = [f for f in os.listdir(histdir) if f.endswith(".npz")
                     and not f.startswith("2.0000")]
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
            sl_arr = np.array(sl_arr); sr_arr = np.array(sr_arr)
            sv_arr = np.array(sv_arr)
            # equal-height temperature: discrete argmin of |left-right| on the
            # raw histograms (0.0001 grid is fine enough; avoids interpolation bugs)
            i_eq = int(np.argmin(np.abs(rl_arr - rr_arr)))
            t_eq = temps[i_eq]
            # sigma from SMOOTHED histograms at the equal-height temperature
            pmax = max(sl_arr[i_eq], sr_arr[i_eq])
            pmin = sv_arr[i_eq]
            sigma = np.log(pmax / pmin) / (2 * L)
            results[q][L] = {"t_eq": t_eq, "sigma": sigma,
                             "pmax": pmax, "pmin": pmin,
                             "left": sl_arr[i_eq], "right": sr_arr[i_eq]}
            print(f"q={q} L={L}: T_eq={t_eq:.4f}  sigma_eff={sigma:.5f}  "
                  f"(Pmax/Pmin={pmax/pmin:.1f})")

    rows = []
    for q, d in results.items():
        for L, r in d.items():
            rows.append([q, L, r["t_eq"], r["sigma"], r["pmax"], r["pmin"]])
    np.savetxt("data/interface_tension_summary.dat",
               np.array(rows),
               header="q L T_eq sigma_eff Pmax Pmin")
    print("saved data/interface_tension_summary.dat")


if __name__ == "__main__":
    main()
