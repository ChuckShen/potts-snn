#!/usr/bin/env python
# coding: utf-8
"""
Extract the correlation-length exponent nu from the SNN average-similarity
curves <S>(T,L) via the data-collapse method of
[J. Shen et al., "Learning phase transitions by siamese neural network",
  arXiv (2025), Sec. 3.3 / Fig. 6]:
  * for each L, compute <S>(T,L) = mean similarity between test configs at T
    and disordered anchor configs at T_a = 2.0 (same L), using the L=40-trained
    SNN (global-average-pooling encoder is size-agnostic);
  * data collapse with the scaling variable x = (T - Tc) * L^{1/nu}, finding the
    nu that minimizes the spread between the rescaled curves
    (Bhattacharjee-Seno measure, J. Phys. A 34, 6375 (2001)).

Expected: q=2 -> nu = 1,  q=3 -> nu = 5/6.

Usage:
    python snn_nu_collapse.py --q 2
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from snn import Siamese, similarity
from wolff import TC_EXACT


def load_model(q, L, seed=0, device="cuda"):
    # size-invariant single model trained on all lattice sizes (DP-paper style)
    model = Siamese().to(device)
    model.load_state_dict(torch.load(
        f"trained_model/snn_nu_q{q}_mixed_seed{seed}.pt", map_location=device))
    model.eval()
    return model


def snn_curves(q, Ls, device):
    """Return {L: (T[], <S>[])} over ALL temperatures available in data/q{q}/L{L}
    (training window [0.5,0.6] and [1.9,2.0] + near-Tc scan), using the
    per-size-trained SNN."""
    out = {}
    for L in Ls:
        d = f"data/q{q}/L{L}"
        model = load_model(q, L, device=device)
        anchor = np.load(f"{d}/anchor_2.0.npz")["config"].astype(np.float32)
        temps, means = [], []
        for f in sorted(os.listdir(d)):
            if not (f.endswith(".npz") and not f.startswith("anchor")):
                continue
            T = float(f[:-4])
            cfg = np.load(f"{d}/{f}")["config"].astype(np.float32)
            idx = np.arange(len(cfg)) % len(anchor)
            s = similarity(model, cfg, anchor[idx], device)
            temps.append(T)
            means.append(s.mean())
        T_arr = np.array(temps); M_arr = np.array(means)
        o = np.argsort(T_arr)
        out[L] = (T_arr[o], M_arr[o])
        print(f"  q={q} L={L}: {len(temps)} temps, <S> range "
              f"[{M_arr[o][0]:.3f}, {M_arr[o][-1]:.3f}]", flush=True)
    return out


def collapse_quality(nu, tc, data, x_grid=120):
    """Bhattacharjee-Seno-style spread over the common x-interval."""
    xs, ys = [], []
    for L, (T, S) in data.items():
        x = (T - tc) * (L ** (1.0 / nu))
        o = np.argsort(x)
        xs.append(x[o]); ys.append(S[o])
    x_min = max(x.min() for x in xs)
    x_max = min(x.max() for x in xs)
    if x_min >= x_max:
        return 1e9, None
    xg = np.linspace(x_min, x_max, x_grid)
    curves = np.array([np.interp(xg, x, y) for x, y in zip(xs, ys)])
    spread = float(np.mean(np.std(curves, axis=0)))
    return spread, xg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=int, required=True, choices=[2, 3])
    ap.add_argument("--Ls", type=str, default="16,32,64,128")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    tc = TC_EXACT[args.q]
    Ls = [int(x) for x in args.Ls.split(",")]
    device = args.device if torch.cuda.is_available() else "cpu"

    data = snn_curves(args.q, Ls, device)

    from scipy.optimize import minimize_scalar
    best = None
    for n0 in [0.7, 1.0, 1.3]:
        res = minimize_scalar(lambda n: collapse_quality(n, tc, data)[0],
                              bounds=(0.4, 1.6), method="bounded", options={"xatol": 1e-3})
        if best is None or res.fun < best.fun:
            best = res
    nu = best.x
    q0 = best.fun
    nu_lo = minimize_scalar(lambda n: abs(collapse_quality(n, tc, data)[0] - 2 * q0),
                            bounds=(0.4, nu), method="bounded").x
    nu_hi = minimize_scalar(lambda n: abs(collapse_quality(n, tc, data)[0] - 2 * q0),
                            bounds=(nu, 1.6), method="bounded").x
    exact = 1.0 if args.q == 2 else 5.0 / 6.0
    print(f"q={args.q}: nu = {nu:.3f} (+{nu_hi-nu:.3f}/-{nu-nu_lo:.3f})  "
          f"(exact nu = {exact:.4f})  spread={q0:.4f}")
    np.save(f"data/snn_collapse_q{args.q}.npy",
            {"nu": nu, "nu_lo": nu_lo, "nu_hi": nu_hi,
             "Tc": tc, "data": {str(L): v for L, v in data.items()}},
            allow_pickle=True)


if __name__ == "__main__":
    main()
