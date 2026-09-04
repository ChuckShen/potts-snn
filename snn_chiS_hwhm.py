#!/usr/bin/env python
# coding: utf-8
"""
SNN chi_S (similarity-susceptibility) HWHM method for the correlation-length
exponent nu, following the approach of the earlier SNN/DP study
(Documents/4_a_snn_exponents/compute_siamese_chiS_exact.py + HWHM FSS).

For each (q, L, T):
    e_i  = normalized encoder features of the N configs at temperature T
    G    = e e^T            (all-pairs cosine similarities)
    Ec   = mean off-diagonal of G
    Ec2  = mean of off-diagonal squared of G
    chi_S = (N/4) (Ec2 - Ec^2)         (self-similarity susceptibility)

chi_S(T,L) is a peak-shaped curve.  Its half-width-at-half-maximum (HWHM)
scales as HWHM(L) ~ L^{-1/nu};  fitting HWHM = a L^{-1/nu} gives nu.

Usage:
    python snn_chiS_hwhm.py --q 2
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from snn import Siamese


def chiS_at_T(model, cfg, device, bs=1024):
    """Return chi_S for the N configs in cfg (all-pairs cosine similarity)."""
    feats = []
    with torch.no_grad():
        for a in range(0, len(cfg), bs):
            x = torch.from_numpy(cfg[a:a + bs]).float().to(device)
            feats.append(model.encoder(x).cpu().numpy())
    e = np.concatenate(feats)
    en = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
    G = en @ en.T
    N = G.shape[0]
    Ec = (G.sum() - N) / (N * (N - 1.0))
    Ec2 = (np.square(G).sum() - N) / (N * (N - 1.0))
    return float((N / 4.0) * (Ec2 - Ec * Ec))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=int, required=True, choices=[2, 3])
    ap.add_argument("--Ls", type=str, default="16,32,64,128")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    Ls = [int(x) for x in args.Ls.split(",")]
    device = args.device if torch.cuda.is_available() else "cpu"

    model = Siamese().to(device)
    model.load_state_dict(torch.load(
        f"trained_model/snn_nu_q{args.q}_mixed_seed{args.seed}.pt",
        map_location=device))
    model.eval()

    results = {}
    for L in Ls:
        d = f"data/q{args.q}/L{L}"
        temps, chis = [], []
        for f in sorted(os.listdir(d)):
            if not (f.endswith(".npz") and not f.startswith("anchor")):
                continue
            T = float(f[:-4])
            cfg = np.load(f"{d}/{f}")["config"].astype(np.float32)
            chi = chiS_at_T(model, cfg, device)
            temps.append(T); chis.append(chi)
        o = np.argsort(temps)
        results[L] = (np.array(temps)[o], np.array(chis)[o])
        T_arr, chi = results[L]
        i = int(np.argmax(chi))
        print(f"  q={args.q} L={L}: peak chi_S at T={T_arr[i]:.4f}, "
              f"chi_max={chi[i]:.2f}  ({len(temps)} temps)", flush=True)

    np.save(f"data/snn_chis_q{args.q}.npy", results, allow_pickle=True)
    print(f"saved data/snn_chis_q{args.q}.npy")


if __name__ == "__main__":
    main()
