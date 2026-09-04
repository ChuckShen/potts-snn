#!/usr/bin/env python
# coding: utf-8
"""
Train the SNN and run inference (mean similarity vs. temperature).

Reproduces the original nnetwork.py pipeline in PyTorch:
  * training pairs drawn from ordered [T_min, P1] and disordered [P2, T_max],
  * BCE loss, Adam lr=1e-4, `epochs` epochs (one homogeneous batch each),
  * inference over the full temperature range vs. anchor temperatures.

Usage:
    python train_snn.py --q 3 --L 40 --epochs 2000 --seed 0
"""
from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch

from snn import Siamese, similarity
from wolff import TC_EXACT


def _temp_list(t_min, t_max, dt):
    n = int(round((t_max - t_min) / dt)) + 1
    return [round(t_min + dt * i, 6) for i in range(n)]


def load_configs(data_dir, temps):
    """Load configs for given temperatures into float32 numpy arrays."""
    out = {}
    for T in temps:
        d = np.load(os.path.join(data_dir, f"{T:.3f}.npz"))
        out[T] = d["config"].astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=int, required=True)
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--P1", type=float, default=0.6)
    ap.add_argument("--P2", type=float, default=1.9)
    ap.add_argument("--T-min", type=float, default=0.5)
    ap.add_argument("--T-max", type=float, default=2.0)
    ap.add_argument("--dT", type=float, default=0.005)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--outdir", type=str, default=None)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"

    data_dir = args.outdir or os.path.join("data", f"q{args.q}", f"L{args.L}")
    assert os.path.isdir(data_dir), f"missing data dir: {data_dir}"

    tc = TC_EXACT[args.q]
    dt = args.dT
    ordered = _temp_list(args.T_min, args.P1, dt)
    disordered = _temp_list(args.P2, args.T_max, dt)
    all_temps = _temp_list(args.T_min, args.T_max, dt)

    print(f"q={args.q} L={args.L} Tc={tc:.4f} device={device}")
    print(f"ordered temps: {len(ordered)} ({ordered[0]:.3f}..{ordered[-1]:.3f})")
    print(f"disordered temps: {len(disordered)} ({disordered[0]:.3f}..{disordered[-1]:.3f})")

    # preload training configs (ordered and disordered, concatenated per phase)
    train_cfg = load_configs(data_dir, ordered + disordered)
    ord_temps = [t for t in ordered]
    dis_temps = [t for t in disordered]
    ord_all = np.concatenate([train_cfg[t] for t in ord_temps], axis=0)
    dis_all = np.concatenate([train_cfg[t] for t in dis_temps], axis=0)
    n_o, n_d = len(ord_all), len(dis_all)

    model = Siamese().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = torch.nn.BCELoss()

    rng = np.random.default_rng(args.seed)

    def make_batch():
        # faithful to the original: one homogeneous batch of 1000 pairs/epoch,
        # drawn from a single temperature in each phase
        phase1 = ordered if rng.integers(2) == 0 else disordered
        phase2 = ordered if rng.integers(2) == 0 else disordered
        t1 = phase1[rng.integers(len(phase1))]
        t2 = phase2[rng.integers(len(phase2))]
        x1 = train_cfg[t1].copy()
        x2 = train_cfg[t2].copy()
        rng.shuffle(x1)
        rng.shuffle(x2)
        y = (np.ones(len(x1), dtype=np.float32) if phase1 is phase2
             else np.zeros(len(x1), dtype=np.float32))
        return x1, x2, y

    model.train()
    for epoch in range(args.epochs):
        X1, X2, y = make_batch()
        t1 = torch.from_numpy(X1).to(device)
        t2 = torch.from_numpy(X2).to(device)
        yt = torch.from_numpy(y).to(device)
        opt.zero_grad()
        out = model(t1, t2)
        loss = bce(out, yt)
        loss.backward()
        opt.step()
        if (epoch + 1) % 500 == 0:
            print(f"epoch {epoch+1}/{args.epochs}  loss={loss.item():.6f}")

    # save model
    os.makedirs("trained_model", exist_ok=True)
    ckpt = f"trained_model/snn_q{args.q}_L{args.L}_seed{args.seed}.pt"
    torch.save(model.state_dict(), ckpt)
    print(f"saved {ckpt}")

    # quick discrimination check (mean S on positive and negative pairs)
    model.eval()
    with torch.no_grad():
        i = rng.integers(n_o, size=2000)
        j = rng.integers(n_o, size=2000)
        s_pos1 = similarity(model, ord_all[i], ord_all[j], device)
        j2 = rng.integers(n_d, size=2000)
        s_pos2 = similarity(model, dis_all[j], dis_all[j2], device)
        k = rng.integers(n_o, size=2000)
        l = rng.integers(n_d, size=2000)
        s_neg = similarity(model, ord_all[k], dis_all[l], device)
        pos = float(np.concatenate([s_pos1, s_pos2]).mean())
        neg = float(s_neg.mean())
    print(f"check  <S>_same={pos:.4f}  <S>_diff={neg:.4f}  "
          f"(expect ~1 and ~0)")

    # inference over full temperature range vs. anchors (snapped to the grid)
    anchors_raw = [args.T_min, tc, args.T_max]
    anchors = [min(all_temps, key=lambda t: abs(t - a)) for a in anchors_raw]
    anchor_names = [f"Ta={args.T_min:.3f}", f"Ta=Tc={anchors[1]:.4f}",
                    f"Ta={args.T_max:.3f}"]
    anchor_cfg = {a: np.load(os.path.join(data_dir, f"{a:.3f}.npz"))["config"].astype(np.float32)
                  for a in anchors}

    rows = []
    for T in all_temps:
        x = np.load(os.path.join(data_dir, f"{T:.3f}.npz"))["config"].astype(np.float32)
        row = [T]
        for a in anchors:
            s = similarity(model, x, anchor_cfg[a], device)
            row.append(float(s.mean()))
        rows.append(row)

    header = "T " + " ".join(anchor_names)
    out_txt = f"data/q{args.q}_{args.L}_{args.P1}_{args.P2}_seed{args.seed}.dat"
    np.savetxt(out_txt, np.array(rows), header=header)
    print(f"saved {out_txt}")

    # Tc estimate from crossing of S and 1-S (S=0.5), linearly interpolated
    Ts = np.array([r[0] for r in rows])
    for k, name in enumerate(anchor_names, start=1):
        s = np.array([r[k] for r in rows])
        order = np.argsort(np.abs(s - 0.5))[:2]
        t0, t1 = Ts[order]
        s0, s1 = s[order]
        if abs(s1 - s0) < 1e-12:
            cross = (t0 + t1) / 2.0
        else:
            cross = t0 + (0.5 - s0) * (t1 - t0) / (s1 - s0)
        print(f"crossing S=0.5 [{name}] -> T~{cross:.4f}  (exact {tc:.4f})")


if __name__ == "__main__":
    main()
