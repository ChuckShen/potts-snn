#!/usr/bin/env python
# coding: utf-8
"""Generate a large number of configurations at specific temperatures for the
SNN similarity histogram (10,000 independent configs, as in the paper).

Usage:
    python gen_hist.py --q 6 --L 40 --temps 0.8050,0.8087,0.8088,0.8089,0.8090,0.8120 \
                       --anchor 2.0 --n-configs 10000 --n-jobs 32
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
from joblib import Parallel, delayed

from wolff import initial_state, wolff_step, relabel_dominant


def run_one(L, q, T, eq, mc, interval, seed):
    beta = 1.0 / T
    rng = np.random.default_rng(seed)
    config = initial_state(L, q, rng)
    for _ in range(eq):
        wolff_step(config, beta, q, rng)
    n = mc // interval
    configs = np.empty((n, L, L), dtype=np.uint8)
    k = 0
    for i in range(mc):
        wolff_step(config, beta, q, rng)
        if i % interval == 0:
            configs[k] = config
            relabel_dominant(configs[k], target=1)
            k += 1
    return T, configs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=int, required=True)
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--temps", type=str, required=True,
                    help="comma-separated test temperatures")
    ap.add_argument("--anchor", type=float, default=2.0)
    ap.add_argument("--n-configs", type=int, default=10000)
    ap.add_argument("--eq", type=int, default=5000)
    ap.add_argument("--interval", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=99999)
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--outdir", type=str, default=None)
    args = ap.parse_args()

    temps = [float(t) for t in args.temps.split(",")]
    mc = args.n_configs * args.interval

    outdir = args.outdir or os.path.join("data", f"q{args.q}", f"L{args.L}", "hist")
    os.makedirs(outdir, exist_ok=True)

    tasks = [(args.anchor, "anchor")] + [(t, "test") for t in temps]

    print(f"q={args.q} L={args.L} n_configs={args.n_configs} mc={mc} out={outdir}")

    def job(i, T):
        path = os.path.join(outdir, f"{T:.4f}.npz")
        if os.path.exists(path):
            return T
        seed = args.seed_base + i
        T_, configs = run_one(args.L, args.q, T, args.eq, mc, args.interval, seed)
        np.savez_compressed(path, config=configs)
        return T_

    t0 = time.time()
    Parallel(n_jobs=args.n_jobs)(delayed(job)(i, T) for i, (T, _) in enumerate(tasks))
    print(f"done in {time.time() - t0:.1f}s -> {outdir}")


if __name__ == "__main__":
    main()
