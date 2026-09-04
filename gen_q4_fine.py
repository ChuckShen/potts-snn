#!/usr/bin/env python
# coding: utf-8
"""Generate fine (dT=0.001) near-Tc configurations for q=4 at L=16,32,64,128,
so the q=4 FSS figure can be placed at the exact equal-height temperatures.

Usage:
    python gen_q4_fine.py
"""
from __future__ import annotations

import os
import time

import numpy as np
from joblib import Parallel, delayed

from wolff import TC_EXACT, initial_state, wolff_step, relabel_dominant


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
    return configs


def main():
    q, Ls = 4, [64, 128]
    eq, interval, n_configs = 5000, 20, 10000
    mc = n_configs * interval
    n_jobs = 32
    seed_base = 666501
    dt, half = 0.001, 0.03
    tc = TC_EXACT[q]
    temps = [round(tc - half + dt * i, 4) for i in range(int(2 * half / dt) + 1)]

    for L in Ls:
        outdir = f"data/q{q}/L{L}/hist"
        todo = [T for T in temps if not os.path.exists(f"{outdir}/{T:.4f}.npz")]
        if not todo:
            continue
        print(f"q={q} L={L}: {len(todo)} fine temps -> {outdir}", flush=True)
        t0 = time.time()

        def job(i, T):
            cfg = run_one(L, q, T, eq, mc, interval, seed_base + i)
            np.savez_compressed(f"{outdir}/{T:.4f}.npz", config=cfg)

        Parallel(n_jobs=n_jobs)(delayed(job)(i, T) for i, T in enumerate(todo))
        print(f"  done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
