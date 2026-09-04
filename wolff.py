#!/usr/bin/env python
# coding: utf-8
"""
Vectorized Wolff cluster algorithm for the 2D q-state Potts model.

Reimplemented from the original (TF1-era) potts_wolff.py, but:
  * pure numpy (no TensorFlow),
  * cluster growth is vectorized via np.roll "layers" (BFS over the
    independently activated-bond subgraph, which is exactly Wolff),
  * spins stored as uint8 in {0, ..., q-1}.

Hamiltonian: H = -J * sum_<i,j> delta(sigma_i, sigma_j),  with J = k_B = 1.
"""
from __future__ import annotations

import numpy as np

# Exact critical temperatures T_c = 1 / ln(1 + sqrt(q)).
TC_EXACT = {
    2: 1.0 / np.log(1.0 + np.sqrt(2.0)),
    3: 1.0 / np.log(1.0 + np.sqrt(3.0)),
    4: 1.0 / np.log(1.0 + np.sqrt(4.0)),
    5: 1.0 / np.log(1.0 + np.sqrt(5.0)),
    6: 1.0 / np.log(1.0 + np.sqrt(6.0)),
    8: 1.0 / np.log(1.0 + np.sqrt(8.0)),
}


def initial_state(L: int, q: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Random initial configuration (spin states in {0, ..., q-1})."""
    if rng is None:
        rng = np.random.default_rng()
    return rng.integers(0, q, size=(L, L)).astype(np.uint8)


def wolff_step(config: np.ndarray, beta: float, q: int,
               rng: np.random.Generator | None = None) -> None:
    """One Wolff cluster flip, applied in place.

    The cluster is grown layer-by-layer (simultaneous BFS) over the
    same-spin lattice graph, activating each bond independently with
    probability p_add = 1 - exp(-beta).  This produces the same cluster
    distribution as the sequential random-pocket Wolff update.
    """
    if rng is None:
        rng = np.random.default_rng()
    L = config.shape[0]
    p_add = 1.0 - np.exp(-beta)
    # P(a site joins) given k activated bonds: 1 - (1 - p_add)^k, k in 0..4.
    p_join = np.array([0.0, p_add, 1.0 - (1.0 - p_add) ** 2,
                       1.0 - (1.0 - p_add) ** 3,
                       1.0 - (1.0 - p_add) ** 4])

    i0 = rng.integers(L)
    j0 = rng.integers(L)
    seed_spin = config[i0, j0]

    same = config == seed_spin
    cluster = np.zeros((L, L), dtype=bool)
    cluster[i0, j0] = True
    frontier = cluster.copy()

    shifts = ((1, 0), (-1, 0), (0, 1), (0, -1))
    while frontier.any():
        k = np.zeros((L, L), dtype=np.int8)
        for di, dj in shifts:
            k += np.roll(np.roll(frontier, di, axis=0), dj, axis=1)
        cand = same & ~cluster & (k > 0)
        new_frontier = cand & (rng.random((L, L)) < p_join[k])
        cluster |= new_frontier
        frontier = new_frontier

    new_spin = rng.integers(q - 1)
    if new_spin >= seed_spin:
        new_spin += 1
    config[cluster] = new_spin


def energy(config: np.ndarray, J: float = 1.0) -> float:
    """Total energy E = -J * sum_<i,j> delta(sigma_i, sigma_j)."""
    e_right = np.sum(config == np.roll(config, -1, axis=1))
    e_down = np.sum(config == np.roll(config, -1, axis=0))
    return -J * float(e_right + e_down)


def energy_per_site(config: np.ndarray, J: float = 1.0) -> float:
    return energy(config, J) / config.size


def order_parameter(config: np.ndarray, q: int) -> float:
    """Potts order parameter m = (q * N_max - N) / ((q - 1) * N) in [0, 1]."""
    N = config.size
    counts = np.bincount(config.ravel(), minlength=q)
    N_max = counts.max()
    return float(q * N_max - N) / ((q - 1) * N)


def relabel_dominant(config: np.ndarray, target: int = 1) -> np.ndarray:
    """Relabel the most common spin to `target` (in place).

    This matches the original potts_wolff.py preprocessing: it fixes the
    ordered phase to a single label so that configurations at different
    temperatures are comparable for the neural network.  Energy and order
    parameter are invariant under this relabelling.
    """
    counts = np.bincount(config.ravel())
    dominant = int(counts.argmax())
    mask = config == target
    config[config == dominant] = target
    config[mask] = dominant
    return config


def run_mc(L: int, q: int, T: float, *, eq_steps: int = 5000,
           mc_steps: int = 20000, sample_interval: int = 20,
           seed: int = 0) -> dict:
    """Equilibrate then sample a single temperature.

    Returns dict with keys 'config' (uint8 (n, L, L)), 'energy' and 'mag'
    (float arrays of length n).
    """
    beta = 1.0 / T
    rng = np.random.default_rng(seed)
    config = initial_state(L, q, rng)

    for _ in range(eq_steps):
        wolff_step(config, beta, q, rng)

    n = mc_steps // sample_interval
    configs = np.empty((n, L, L), dtype=np.uint8)
    energies = np.empty(n, dtype=np.float32)
    mags = np.empty(n, dtype=np.float32)

    k = 0
    for i in range(mc_steps):
        wolff_step(config, beta, q, rng)
        if i % sample_interval == 0:
            configs[k] = config
            energies[k] = energy(config)
            mags[k] = order_parameter(config, q)
            k += 1

    return {"config": configs, "energy": energies, "mag": mags}
