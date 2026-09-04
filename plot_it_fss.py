#!/usr/bin/env python
# coding: utf-8
"""Interface-tension FSS figure(s) for the response letter:
  * interface_tension_fss_err.pdf  : sigma_eff(L) vs 1/L, 5-seed mean +/- std,
    with 1/L extrapolation lines.
  * interface_tension_final.pdf    : sigma_eff(L) vs L (log) + peak-to-valley
    ratio vs L (log).

Data source: data/interface_tension_seeds.dat (q L mean std).
Usage:
    python plot_it_fss.py
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wolff import TC_EXACT


def main():
    rows = np.loadtxt("data/interface_tension_seeds.dat")
    qs = [4, 5, 6, 8]
    colors = plt.cm.tab10(np.arange(4))

    # ---- figure A: sigma_eff(L) vs 1/L with extrapolation ----
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    sig_inf = {}
    for k, q in enumerate(qs):
        sub = rows[rows[:, 0] == q]
        L = sub[:, 1].astype(int); mu = sub[:, 2]; sd = sub[:, 3]
        ax.errorbar(1.0 / L, mu, yerr=sd, fmt="o-", ms=6, capsize=4,
                    color=colors[k], label=f"$q={q}$")
        # weighted 1/L linear extrapolation
        A = np.vstack([np.ones_like(L), 1.0 / L]).T
        W = np.diag(1.0 / sd ** 2)
        Aw = A.T @ W @ A
        coef = np.linalg.inv(Aw) @ (A.T @ (W @ mu))
        err = np.sqrt(np.diag(np.linalg.inv(Aw)))
        sig_inf[q] = (coef[0], err[0])
        xl = np.linspace(0, 1.0 / L.min() * 1.05, 50)
        ax.plot(xl, coef[0] + coef[1] * xl, "--", color=colors[k], lw=1, alpha=0.7)
        print(f"q={q}: sigma_inf = {coef[0]:.4f} +/- {err[0]:.4f}")
    ax.set_xlabel(r"$1/L$")
    ax.set_ylabel(r"$\sigma_{\mathrm{eff}}(L)$")
    ax.set_title("Interface tension FSS (5 seeds, error bars)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig("fig/interface_tension_fss_err.pdf", bbox_inches="tight")
    print("saved fig/interface_tension_fss_err.pdf")

    # ---- figure B: sigma_eff(L) and Pmax/Pmin vs L (log-log) ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    # sigma_eff
    ax = axes[0]
    for k, q in enumerate(qs):
        sub = rows[rows[:, 0] == q]
        L = sub[:, 1].astype(int); mu = sub[:, 2]; sd = sub[:, 3]
        ax.errorbar(L, mu, yerr=sd, fmt="o-", ms=6, capsize=4, color=colors[k],
                    label=f"$q={q}$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("$L$"); ax.set_ylabel(r"$\sigma_{\mathrm{eff}}$")
    ax.set_title(r"$\sigma_{\mathrm{eff}}=\ln(P_{\max}/P_{\min})/(2L)$")
    ax.legend(fontsize=8)
    # peak-to-valley ratio
    ax = axes[1]
    summ = np.loadtxt("data/interface_tension_summary.dat")
    for k, q in enumerate(qs):
        sub = summ[summ[:, 0] == q]
        L = sub[:, 1].astype(int); ratio = sub[:, 4] / sub[:, 5]
        ax.plot(L, ratio, "o-", ms=6, color=colors[k], label=f"$q={q}$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("$L$"); ax.set_ylabel(r"$P_{\max}/P_{\min}$")
    ax.set_title("Peak-to-valley ratio")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("fig/interface_tension_final.pdf", bbox_inches="tight")
    print("saved fig/interface_tension_final.pdf")


if __name__ == "__main__":
    main()
