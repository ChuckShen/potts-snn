#!/usr/bin/env python
# coding: utf-8
"""T_c^eq(L) vs L FSS figure (Figure 13 of the revised manuscript).
Points: equal-height temperatures per (q,L) with error bars = temperature
scan step (q=4: 0.001; q=5,6,8: 0.003). Dashed lines: exact T_c.
Fit/extrapolation T_c^eq(L)=T_c(inf)+a L^-p shown only for q=5,6
(p fixed at the values reported in the text, 0.80 and 0.79); the
extrapolated T_c(inf) +/- err is printed in the legend.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wolff import TC_EXACT

rows = np.loadtxt("data/interface_tension_summary.dat")
fig, ax = plt.subplots(figsize=(5.8, 4.3))
colors = plt.cm.tab10(np.arange(5))
step = {4: 0.001, 5: 0.003, 6: 0.003, 8: 0.003}
pfixed = {5: 0.80, 6: 0.79}
lab = {"q4fss": None}
for k, q in enumerate([4, 5, 6, 8]):
    sub = rows[rows[:, 0] == q]
    L = sub[:, 1].astype(int); Teq = sub[:, 2]
    sd = np.full(len(L), step[q])
    lbl = f"$q={q}$"
    if q in pfixed:
        x = L ** (-pfixed[q])
        coef, cov = np.polyfit(x, Teq, 1, cov=True)
        tcinf = coef[1]
        # jackknife (leave-one-size-out) standard error of the intercept
        js = []
        for i in range(len(L)):
            m = np.ones(len(L), bool); m[i] = False
            js.append(np.polyfit(x[m], Teq[m], 1)[1])
        jmean = np.mean(js)
        cerr = np.sqrt((len(L) - 1) / len(L) * np.sum((js - jmean) ** 2))
        xl = np.linspace(0, 1.0 / L.min() * 1.05, 60)
        ax.plot(xl, coef[0] + coef[1] * xl, "--", color=colors[k],
                lw=1.1, alpha=0.8)
        lbl = (f"$q={q}$  ($T_c^{{\\infty}}={tcinf:.4f}\\pm{cerr:.4f}$)")
        print(f"q={q}: T_c_inf = {tcinf:.4f} +/- {cerr:.4f} (jackknife)")
    ax.errorbar(L, Teq, yerr=sd, fmt="o-", ms=6, capsize=4,
                color=colors[k], label=lbl)
    ax.axhline(TC_EXACT[q], color=colors[k], ls=":", lw=0.9, alpha=0.5)
ax.set_xlabel("$L$")
ax.set_ylabel(r"$T_c^{\mathrm{eq}}(L)$")
ax.legend(fontsize=9, framealpha=0.9)
fig.tight_layout()
fig.savefig("fig/tc_fss.pdf", bbox_inches="tight")
print("saved fig/tc_fss.pdf")
