"""
hmf_overplot.py -- overplot all halo mass functions on a UNIFIED mass
definition (M200c) and check that they roughly agree.

Each fit is calibrated on a different spherical-overdensity definition; once
every one is expressed as the abundance of the SAME M200c halos (exact-NFW
conversion + Jacobian, as in hmf_scan.py / gwb_calculator.hmf_dndlnM), they
should coincide up to the few-percent fit differences. This figure confirms
that.

Output: paper/figs/fig_hmf_compare.pdf  (+ a PNG for quick viewing).
Run:    python hmf_overplot.py
"""

import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
plt.style.use(os.path.join(HERE, "paper.mplstyle"))
OI = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#000000"]

from hmf_scan import gwb_hmf

# (hmf_kind, label, color, linestyle)
MODELS = [
    ("stvir",    r"Sheth--Tormen (virial, fiducial)", OI[5], "-"),
    ("st",       r"Sheth--Tormen (literal $M_{200c}$)", "0.6", (0, (1, 1))),
    ("tinker08", r"Tinker+08",                          OI[0], "--"),
    ("sia21",    r"Shirasaki+21",                       OI[1], "-."),
    ("st180m",   r"ST ($180\,\overline{m}$ bracket)",   OI[2], (0, (3, 1, 1, 1))),
]


def dndlnM(kind, M, z):
    g = gwb_hmf(kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return g.hmf_dndlnM(M, z)


def main():
    g0 = gwb_hmf("st")
    Msun = g0.Msun
    M = np.logspace(11., 15.3, 200)*Msun

    zs = [0.0, 1.0, 2.0]
    fig, axes = plt.subplots(2, len(zs), figsize=(7.06, 4.2), sharex=True,
                             gridspec_kw=dict(height_ratios=[2.0, 1.0],
                                              hspace=0.05, wspace=0.28))

    for j, z in enumerate(zs):
        ref = dndlnM("stvir", M, z)                  # reference = fiducial
        ax, axr = axes[0, j], axes[1, j]
        for kind, lab, col, ls in MODELS:
            y = dndlnM(kind, M, z)
            ax.loglog(M/Msun, y, color=col, ls=ls, lw=1.1,
                      label=lab if j == 0 else None)
            axr.semilogx(M/Msun, y/ref, color=col, ls=ls, lw=1.1)
        # GWB-relevant host-mass band (M(z_a) ~ 1e12.5-1e14)
        for a in (ax, axr):
            a.axvspan(10**12.5, 10**14.0, color="0.85", alpha=0.35, lw=0,
                      zorder=0)
        ax.set_title(rf"$z={z:g}$", fontsize=8)
        ax.set_ylim(1e-8, 3e0)
        ax.set_xlim(1e11, 2e15)
        axr.set_ylim(0.80, 1.28)
        axr.axhline(1., color="0.5", lw=0.6, zorder=1)
        axr.set_xlabel(r"$M_{200c}\,[M_\odot]$")
        if j == 0:
            ax.set_ylabel(r"${\rm d}n/{\rm d}\ln M\,[\mathrm{Mpc}^{-3}]$")
            axr.set_ylabel(r"ratio to fiducial")
        # report the fit spread over the GWB band
        band = (M/Msun > 10**12.5) & (M/Msun < 10**14.0)
        for kind, lab, col, ls in MODELS:
            if kind == "stvir":
                continue
            r = dndlnM(kind, M, z)/ref
            print(f"  z={z:g}  {kind:8s}/stvir over 1e12.5-1e14: "
                  f"{r[band].min():.3f}-{r[band].max():.3f}")

    axes[0, 0].legend(fontsize=6.0, loc="lower left", frameon=False)
    axes[0, -1].text(0.96, 0.93, "shaded: GWB-relevant\nhost masses",
                     transform=axes[0, -1].transAxes, ha="right", va="top",
                     fontsize=6, color="0.4")
    fig.savefig(os.path.join(HERE, "paper", "figs", "fig_hmf_compare.pdf"))
    fig.savefig(os.path.join(HERE, "paper", "figs", "fig_hmf_compare.png"),
                dpi=150)
    print("  wrote paper/figs/fig_hmf_compare.{pdf,png}")


if __name__ == "__main__":
    main()
