"""
test_kernels.py -- three-way comparison of merger-rate kernels:
  Yang et al. (2011) EPS, N-body renormalized (sashimi Na_calc, kernel='yang')
  raw Lacey & Cole (1993) EPS, NO renormalization (kernel='lc')
  Fakhouri, Ma & Boylan-Kolchin (2010) N-body fit (kernel='fm10', the
    reference / "ground truth" for this comparison)

This quantifies what the N-body
normalization of the Yang+11 kernel buys: it distinguishes this
work's merger kernel from Ellis et al. (2023, arXiv:2301.13854) and
Ellis et al. (2024, arXiv:2306.17021), who both use RAW Lacey-Cole
(kernel='lc' here) directly.

Does NOT edit test_fm10.py (kept as the original Yang-vs-FM10 validation);
this file reuses the same table geometry but adds the LC column and the
A_yr/kernel_comparison.png figure.

Called manually: python test_kernels.py
"""

import os
import time
import warnings

import numpy as np

from gwb_sashimi import gwb_calculator

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTDIR, exist_ok=True)

ZLIST  = [0.5, 1., 2.]
MLIST  = [12., 13., 14.]
XILIST = [0.01, 0.03, 0.1, 0.3]


def host_mass_at(g, z0, lgM):
    """Invert Mzzi: find M0 (z=0 mass) whose main branch has mass 10^lgM
    at z0, and return (M0, M(z0)) -- same approach as test_fm10.py."""
    M0g = np.logspace(lgM-0.2, lgM+2., 400)*g.Msun
    Mzg = g.Mzzi(M0g, z0, 0.)
    M0  = np.interp(10.**lgM*g.Msun, Mzg, M0g)
    Mz  = np.interp(np.log10(M0/g.Msun), np.log10(M0g/g.Msun), Mzg/g.Msun)*g.Msun
    return M0, Mz


def ratio_table(g):
    """[Yang/FM10] and [LC/FM10] of dN/(dxi dz) per halo, on a
    (z, M(z), xi) grid. Returns the raw ratio arrays for reuse in the
    figure and prints the table."""
    print("ratio of dN/(dxi dz) per halo to Fakhouri-Ma-BK 2010 N-body fit")
    print("  columns: xi = 0.01, 0.03, 0.1, 0.3\n")
    header = "  z     M(z)/Msun   kernel  " + "".join(f"xi={x:.2f}  " for x in XILIST)
    print(header)

    store = {}  # (z0,lgM) -> dict(yang=[...], lc=[...])
    for z0 in ZLIST:
        for lgM in MLIST:
            M0, Mz = host_mass_at(g, z0, lgM)
            xi  = np.array(XILIST)
            ma  = xi*Mz
            zarr = np.array([z0])

            Na_yang = g.Na_calc(ma, zarr, M0, z0=0., N_herm=20, Nrand=1000,
                                Na_model=3)[0]
            yang = Na_yang/(xi*(1.+z0))                # dN/(dxi dz)

            Na_lc = g.lc_rate(np.full_like(ma, Mz), ma, z0)
            lc    = Na_lc/(xi*(1.+z0))                 # dN/(dxi dz)

            fm = g.fm10_rate(Mz, xi, z0)

            r_yang = yang/fm
            r_lc   = lc/fm
            store[(z0, lgM)] = dict(xi=xi, yang=r_yang, lc=r_lc, Mz=Mz)

            print(f"  {z0:.1f}   1e{lgM:.0f}      yang    " +
                  "".join(f"{p:7.2f}  " for p in r_yang))
            print(f"  {'':4s} {'':10s}  lc      " +
                  "".join(f"{p:7.2f}  " for p in r_lc))
    print()
    print("(1 = perfect agreement with FM10. Yang+11 is N-body renormalized;")
    print(" raw LC93 carries no such calibration -- this is exactly the")
    print(" difference Ellis et al. 2023/2024 inherit by using raw LC93.)")
    return store


def A_yr_comparison(g):
    """A_yr = h_c(1/yr) from compute(kernel=...) for all three kernels,
    identical defaults otherwise."""
    print("\n=== A_yr = h_c(1/yr) for each kernel (identical defaults) ===")
    out = {}
    for k in ['yang', 'fm10', 'lc']:
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            g.compute(kernel=k, verbose=False)
        A  = g.hc(1./g.yr)
        dt = time.time()-t0
        out[k] = float(A)
        print(f"  kernel={k:5s}: A_yr = {A:.4e}   [{dt:.2f} s]")
    print(f"\n  ratio yang/fm10 = {out['yang']/out['fm10']:.3f}")
    print(f"  ratio lc/fm10   = {out['lc']/out['fm10']:.3f}")
    print(f"  ratio lc/yang   = {out['lc']/out['yang']:.3f}")
    return out


def make_figure(g, store, A_yr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10., 4.2))

    # left: ratio-vs-xi curves, both kernels, z=0.5 and z=2, M=1e13
    ax = axes[0]
    xi_fine = np.logspace(-2., -0.05, 40)
    for z0, ls in [(0.5, '-'), (2., '--')]:
        M0, Mz = host_mass_at(g, z0, 13.)
        ma  = xi_fine*Mz
        zarr = np.array([z0])

        Na_yang = g.Na_calc(ma, zarr, M0, z0=0., N_herm=20, Nrand=1000,
                            Na_model=3)[0]
        yang = Na_yang/(xi_fine*(1.+z0))
        Na_lc = g.lc_rate(np.full_like(ma, Mz), ma, z0)
        lc    = Na_lc/(xi_fine*(1.+z0))
        fm    = g.fm10_rate(Mz, xi_fine, z0)

        ax.loglog(xi_fine, yang/fm, color='C0', ls=ls,
                  label=f'Yang+11 (N-body calib.), $z={z0:.1f}$')
        ax.loglog(xi_fine, lc/fm, color='C3', ls=ls,
                  label=f'raw Lacey-Cole 93, $z={z0:.1f}$')
    ax.axhline(1., color='gray', lw=.7, zorder=0)
    ax.set_xlabel(r'$\xi = m_a/M(z)$')
    ax.set_ylabel(r'[$dN/d\xi\,dz$] / FM10 N-body fit')
    ax.set_title(r'$M(z)=10^{13}\,M_\odot$')
    ax.legend(fontsize=7, loc='best')

    # right: bar chart of A_yr
    ax = axes[1]
    labels = ['yang\n(N-body calib.)', 'raw LC93', 'FM10\n(N-body fit)']
    keys   = ['yang', 'lc', 'fm10']
    colors = ['C0', 'C3', 'C2']
    vals   = [A_yr[k]*1.e15 for k in keys]
    ax.bar(labels, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v, f'{v:.2f}', ha='center', va='bottom', fontsize=9)
    ax.set_ylabel(r'$A_{\rm yr} = h_c(1/{\rm yr})\ \ [10^{-15}]$')
    ax.set_title('full compute(): identical defaults')

    fig.tight_layout()
    outpath = os.path.join(OUTDIR, "kernel_comparison.png")
    fig.savefig(outpath, dpi=160)
    print(f"\n  saved: {outpath}")


def main():
    g = gwb_calculator()
    store = ratio_table(g)
    A_yr  = A_yr_comparison(g)
    make_figure(g, store, A_yr)


if __name__ == "__main__":
    main()
