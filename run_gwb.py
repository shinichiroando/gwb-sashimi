"""
run_gwb.py -- driver for the merger-tree-free SMBH GWB calculation.

Runs sanity checks (EPS accretion-rate normalization, halo mass function),
then the main h_c(f) computation, and prints/saves diagnostics.
"""

import os
import time

import numpy as np
from scipy import integrate

from gwb_sashimi import gwb_calculator

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTDIR, exist_ok=True)


def sanity_checks(g):
    print("=== sanity check 1: unevolved subhalo counts (MW host) ===")
    M0 = 1.3e12*g.Msun
    ma = np.logspace(8.,12.,200)*g.Msun
    zd = np.exp(np.linspace(np.log(1.02),np.log(8.),120))-1.
    Na = g.Na_calc(ma,zd,M0,z0=0.,N_herm=20,Nrand=1000,Na_model=3)
    for frac in [1.e-2,1.e-3,1.e-4]:
        sel = ma>frac*M0
        N   = integrate.simpson(
                integrate.simpson(Na[:,sel],x=np.log(ma[sel]/g.Msun)),
                x=np.log(1.+zd))
        print(f"  N(m_a > {frac:g} M0) = {N:.1f}   (unevolved, accreted)")

    print("=== sanity check 2: Sheth-Tormen HMF at z=0 ===")
    for lgM in [12.,13.,14.,15.]:
        n = g.hmf_dndlnM(10.**lgM*g.Msun,0.)
        print(f"  dn/dlnM (1e{lgM:.0f} Msun) = {n*g.Mpc**3:.3e} /Mpc^3")

    print("=== sanity check 3: cosmic time ===")
    print(f"  t0 = {g.t0/g.Gyr:.2f} Gyr (expect ~13.8)")
    print(f"  t(z=1) = {g.cosmic_time(1.)/g.Gyr:.2f} Gyr (expect ~5.9)")


def main():
    g = gwb_calculator()
    sanity_checks(g)

    print("=== main computation ===")
    t_start = time.time()
    g.compute()
    t_elapsed = time.time()-t_start
    print(f"  grid built in {t_elapsed:.1f} s "
          f"(N_M0 x Nz x N_ma = {g.res['S'].shape})")

    f = np.logspace(-9.5,-7.,40)/g.s        # Hz band of PTAs
    hc = g.hc(f)
    A_yr = g.hc(np.array([1./g.yr]))[0]
    print(f"  A_yr = h_c(f=1/yr) = {A_yr:.3e}")
    print(f"  (NANOGrav 15yr: ~2.4e-15 at 1/yr for gamma=13/3)")

    # --- diagnostics -------------------------------------------------------
    print("=== diagnostics ===")
    rate = g.merger_rate_density(1.e10*g.Msun,0.25)
    iz0  = 3
    print(f"  major-pair accretion rate density (m*>1e10, q*>1/4, no delay) at z={g.res['zdist'][iz0]:.2f}: "
          f"{rate[iz0]*g.Mpc**3*g.Gyr:.2e} /Mpc^3/Gyr")

    bins = np.arange(6.,11.,0.5)
    hb   = g.hc2_breakdown(bins,which='Mbh1')
    hc2_tot = A_yr**2
    print("  contribution to h_c^2(1/yr) by primary BH mass:")
    for i in range(len(bins)-1):
        if hb[i]>0:
            print(f"    log10(Mbh1/Msun) in [{bins[i]:.1f},{bins[i+1]:.1f}]: "
                  f"{hb[i]/hc2_tot*100:.1f} %")

    zb = g.hc2_z_breakdown()
    zc = np.cumsum(zb)/np.sum(zb)
    z50 = np.interp(0.5,zc,g.res['zdist'])
    z90 = np.interp(0.9,zc,g.res['zdist'])
    print(f"  z_acc containing 50% / 90% of h_c^2: {z50:.2f} / {z90:.2f}")

    W_all    = g.res['W']*g.res['occ']*g._cell_volumes()
    stalled  = np.sum(W_all*(1.-g.res['f_merged']))/np.sum(W_all)
    print(f"  fraction of (occupied) pairs NOT merged by z=0 (stalled/dropped): "
          f"{stalled*100:.1f} %")

    # --- save --------------------------------------------------------------
    np.savez(os.path.join(OUTDIR,"gwb_result.npz"),
             f_Hz=f*g.s, hc=hc, A_yr=A_yr,
             M0_Msun=g.res['M0']/g.Msun, z=g.res['zdist'],
             ma_Msun=g.res['ma']/g.Msun,
             runtime_s=t_elapsed)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(5.5,4.2))
    ax.loglog(f*g.s,hc,color='C0',
              label=r'SASHIMI EPS direct integral ($\tau_{\rm hard}=0.5$ Gyr)')
    fyr = 1./g.yr
    ax.errorbar([fyr*g.s],[2.4e-15],yerr=[[0.6e-15],[0.7e-15]],fmt='o',
                color='C3',label=r'NANOGrav 15yr ($\gamma=13/3$)')
    ax.set_xlabel(r'$f\ \mathrm{[Hz]}$')
    ax.set_ylabel(r'$h_c(f)$')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR,"hc_spectrum.png"),dpi=160)
    print(f"  saved: {OUTDIR}/gwb_result.npz, hc_spectrum.png")


if __name__ == "__main__":
    main()
