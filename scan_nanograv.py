"""
scan_nanograv.py -- direct grid posterior of population parameters against
the NANOGrav 15-yr amplitude (no emulator needed: one model = 0.2 s).

Parameters:
  delta_kh : log10 offset of the Kormendy-Ho M_BH normalization
             (the 'where are the big black holes' axis; Sato-Polito+23)
  sigma_dex: lognormal scatter of M_BH at fixed halo
  tau_hard : post-merger hardening time [Gyr]

Data: A_yr = 2.4 (+0.7/-0.6) x 1e-15 (NANOGrav 15yr, gamma=13/3 fixed;
approximated as a Gaussian with sigma = 0.65e-15). Flat priors on the
grid. Delay model: BK08 (0.2 s/eval).

Called manually: python scan_nanograv.py
Writes output/nanograv_scan.npz (fields: delta_kh, sigma_dex, tau_hard_gyr,
A_yr grid, lnL grid) and output/nanograv_posterior.png.
"""

import os
import time
import warnings

import numpy as np

from gwb_sashimi import gwb_calculator

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

A_OBS   = 2.4e-15
SIG_OBS = 0.65e-15


class scan_calculator(gwb_calculator):
    """gwb_calculator with an adjustable M_BH normalization offset."""

    delta_kh = 0.

    def mbh_of_mstar(self, mstar):
        return 10.**self.delta_kh*0.49e9*self.Msun \
                  *(mstar/(1.e11*self.Msun))**1.16


def main():
    g = scan_calculator()
    dk = np.linspace(-0.3,0.6,11)
    sd = np.linspace(0.05,0.6,10)
    th = np.linspace(0.,4.,8)          # Gyr

    A  = np.zeros((len(dk),len(sd),len(th)))
    t0 = time.time()
    n  = 0
    for i,d in enumerate(dk):
        g.delta_kh = d
        for j,s in enumerate(sd):
            for k,t in enumerate(th):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    g.compute(sigma_dex=s,tau_hard=t*g.Gyr,delay='bk08',
                              verbose=False)
                A[i,j,k] = g.hc(np.array([1./g.yr]))[0]
                n += 1
        print(f"  {n}/{A.size} models done [{time.time()-t0:.0f} s]")

    lnL = -0.5*((A-A_OBS)/SIG_OBS)**2
    P   = np.exp(lnL-lnL.max())

    ib  = np.unravel_index(np.argmax(P),P.shape)
    print(f"=== best fit ===")
    print(f"  delta_KH = {dk[ib[0]]:+.2f} dex, sigma = {sd[ib[1]]:.2f} dex, "
          f"tau_hard = {th[ib[2]]:.1f} Gyr -> A_yr = {A[ib]:.2e}")

    # marginal posterior of delta_kh (the BH-mass-budget axis)
    Pd = np.sum(P,axis=(1,2))
    Pd = Pd/np.trapz(Pd,dk)
    cd = np.concatenate([[0.],np.cumsum(0.5*(Pd[1:]+Pd[:-1])*np.diff(dk))])
    med = np.interp(0.5,cd,dk)
    lo  = np.interp(0.16,cd,dk)
    hi  = np.interp(0.84,cd,dk)
    print(f"  marginal delta_KH = {med:+.2f} ({lo:+.2f}, {hi:+.2f}) dex")
    print(f"  (0 = Kormendy-Ho as published; positive = NANOGrav prefers "
          f"heavier BHs, cf. Sato-Polito+23)")

    os.makedirs(OUTDIR,exist_ok=True)
    np.savez(os.path.join(OUTDIR,"nanograv_scan.npz"),
             delta_kh=dk,sigma_dex=sd,tau_hard_gyr=th,A_yr=A,lnL=lnL)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,3,figsize=(12.,3.6))
    P2 = np.sum(P,axis=2); P2 /= P2.max()
    axes[0].contourf(sd,dk,P2,levels=[0.05,0.32,1.],colors=['C0','C1'],
                     alpha=.6)
    axes[0].set_xlabel(r'$\sigma_{\rm dex}$')
    axes[0].set_ylabel(r'$\Delta\log_{10}M_{\rm BH}$ [dex]')
    P2 = np.sum(P,axis=1); P2 /= P2.max()
    axes[1].contourf(th,dk,P2,levels=[0.05,0.32,1.],colors=['C0','C1'],
                     alpha=.6)
    axes[1].set_xlabel(r'$\tau_{\rm hard}$ [Gyr]')
    axes[1].set_ylabel(r'$\Delta\log_{10}M_{\rm BH}$ [dex]')
    axes[2].plot(dk,Pd,'C0-')
    axes[2].axvline(0.,color='gray',lw=.5)
    axes[2].set_xlabel(r'$\Delta\log_{10}M_{\rm BH}$ [dex]')
    axes[2].set_ylabel('marginal posterior')
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR,"nanograv_posterior.png"),dpi=160)
    print(f"  saved: {OUTDIR}/nanograv_scan.npz, nanograv_posterior.png")


if __name__ == "__main__":
    main()
