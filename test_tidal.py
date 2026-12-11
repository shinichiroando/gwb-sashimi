"""
test_tidal.py -- validation and comparison of the tidal-stripping-coupled
dynamical-friction delay (extension 2) against the BK08 baseline.

1. stripping integrator vs sashimi's own TidalStrippingSolver (odeint)
2. delay times tau(xi, z_acc): tidal vs rigid-Chandrasekhar vs BK08
3. full GWB: A_yr, stalled fraction, z-weighting for both delay models
4. comparison figure -> output/tidal_comparison.png

Called manually: python test_tidal.py
"""

import os
import time
import warnings

import numpy as np

from gwb_sashimi import gwb_calculator
from tidal_df import compute_zsink
from sashimi_c import TidalStrippingSolver

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUTDIR, exist_ok=True)


def check_stripping(g):
    print("=== 1. stripping march vs sashimi TidalStrippingSolver ===")
    M0v, zav = 1.e13*g.Msun, 2.0
    ma200 = np.logspace(9.,12.,7)*g.Msun
    out = compute_zsink(g,np.array([M0v]),np.array([zav]),ma200,
                        include_mstar=False,n_eta=1)
    mine = out['m_frac'][0,0,:,0]
    solver = TidalStrippingSolver(M0=M0v,z_min=1.e-3,z_max=zav)
    mvir_a = g.Mvir_from_M200_fit(ma200,zav)
    ref  = solver.subhalo_mass_stripped_odeint(mvir_a,zav,1.e-3)/mvir_a
    dev  = np.max(np.abs(mine/ref-1.))
    print(f"  m(z=0)/m_acc  mine: {np.array2string(mine,precision=3)}")
    print(f"                ref : {np.array2string(ref,precision=3)}")
    print(f"  max relative deviation = {dev*100:.2f} %")


def delay_table(g, A_orb):
    print("=== 2. galaxy-merger delay times [Gyr] ===")
    M0v = 1.e13*g.Msun
    print("  z_a   xi      BK08(eta=.5)  rigid-Chandra  tidal-coupled")
    for zav in [0.5,1.,2.]:
        Mz  = g.Mzzi(M0v,zav,0.)
        for xi in [0.01,0.03,0.1,0.3]:
            ma  = np.array([xi*Mz])
            bk  = g.tau_df_bk08(Mz,ma[0],zav)/g.Gyr
            res = {}
            for tag,rig in [('rigid',True),('tidal',False)]:
                o  = compute_zsink(g,np.array([M0v]),np.array([zav]),ma,
                                   A_orb=A_orb,rigid=rig,n_eta=1)
                zs = o['z_sink'][0,0,0,0]
                res[tag] = (np.nan if np.isnan(zs)
                            else (g.cosmic_time(zs)-g.cosmic_time(zav))/g.Gyr)
            print(f"  {zav:.1f}  {xi:5.2f}   {bk:10.2f}  "
                  f"{res['rigid']:12.2f}  {res['tidal']:12.2f}"
                  +("   <- STALLED" if np.isnan(res['tidal']) else ""))


def full_gwb(g):
    print("=== 3. full GWB comparison ===")
    out = {}
    for tag in ['bk08','tidal']:
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            g.compute(delay=tag,verbose=(tag=='tidal'))
        A  = g.hc(np.array([1./g.yr]))[0]
        dt = time.time()-t0
        W_all   = g.res['W']*g.res['occ']*g._cell_volumes()
        stalled = np.sum(W_all*(1.-g.res['f_merged']))/np.sum(W_all)
        zb = g.hc2_z_breakdown()
        zc = np.cumsum(zb)/np.sum(zb)
        z50 = np.interp(0.5,zc,g.res['zdist'])
        out[tag] = dict(A=A,f=np.logspace(-9.5,-7.,40)/g.s)
        out[tag]['hc'] = g.hc(out[tag]['f'])
        print(f"  delay={tag:6s}: A_yr = {A:.3e}, stalled = {stalled*100:.1f} %,"
              f" z50 = {z50:.2f}  [{dt:.1f} s]")
    return out


def eta_marginalization(g, A_orb):
    print("=== 4. orbit-circularity marginalization (kappa_sink=1.9) ===")
    cases = [('single orbit eta=0.5     ',dict(n_eta=1)),
             ('P(eta), kappa_strip = 0  ',dict(n_eta=8,kappa_strip=0.)),
             ('P(eta), kappa_strip = 1.9',dict(n_eta=8,kappa_strip=1.9)),
             ('P(eta), kappa_strip = 3.8',dict(n_eta=8,kappa_strip=3.8))]
    for label,kw in cases:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            g.compute(delay='tidal',verbose=False,
                      tidal_kwargs=dict(A_orb=A_orb,**kw))
        A = g.hc(np.array([1./g.yr]))[0]
        W_all   = g.res['W']*g.res['occ']*g._cell_volumes()
        stalled = np.sum(W_all*(1.-g.res['f_merged']))/np.sum(W_all)
        print(f"  {label}: A_yr = {A:.3e}, stalled = {stalled*100:.1f} %")


def make_figure(g, out, A_orb):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(10.,4.))

    ax = axes[0]
    M0v = 1.e13*g.Msun
    xi  = np.logspace(-2.5,-0.3,40)
    for zav,color in [(0.5,'C0'),(1.,'C1'),(2.,'C2')]:
        Mz = g.Mzzi(M0v,zav,0.)
        ma = xi*Mz
        o  = compute_zsink(g,np.array([M0v]),np.array([zav]),ma,A_orb=A_orb,
                           n_eta=1)
        zs = o['z_sink'][0,0,:,0]
        tt = np.where(np.isnan(zs),np.nan,
                      (g.cosmic_time(np.nan_to_num(zs))-g.cosmic_time(zav)))
        bk = g.tau_df_bk08(Mz,ma,zav)
        ax.loglog(xi,bk/g.Gyr,color=color,ls='--')
        ax.loglog(xi,tt/g.Gyr,color=color,ls='-',
                  label=f'$z_a={zav:.1f}$')
    ax.axhline(13.8,color='gray',lw=.5)
    ax.set_xlabel(r'$\xi = m_a/M(z_a)$')
    ax.set_ylabel(r'$\tau_{\rm sink}$ [Gyr]')
    ax.set_title(r'solid: tidal-coupled, dashed: BK08 ($M_0=10^{13}$)')
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.loglog(out['bk08']['f']*g.s,out['bk08']['hc'],'C0--',label='BK08 delay')
    ax.loglog(out['tidal']['f']*g.s,out['tidal']['hc'],'C1-',
              label='sashimi tidal-coupled delay')
    fyr = 1./g.yr
    ax.errorbar([fyr*g.s],[2.4e-15],yerr=[[0.6e-15],[0.7e-15]],fmt='o',
                color='C3',label='NANOGrav 15yr')
    ax.set_xlabel(r'$f$ [Hz]')
    ax.set_ylabel(r'$h_c(f)$')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR,"tidal_comparison.png"),dpi=160)
    print(f"  saved: {OUTDIR}/tidal_comparison.png")


def main():
    g = gwb_calculator()
    check_stripping(g)
    A_orb = 1.
    delay_table(g,A_orb)
    out = full_gwb(g)
    eta_marginalization(g,A_orb)
    make_figure(g,out,A_orb)


if __name__ == "__main__":
    main()
