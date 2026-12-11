"""
ind_sources.py -- individual-source statistics of the nHz GWB from the
merger-tree-free framework (extension 4).

The same event distribution that gives h_c(f) is a number density of
binaries, so Poisson statistics on the grid give, per frequency bin
(Delta f = 1/T_obs):
  - the expected number of emitting binaries,
  - the effective number of sources dominating h_c^2
      (N_eff = (sum n h^2)^2 / sum n h^4),
  - the distribution of the LOUDEST source (P(<h) = exp(-N(>h))),
  - the expected number of individually resolvable sources
      (h_single > h_c / sqrt(f T), a simple background-beating criterion).

Number of binaries observed emitting per dln f (SVC08-style):
  dN/dlnf = sum_events w_ev 4 pi c chi^2(z_m) (1+z_m) tau_res(f_r, Mc),
  tau_res = (5/96) pi^{-8/3} (G Mc/c^3)^{-5/3} f_r^{-8/3},  f_r=(1+z_m) f.
Sky/inclination-averaged single-source strain (comoving-distance form):
  h^2 = (32/5) pi^{4/3} (G Mc)^{10/3} c^{-8} f_r^{4/3} / chi^2.
Their product reproduces the Phinney integrand exactly, which is used as
a built-in cross-check against gwb_calculator.hc().

Delay model here: BK08 (deterministic z_m per cell); BH-mass scatter is
expanded into explicit Gauss-Hermite event classes so that the bright
tail of the Mc distribution (which controls the loudest source) is kept.

Units: sashimi multiplicative convention (Mpc = s = Msun = 1).
Called manually: python ind_sources.py (writes output/individual_sources.png).
"""

import os
import warnings

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d

from gwb_sashimi import gwb_calculator

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


class source_statistics(gwb_calculator):
    """Event-level view of the SMBH-binary population."""

    def __init__(self):
        gwb_calculator.__init__(self)
        zg  = np.linspace(0.,30.,2048)
        chi = cumulative_trapezoid(self.c/self.Hubble(zg),zg,initial=0.)
        self._chi_of_z = interp1d(zg,chi)

    def build_events(self, sigma_dex=0.33, N_gh=5, tau_hard=None,
                     eta_circ=0.5, wmin_rel=1.e-10, **compute_kwargs):
        """
        Flattened event classes (weight [1/Mpc^3], z_m, Mc), with the
        BH-mass scatter expanded into N_gh x N_gh discrete classes.
        """
        if tau_hard is None:
            tau_hard = 0.5*self.Gyr
        self.compute(sigma_dex=0.,tau_hard=tau_hard,eta_circ=eta_circ,
                     delay='bk08',**compute_kwargs)
        r  = self.res

        # deterministic per-cell merger redshift (BK08)
        tau = self.tau_df_bk08(r['Mz'][:,:,None],r['ma'].reshape(1,1,-1),
                               r['zdist'].reshape(1,-1,1),eta=eta_circ)
        t_m = self.cosmic_time(r['zdist']).reshape(1,-1,1)+tau+tau_hard
        merged = t_m<self.t0
        z_m = self.z_of_t(np.clip(t_m,None,self.t0))

        # trapezoid weights (half edges), same convention as _cell_volumes
        def wgt(x):
            dx = np.gradient(x)
            dx[0]  *= 0.5
            dx[-1] *= 0.5
            return dx
        dl1 = wgt(np.log(r['M0']/self.Msun)).reshape(-1,1,1)
        dl2 = wgt(np.log(1.+r['zdist'])).reshape(1,-1,1)
        dl3 = wgt(np.log(r['ma']/self.Msun)).reshape(1,1,-1)
        w_cell = r['W']*r['occ']*merged*dl1*dl2*dl3      # [1/Mpc^3]

        xx,ww = hermgauss(N_gh)
        fac   = 10.**(np.sqrt(2.)*sigma_dex*xx)
        wn    = ww/np.sqrt(np.pi)
        Mbh1  = np.broadcast_to(r['Mbh1'],w_cell.shape)
        Mbh2  = np.broadcast_to(r['Mbh2'],w_cell.shape)
        zm_c  = np.broadcast_to(z_m,w_cell.shape)

        w_list,zm_list,mc_list = [],[],[]
        for i in range(N_gh):
            for j in range(N_gh):
                m1 = Mbh1*fac[i]
                m2 = Mbh2*fac[j]
                mc = (m1*m2)**(3./5.)/(m1+m2)**(1./5.)
                w_list.append((w_cell*wn[i]*wn[j]).ravel())
                zm_list.append(zm_c.ravel())
                mc_list.append(mc.ravel())
        w  = np.concatenate(w_list)
        zm = np.concatenate(zm_list)
        mc = np.concatenate(mc_list)
        sel = w>wmin_rel*np.max(w)
        self.ev = dict(w=w[sel],zm=zm[sel],mc=mc[sel])
        return self.ev

    # ----- per-frequency statistics ------------------------------------------

    def stats_at(self, f, T_obs):
        """Counts, N_eff, loudest-source strain, resolvable number at f."""
        ev  = self.ev
        fr  = (1.+ev['zm'])*f
        chi = self._chi_of_z(ev['zm'])
        tau = 5./96.*np.pi**(-8./3.)*(self.G*ev['mc']/self.c**3)**(-5./3.) \
                 *fr**(-8./3.)
        # a binary cannot have resided at this frequency longer than the
        # cosmic time available at z_m; without this cap, unphysical faint
        # binaries (tau >> t_H) inflate the raw counts by orders of magnitude
        tau = np.minimum(tau,self.cosmic_time(ev['zm']))
        dNdlnf = ev['w']*4.*np.pi*self.c*chi**2*(1.+ev['zm'])*tau
        h2  = 32./5.*np.pi**(4./3.)*(self.G*ev['mc'])**(10./3.)/self.c**8 \
                 *fr**(4./3.)/chi**2
        hc2 = np.sum(dNdlnf*h2)
        n   = dNdlnf/(f*T_obs)          # counts per bin Delta f = 1/T

        N_tot = np.sum(n)
        N_eff = np.sum(n*h2)**2/np.sum(n*h2**2)
        # median loudest source: N(>h) = ln 2
        idx  = np.argsort(h2)[::-1]
        cum  = np.cumsum(n[idx])
        h_loud = np.sqrt(np.interp(np.log(2.),cum,h2[idx]))
        # resolvable: single strain above the per-bin background level
        h_bg = np.sqrt(hc2/(f*T_obs))
        N_res = np.sum(n[h2>h_bg**2])
        # counts of binaries individually contributing >=1% of hc^2 per bin
        N_loud = np.sum(n[h2>0.01*hc2])
        # fraction of <hc^2> carried by classes rarer than 1 per bin
        rare = n<1.
        frac_rare = np.sum((dNdlnf*h2)[rare])/hc2
        return dict(hc=np.sqrt(hc2),N_tot=N_tot,N_eff=N_eff,
                    h_loud=h_loud,h_bg=h_bg,N_res=N_res,
                    N_loud=N_loud,frac_rare=frac_rare)


def main():
    g = source_statistics()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        g.build_events()
    print(f"  event classes kept: {len(g.ev['w']):d}")

    T = 15.*g.yr
    print("=== individual-source statistics (T_obs = 15 yr, BK08 delay) ===")
    print("  f [Hz]      h_c       N_loud/bin  N_eff  f_rare  h_loudest  h_bg/bin  N_resolv")
    fs = np.array([2.e-9,5.e-9,1.e-8,3.17e-8,6.e-8])
    fs = fs/1.*(1./g.s)
    tab = []
    for f in fs:
        s = g.stats_at(f,T)
        tab.append(s)
        print(f"  {f*g.s:8.1e}  {s['hc']:.2e}  {s['N_loud']:9.2f} "
              f"{s['N_eff']:7.2f} {s['frac_rare']:6.2f}  "
              f"{s['h_loud']:.2e}  {s['h_bg']:.2e} {s['N_res']:8.2f}")
    print("  (N_loud: binaries each carrying >=1% of h_c^2 in the bin; "
          "f_rare: fraction of <h_c^2> from classes with <1 expected source)")

    # cross-check vs the Phinney-integral h_c of gwb_calculator
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        g2 = gwb_calculator()
        g2.compute(sigma_dex=0.33,delay='bk08',verbose=False)
    s_yr = g.stats_at(1./g.yr,T)
    ratio = s_yr['hc']/g2.hc(np.array([1./g2.yr]))[0]
    print(f"  cross-check: hc(1/yr) event-sum / Phinney-integral = {ratio:.4f}")

    # --- figure ----------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fgrid = np.logspace(-9.,-6.9,40)/g.s
    hc,hl,nb,nr = [],[],[],[]
    for f in fgrid:
        s = g.stats_at(f,T)
        hc.append(s['hc']); hl.append(s['h_loud'])
        nb.append(s['N_tot']); nr.append(s['N_res'])
    fig,axes = plt.subplots(1,2,figsize=(10.,4.))
    axes[0].loglog(fgrid*g.s,hc,'C0-',label=r'$h_c$ (background)')
    axes[0].loglog(fgrid*g.s,hl,'C1--',label=r'$h$ of median loudest source')
    axes[0].errorbar([1./g.yr*g.s],[2.4e-15],yerr=[[0.6e-15],[0.7e-15]],
                     fmt='o',color='C3',label='NANOGrav 15yr')
    axes[0].set_xlabel(r'$f$ [Hz]'); axes[0].set_ylabel('strain')
    axes[0].legend(fontsize=8)
    axes[1].loglog(fgrid*g.s,nb,'C0-',label=r'$\langle N\rangle$ per bin')
    axes[1].loglog(fgrid*g.s,nr,'C1--',label=r'$\langle N_{\rm resolvable}\rangle$')
    axes[1].axhline(1.,color='gray',lw=.5)
    axes[1].set_xlabel(r'$f$ [Hz]'); axes[1].set_ylabel('counts per bin')
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(OUTDIR,exist_ok=True)
    fig.savefig(os.path.join(OUTDIR,"individual_sources.png"),dpi=160)
    print(f"  saved: {OUTDIR}/individual_sources.png")


if __name__ == "__main__":
    main()
