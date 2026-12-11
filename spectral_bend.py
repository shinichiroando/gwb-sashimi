"""
spectral_bend.py -- low-frequency turnover of h_c(f) from stellar
(loss-cone) hardening, computed per binary (extension 5).

In the GW-driven regime each binary spends tau ~ f^{-8/3} per ln f and the
spectrum is the pure f^{-2/3} power law. Below the transition frequency
where 3-body stellar hardening (da/dt = -H G rho a^2 / sigma, Quinlan 1996;
Sesana & Khan 2015) beats GW emission, the residence time is cut and each
binary's contribution is suppressed by

    S(f) = 1 / (1 + (f_t/f_r)^{10/3}),
    a_t^5 = (64/(5H)) G^2 m1 m2 M sigma / (c^5 rho_inf),
    f_t   = (1/pi) sqrt(G M / a_t^3),        f_r = (1+z_m) f.

The stellar environment is assigned per binary from the M_BH-sigma
relation (Kormendy & Ho 2013 eq. 7: M_BH = 0.309e9 Msun (sigma/200km/s)^4.38)
and a singular isothermal sphere at the influence radius:
    rho_inf = sigma^6 / (2 pi G^3 M^2).

The predicted effective slope in the PTA band is compared with the
NANOGrav 15-yr free-spectrum measurement gamma = 3.2 +- 0.6 (h_c slope
alpha = (3-gamma)/2), which is shallower than the -2/3 (gamma=13/3) of
pure GW driving. Circular orbits only (eccentricity would move the bend
further into the band).

Units: sashimi multiplicative convention (Mpc = s = Msun = 1).
Called manually: python spectral_bend.py (writes output/spectral_bend.png).
"""

import os
import warnings

import numpy as np
from scipy import integrate

from gwb_sashimi import gwb_calculator

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


class bend_calculator(gwb_calculator):
    """h_c(f) with per-binary environmental turnover (BK08 delay)."""

    def sigma_of_mbh(self, mbh):
        """Inverted Kormendy & Ho (2013) M_BH-sigma relation."""
        return 200.*self.km/self.s*(mbh/(0.309e9*self.Msun))**(1./4.38)

    def build(self, H_hard=16., rho_boost=1., tau_hard=None, eta_circ=0.5,
              **compute_kwargs):
        """Assemble per-cell weights, chirp factors, z_m and f_t."""
        if tau_hard is None:
            tau_hard = 0.5*self.Gyr
        self.compute(tau_hard=tau_hard,eta_circ=eta_circ,delay='bk08',
                     **compute_kwargs)
        r = self.res

        tau = self.tau_df_bk08(r['Mz'][:,:,None],r['ma'].reshape(1,1,-1),
                               r['zdist'].reshape(1,-1,1),eta=eta_circ)
        t_m = self.cosmic_time(r['zdist']).reshape(1,-1,1)+tau+tau_hard
        self.merged_b = t_m<self.t0
        self.z_m_b    = self.z_of_t(np.clip(t_m,None,self.t0))

        m1   = np.broadcast_to(r['Mbh1'],r['W'].shape)
        m2   = np.broadcast_to(r['Mbh2'],r['W'].shape)
        Mbin = m1+m2
        sig  = self.sigma_of_mbh(m1)
        rho  = rho_boost*sig**6/(2.*np.pi*self.G**3*Mbin**2)
        a_t  = ((64./(5.*H_hard))*self.G**2*m1*m2*Mbin*sig
                /(self.c**5*rho))**(1./5.)
        self.f_t = np.sqrt(self.G*Mbin/a_t**3)/np.pi   # source-frame GW freq
        return self

    def hc_bend(self, f):
        """h_c(f) with the per-binary suppression S(f)."""
        r    = self.res
        pref = 4.*self.G**(5./3.)/(3.*np.pi**(1./3.)*self.c**2)
        out  = np.zeros_like(np.atleast_1d(f))
        base = r['W']*r['Mc53']*r['occ']*self.merged_b \
                  *(1.+self.z_m_b)**(-1./3.)
        for i,fi in enumerate(np.atleast_1d(f)):
            fr = (1.+self.z_m_b)*fi
            S  = 1./(1.+(self.f_t/fr)**(10./3.))
            I  = integrate.simpson(integrate.simpson(integrate.simpson(
                     base*S,x=np.log(r['ma']/self.Msun),axis=2),
                     x=np.log(1.+r['zdist']),axis=1),
                     x=np.log(r['M0']/self.Msun),axis=0)
            out[i] = np.sqrt(pref*fi**(-4./3.)*I)
        return out


def main():
    g = bend_calculator()

    print("=== spectral bend from stellar hardening (BK08 delay) ===")
    fgrid = np.logspace(-9.7,-7.,50)/g.s
    curves = {}
    for label,kw in [('H=16, rho x1  ',dict(H_hard=16.,rho_boost=1.)),
                     ('H=16, rho x10 ',dict(H_hard=16.,rho_boost=10.)),
                     ('H=16, rho x0.1',dict(H_hard=16.,rho_boost=0.1))]:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            g.build(verbose=False,**kw)
        hc = g.hc_bend(fgrid)
        curves[label] = hc
        # weighted median transition frequency of the hc^2 integrand
        r  = g.res
        w  = (r['W']*r['Mc53']*r['occ']*g.merged_b
                *(1.+g.z_m_b)**(-1./3.)).ravel()
        ft = (g.f_t/(1.+g.z_m_b)).ravel()      # observed-frame
        o  = np.argsort(ft)
        ft_med = np.interp(0.5,np.cumsum(w[o])/np.sum(w),ft[o])
        # effective slope and equivalent gamma in the NANOGrav band
        band = (fgrid>2.e-9/g.s)&(fgrid<3.e-8/g.s)
        alpha = np.polyfit(np.log(fgrid[band]*g.s),np.log(hc[band]),1)[0]
        A_yr  = np.interp(1./g.yr,fgrid,hc)
        print(f"  {label}: f_t,med = {ft_med*g.s:.2e} Hz, "
              f"A_yr = {A_yr:.3e}, slope(2-30nHz) = {alpha:.3f} "
              f"-> gamma_eff = {3.-2.*alpha:.2f}")
    print("  (pure GW driving: slope -2/3, gamma = 13/3 = 4.33; "
          "NANOGrav 15yr free fit: gamma = 3.2 +- 0.6)")

    # --- figure ------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(5.6,4.3))
    for (label,hc),c in zip(curves.items(),['C0','C1','C2']):
        ax.loglog(fgrid*g.s,hc,color=c,label=label)
    ref = curves['H=16, rho x1  '][-1]*(fgrid/fgrid[-1])**(-2./3.)
    ax.loglog(fgrid*g.s,ref,'k:',lw=.8,label=r'pure $f^{-2/3}$')
    ax.errorbar([1./g.yr*g.s],[2.4e-15],yerr=[[0.6e-15],[0.7e-15]],fmt='o',
                color='C3',label='NANOGrav 15yr')
    ax.set_xlabel(r'$f$ [Hz]')
    ax.set_ylabel(r'$h_c(f)$')
    ax.legend(fontsize=7)
    fig.tight_layout()
    os.makedirs(OUTDIR,exist_ok=True)
    fig.savefig(os.path.join(OUTDIR,"spectral_bend.png"),dpi=160)
    print(f"  saved: {OUTDIR}/spectral_bend.png")


if __name__ == "__main__":
    main()
