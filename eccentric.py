"""
eccentric.py -- h_c(f) for an eccentric binary population coupled to
stellar hardening (completes extension 5).

Each binary is assigned an eccentricity e_t at the stellar->GW transition
frequency f_t (from spectral_bend). Below f_t the eccentricity is held
constant (stellar-hardening phase); above f_t it follows the Peters (1964)
circularization track a(e) = c0 e^{12/19}/(1-e^2) [1+121/304 e^2]^{870/2299}.
The population spectrum is the harmonic sum (Peters & Mathews 1963):

  h_c^2(f) = pref f^{-4/3} sum_cells base * Phi(f),
  Phi(f)   = sum_n (2/n)^{2/3} g(n,e_n) / [ F(e_n) + x_n^{-10/3} ],

with x_n = f_orb,n/f_orb,t = 2 f_r/(n f_t), e_n = e(x_n) on the track,
F(e) = (1+73/24 e^2+37/96 e^4)/(1-e^2)^{7/2} = sum_n g(n,e), and the
x^{-10/3} term the stellar-hardening drag (as in spectral_bend). The
circular limit e_t=0 reduces exactly to spectral_bend's S(f); the identity
sum_n g(n,e) = F(e) provides a numerical self-check of the g table.

Units: sashimi multiplicative convention (Mpc = s = Msun = 1).
Called manually: python eccentric.py (writes output/eccentric_spectrum.png).
"""

import os
import warnings

import numpy as np
from scipy.special import jv

from spectral_bend import bend_calculator

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def g_peters_mathews(n, e):
    """Relative GW power in harmonic n (Peters & Mathews 1963 eq. 20)."""
    ne = n*e
    b1 = jv(n-2,ne)-2.*e*jv(n-1,ne)+(2./n)*jv(n,ne)+2.*e*jv(n+1,ne)-jv(n+2,ne)
    b2 = jv(n-2,ne)-2.*jv(n,ne)+jv(n+2,ne)
    return n**4/32.*(b1**2+(1.-e**2)*b2**2+4./(3.*n**2)*jv(n,ne)**2)


def F_enhance(e):
    """Peters (1964) enhancement F(e) = sum_n g(n,e)."""
    return (1.+73./24.*e**2+37./96.*e**4)/(1.-e**2)**3.5


def peters_track(e_t, Ne=400):
    """
    x(e) = f_orb(e)/f_orb(e_t) along the pure-GW Peters track, inverted to
    e(log x). Returns (logx_grid, e_grid) with e=e_t at x<=1.
    """
    if e_t<=0.:
        return np.array([0.,1.]), np.array([0.,0.])
    e  = np.linspace(1.e-5,e_t,Ne)
    gp = e**(12./19.)/(1.-e**2)*(1.+121./304.*e**2)**(870./2299.)
    x  = (gp/gp[-1])**-1.5          # x=1 at e_t, grows as e->0
    return np.log(x[::-1]), e[::-1]  # ascending log x, descending e


class eccentric_calculator(bend_calculator):
    """h_c(f) with per-binary eccentric harmonic spectra."""

    def setup_harmonics(self, n_max=600, Ne_tab=140):
        self.n_max  = n_max
        self.e_tab  = np.linspace(0.,0.95,Ne_tab)
        self.g_tab  = np.zeros((n_max+1,Ne_tab))
        for n in range(1,n_max+1):
            self.g_tab[n] = g_peters_mathews(n,np.clip(self.e_tab,1.e-8,None))
        self.g_tab[2,0] = 1.  # exact circular limit
        cov = np.sum(self.g_tab,axis=0)/F_enhance(self.e_tab)
        self.harmonic_coverage = cov
        return cov

    def _n_cut(self, e_t, coverage=0.999):
        """Smallest n_max capturing `coverage` of F(e_t) (review finding:
        a fixed cut biases h_c low by ~8-9% at e_t=0.95)."""
        if e_t<=0.:
            return 2
        j    = np.searchsorted(self.e_tab,e_t)
        j    = min(j,len(self.e_tab)-1)
        cumg = np.cumsum(self.g_tab[:,j])
        k    = np.searchsorted(cumg,coverage*F_enhance(self.e_tab[j]))
        if k>=self.n_max:
            warnings.warn(f"harmonic coverage <{coverage} at e_t={e_t}; "
                          f"increase n_max")
            return self.n_max
        return max(int(k)+1,2)

    def hc_ecc(self, f, e_t):
        """h_c(f) with eccentricity e_t at the transition frequency."""
        r    = self.res
        pref = 4.*self.G**(5./3.)/(3.*np.pi**(1./3.)*self.c**2)
        base = (r['W']*r['Mc53']*r['occ']*self.merged_b
                   *(1.+self.z_m_b)**(-1./3.)*self._cell_volumes()).ravel()
        zfac = (1.+self.z_m_b).ravel()
        ft   = self.f_t.ravel()
        keep = base>1.e-8*np.max(base)
        base,zfac,ft = base[keep],zfac[keep],ft[keep]
        self._n_kept = int(np.sum(keep))

        lx_tr,e_tr = peters_track(e_t)
        n_use = self._n_cut(e_t)
        out = np.zeros_like(np.atleast_1d(f))
        for i,fi in enumerate(np.atleast_1d(f)):
            fr  = zfac*fi
            Phi = np.zeros_like(fr)
            for n in range(1,n_use+1):
                x   = 2.*fr/(n*ft)
                e_n = np.interp(np.log(np.clip(x,1.e-300,None)),
                                lx_tr,e_tr,left=e_t,right=0.)
                g_n = np.interp(e_n,self.e_tab,self.g_tab[n])
                F_n = F_enhance(e_n)
                Phi += (2./n)**(2./3.)*g_n/(F_n+x**(-10./3.))
            out[i] = np.sqrt(pref*fi**(-4./3.)*np.sum(base*Phi))
        return out


def main():
    g = eccentric_calculator()
    cov = g.setup_harmonics()
    print("=== eccentric population spectrum ===")
    print(f"  harmonic-sum coverage sum(g)/F at e=0.9: {np.interp(0.9,g.e_tab,cov):.3f}"
          f" (n_max={g.n_max})")

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        g.build(H_hard=16.,rho_boost=1.,verbose=False)

    fgrid = np.logspace(-9.7,-7.,36)/g.s
    # circular-limit validation against spectral_bend
    hc0   = g.hc_ecc(fgrid,0.)
    hcref = g.hc_bend(fgrid)
    print(f"  e_t=0 vs spectral_bend: max rel dev = "
          f"{np.max(np.abs(hc0/hcref-1.))*100:.2f} %")

    curves = {0.: hc0}
    band   = (fgrid>2.e-9/g.s)&(fgrid<3.e-8/g.s)
    for e_t in [0.3,0.6,0.9]:
        curves[e_t] = g.hc_ecc(fgrid,e_t)
    print("  e_t   A_yr        slope(2-30nHz)  gamma_eff")
    for e_t,hc in curves.items():
        alpha = np.polyfit(np.log(fgrid[band]*g.s),np.log(hc[band]),1)[0]
        A_yr  = np.interp(1./g.yr,fgrid,hc)
        print(f"  {e_t:.1f}   {A_yr:.3e}   {alpha:13.3f}  {3.-2.*alpha:9.2f}")
    print("  (NANOGrav 15yr free fit: gamma = 3.2 +- 0.6)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(5.6,4.3))
    for (e_t,hc),c in zip(curves.items(),['k','C0','C1','C2']):
        ax.loglog(fgrid*g.s,hc,color=c,label=f'$e_t={e_t:.1f}$')
    ax.errorbar([1./g.yr*g.s],[2.4e-15],yerr=[[0.6e-15],[0.7e-15]],fmt='o',
                color='C3',label='NANOGrav 15yr')
    ax.set_xlabel(r'$f$ [Hz]')
    ax.set_ylabel(r'$h_c(f)$')
    ax.set_title(r'stellar hardening + eccentricity ($H=16$, $\rho\times1$)')
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(OUTDIR,exist_ok=True)
    fig.savefig(os.path.join(OUTDIR,"eccentric_spectrum.png"),dpi=160)
    print(f"  saved: {OUTDIR}/eccentric_spectrum.png")


if __name__ == "__main__":
    main()
