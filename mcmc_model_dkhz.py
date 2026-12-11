"""
mcmc_model_dkhz.py -- redshift-evolving M_BH normalization extension of
mcmc_model.fast_evaluator (robustness analysis of the paper).

Replaces the constant offset delta_KH of the Kormendy-Ho normalization by

    delta_KH(z) = delta_0 + delta_1 * z/(1+z),

mirroring the Moster+13 z/(1+z) parametrization already used for the
SHMH relation, and evaluated at the epoch each BH mass is PAINTED:
the primary (host) at the galaxy-merger epoch z_gal (= z at the cached
t_gal), the secondary (satellite) at its infall epoch z_acc (the cached
zdist axis).  delta_1 = 0 reproduces mcmc_model.fast_evaluator exactly
(validated below), so the constant-offset fiducial is nested and the
evidence for evolution can be read off with a Savage-Dickey ratio.

Motivation: several 2025-2026 analyses attribute the PTA amplitude
tension to a redshift-EVOLVING M_BH-M_bulge normalization (e.g.
alpha(z) ~ (1+z)^{1.0}) rather than a constant local offset; this
6-parameter refit tests that hypothesis inside the same tidal-delay
population model at the same 43-ms-class likelihood cost.

theta = (delta_0, delta_1, sigma_dex, tau_hard[Gyr], e_t, log10 rho_x).
Uses the SAME cache npz as mcmc_model (no rebuild needed).
Called manually: python mcmc_model_dkhz.py   (nesting validation + timing)
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcmc_model import fast_evaluator, OUTDIR

# flat prior bounds: delta_0, delta_1, sigma_dex, tau_hard, e_t, log10 rho_x
# NOTE (2026-10-09): the upper bound on log10 rho_boost was +1.5 through the
# arXiv v1 posting. The NG15 free spectrum does not bound rho_boost from above
# -- the profile likelihood is flat to within 0.16 in lnL from -1.5 to +4.0 --
# and the old ceiling truncated 59% of the posterior mass, which propagated
# into Delta_KH and into the apparent preference for eccentric binaries. The
# fiducial ceiling is now +4.0. Pass --rho-max 1.5 to reproduce the v1 prior.
PRIOR6_LO = np.array([-1.0, -1.5, 0.02, 0.0, 0.0, -1.5])
PRIOR6_HI = np.array([ 1.0,  1.5, 0.80, 6.0, 0.9,  4.0])
PARAM6_NAMES  = ["delta_0", "delta_1", "sigma_dex", "tau_hard_Gyr",
                 "e_t", "log10_rho_boost"]
PARAM6_LABELS = [r"$\Delta_{{\rm KH},0}$ [dex]", r"$\Delta_{{\rm KH},1}$ [dex]",
                 r"$\sigma_{\rm dex}$", r"$\tau_{\rm hard}$ [Gyr]",
                 r"$e_t$", r"$\log_{10}\rho_\times$"]


class fast_evaluator_dkhz(fast_evaluator):
    """h_c(f; theta6) with delta_KH(z) = delta_0 + delta_1 z/(1+z)."""

    def __init__(self, cache_path, n_bins=14, base_floor=1.e-9,
                 drop_bins=()):
        fast_evaluator.__init__(self, cache_path, n_bins=n_bins,
                                base_floor=base_floor,
                                drop_bins=drop_bins)
        # painting epochs per cell: host at z_gal (clip: stalled cells have
        # t_gal = inf -> z_gal = 0, but they never enter `merged` anyway),
        # satellite at its infall z_acc (the cached zdist axis, broadcast)
        d = np.load(cache_path, allow_pickle=False)
        z_gal = self.z_of_t(np.clip(self.t_gal, None, self.t0))
        z_acc = np.broadcast_to(d["zdist"].reshape(1, -1, 1),
                                self.W.shape)
        self.x_gal = z_gal/(1.+z_gal)                 # (N_M0, Nz, N_ma)
        self.x_acc = (z_acc/(1.+z_acc)).copy()

    # -- pieces with per-cell mass scale factors ---------------------------

    def chirp53_gh_scaled(self, sigma_dex, A1, A2):
        """<Mc^{5/3}> with per-cell scale factors A1, A2 on m1, m2."""
        m1b, m2b = self.Mbh1_0*A1, self.Mbh2_0*A2
        if sigma_dex <= 0.:
            return m1b*m2b/(m1b+m2b)**(1./3.)
        fac = self._gh_fac**sigma_dex
        out = 0.
        for i in range(self.N_GH):
            m1s = m1b*fac[i]
            for j in range(self.N_GH):
                m2s  = m2b*fac[j]
                out  = out+self._gh_w[i]*self._gh_w[j] \
                            *m1s*m2s/(m1s+m2s)**(1./3.)
        return out

    def f_t_grid_scaled(self, A1, A2, rho_boost):
        """Per-cell stellar->GW transition frequency, scaled masses."""
        m1   = A1*self.Mbh1_0
        m2   = A2*self.Mbh2_0
        Mbin = m1+m2
        sig  = self.sigma_of_mbh(m1)
        rho  = rho_boost*sig**6/(2.*np.pi*self.G**3*Mbin**2)
        a_t  = ((64./(5.*self.H_HARD))*self.G**2*m1*m2*Mbin*sig
                /(self.c**5*rho))**(1./5.)
        return np.sqrt(self.G*Mbin/a_t**3)/np.pi

    # -- model --------------------------------------------------------------

    def hc_model(self, theta, f=None):
        """h_c at frequencies f; theta = (d0, d1, sigma, tau, e_t, lg_rb)."""
        d0, d1, sigma_dex, tau_gyr, e_t, lg_rb = theta
        f = self.fbins if f is None else np.atleast_1d(f)

        A1 = 10.**(d0+d1*self.x_gal)                  # host painted at z_gal
        A2 = 10.**(d0+d1*self.x_acc)                  # satellite at infall
        Mc53   = self.chirp53_gh_scaled(sigma_dex, A1, A2)
        t_m    = self.t_gal+tau_gyr*self.Gyr
        merged = t_m < self.t0
        z_m    = self.z_of_t(np.clip(t_m, None, self.t0))

        base = (self.W*self.occ*Mc53*merged*(1.+z_m)**(-1./3.)
                *self.cellvol).ravel()
        keep = base > self.base_floor*base.max()
        base = base[keep]
        zf   = (1.+z_m).ravel()[keep]
        ft   = self.f_t_grid_scaled(A1, A2, 10.**lg_rb).ravel()[keep]

        Phi_tab = self.phi_table(e_t)
        pref = 4.*self.G**(5./3.)/(3.*np.pi**(1./3.)*self.c**2)
        out  = np.zeros(len(f))
        for i, fi in enumerate(f):
            ly    = np.log(np.clip(zf*fi/ft, 1.e-300, None))
            Phi   = np.interp(ly, self._ly, Phi_tab)
            out[i] = np.sqrt(pref*fi**(-4./3.)*np.sum(base*Phi))
        return out

    # -- posterior -----------------------------------------------------------

    def lnprior(self, theta):
        t = np.asarray(theta)
        if np.all(t >= PRIOR6_LO) and np.all(t <= PRIOR6_HI):
            return 0.
        return -np.inf

    def lnpost(self, theta):
        lp = self.lnprior(theta)
        if not np.isfinite(lp):
            return -np.inf
        return lp+self.like.lnlike_hc(self.hc_model(theta))


def _validate():
    cache = os.path.join(OUTDIR, "mcmc_cache_tidal.npz")
    ev5 = fast_evaluator(cache)
    ev6 = fast_evaluator_dkhz(cache)

    print("=== nesting check: delta_1 = 0 must reproduce the 5-param model ===")
    for th5 in ([0., 0.33, 0.5, 0., 0.],
                [0.37, 0.52, 3.2, 0.79, 0.65],
                [-0.3, 0.10, 1.0, 0.5, -1.0]):
        th6 = [th5[0], 0.]+list(th5[1:])
        h5  = ev5.hc_model(th5)
        h6  = ev6.hc_model(th6)
        dev = np.max(np.abs(h6/h5-1.))
        print(f"  theta5={th5}: max |dev| = {dev:.2e}")

    print("=== effect of delta_1 (at posterior-median remaining params) ===")
    for d1 in (-0.5, 0.5, 1.0):
        h  = ev6.hc_model([0.37, d1, 0.52, 3.2, 0.79, 0.65])
        h0 = ev6.hc_model([0.37, 0., 0.52, 3.2, 0.79, 0.65])
        print(f"  delta_1={d1:+.1f}: h_c(f_1) ratio = {h[0]/h0[0]:.3f}")

    print("=== timing ===")
    th = [0.15, 0.2, 0.3, 1.0, 0.6, 0.2]
    t0 = time.time()
    n  = 20
    for _ in range(n):
        ev6.lnpost(th)
    dt = (time.time()-t0)/n
    print(f"  lnpost: {dt*1000:.0f} ms/eval")


if __name__ == "__main__":
    _validate()
