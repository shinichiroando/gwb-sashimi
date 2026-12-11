"""
mcmc_model_dkhp.py -- M_BH normalization growing as a FIXED power of (1+z):

    M_BH(z) = M_BH,KH13 * 10^delta_0 * (1+z)^p ,
    i.e. delta_KH(z) = delta_0 + p log10(1+z),   p fixed (default 1),

the form NANOGrav (2025) found to reproduce the GWB amplitude with
p = 1.04 +- 0.5.  Fixing p leaves the same five free parameters as the
fiducial model, theta = (delta_0, sigma_dex, tau_hard[Gyr], e_t,
log10 rho_x), with the fiducial priors.  The host is painted at its
galaxy-merger epoch z_gal and the satellite at infall z_acc, exactly as
in mcmc_model_dkhz; only the redshift variable changes, from z/(1+z) to
log10(1+z).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcmc_model import PRIOR_LO, PRIOR_HI, PARAM_NAMES
from mcmc_model_dkhz import fast_evaluator_dkhz

P_FIXED = 1.0


class fast_evaluator_dkhp(fast_evaluator_dkhz):
    """h_c with delta_KH(z) = delta_0 + p log10(1+z), p fixed."""

    def __init__(self, cache_path, p=P_FIXED, **kw):
        fast_evaluator_dkhz.__init__(self, cache_path, **kw)
        self.p = float(p)
        # x = z/(1+z) in the parent, so 1+z = 1/(1-x); switch to log10(1+z)
        self.x_gal = np.log10(1./(1.-self.x_gal))
        self.x_acc = np.log10(1./(1.-self.x_acc))

    def theta6(self, theta):
        d0, sigma_dex, tau_gyr, e_t, lg_rb = theta
        return (d0, self.p, sigma_dex, tau_gyr, e_t, lg_rb)

    def hc_model(self, theta, f=None):
        return fast_evaluator_dkhz.hc_model(self, self.theta6(theta), f=f)

    def lnprior(self, theta):
        t = np.asarray(theta)
        if np.all(t >= PRIOR_LO) and np.all(t <= PRIOR_HI):
            return 0.
        return -np.inf


PARAM_NAMES_P = ["delta_0"]+list(PARAM_NAMES[1:])


def _validate():
    """p = 0 must reproduce the fiducial 5-parameter model."""
    from mcmc_model import fast_evaluator, OUTDIR
    cache = os.path.join(OUTDIR, "mcmc_cache_tidal.npz")
    ev5 = fast_evaluator(cache)
    ev0 = fast_evaluator_dkhp(cache, p=0.)
    ev1 = fast_evaluator_dkhp(cache, p=1.)
    for th in ([0.36, 0.5, 3.0, 0.4, 1.0], [0., 0.3, 1.0, 0.5, 0.]):
        dev = np.max(np.abs(ev0.hc_model(th)/ev5.hc_model(th)-1.))
        r1  = ev1.hc_model(th)[0]/ev5.hc_model(th)[0]
        print(f"theta={th}: p=0 max|dev|={dev:.1e}; p=1 h_c(f1) ratio={r1:.3f}")


if __name__ == "__main__":
    _validate()
