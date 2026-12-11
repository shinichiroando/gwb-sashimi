"""
mah_systematic.py -- PTA-band effect of the host mass-accretion history.

The framework uses the mean main-branch history of Correa et al. (2015)
(sashimi_c.halo_model.Mzzi / dMdz).  Here the whole history is stretched
in redshift, M(z) -> M(zi + (1+eps)(z-zi)), with dM/dz rescaled by the
chain rule, so that assembly runs earlier (eps > 0) or later (eps < 0).
The perturbation is applied everywhere the history enters (host growth,
subhalo accretion rate, host potential for stripping), and A_yr is
recomputed at the systematics-table fiducial (tidal delay, co-evolving
primary, sigma_dex = 0.33, tau_hard = 0.5 Gyr, mean orbit).

The shift in A_yr is also expressed as the equivalent shift in the
fitted black-hole mass offset, d(Delta_KH) = -(6/5) log10(A/A_0),
since A_yr scales as 10^(5 Delta_KH / 6).

Run: python mah_systematic.py [eps ...]   (default: -0.2 -0.1 0.1 0.2)
Writes output/mah_systematic.npz.
"""

import os
import sys
import time
import warnings
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gwb_sashimi import gwb_calculator

OUTDIR       = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "output")
TAU_HARD_GYR = 0.5
SIGMA_DEX    = 0.33


class stretched_calculator(gwb_calculator):
    """gwb_calculator whose mean accretion history is stretched in z."""

    def __init__(self, eps=0., **kw):
        gwb_calculator.__init__(self, **kw)
        self.eps = float(eps)

    def Mzzi(self, M0, z, zi):
        zs = zi+(1.+self.eps)*(np.asarray(z)-zi)
        return gwb_calculator.Mzzi(self, M0, zs, zi)

    def dMdz(self, M0, z, zi):
        zs = zi+(1.+self.eps)*(np.asarray(z)-zi)
        return (1.+self.eps)*gwb_calculator.dMdz(self, M0, zs, zi)


def amplitude(eps):
    g = stretched_calculator(eps=eps)
    g.hmf_kind = "stvir"
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.compute(delay="tidal", growth="coev", sigma_dex=SIGMA_DEX,
                  tau_hard=TAU_HARD_GYR*g.Gyr, verbose=False,
                  tidal_kwargs=dict(f_merge=0.05, n_eta=1))
    A = float(g.hc(np.array([1./g.yr]))[0])
    print(f"  eps={eps:+.2f}: A_yr={A:.4e}  [{time.time()-t0:.0f} s]",
          flush=True)
    return A


def main():
    eps = [float(x) for x in sys.argv[1:]] or [-0.2, -0.1, 0.1, 0.2]
    eps = [0.]+[e for e in eps if e != 0.]
    with get_context("spawn").Pool(min(len(eps), 8)) as pool:
        A = np.array(pool.map(amplitude, eps))
    dA   = A/A[0]-1.
    ddkh = -1.2*np.log10(A/A[0])
    for e, a, d in zip(eps, dA, ddkh):
        print(f"eps={e:+.2f}: dA/A={a*100:+.1f}%  "
              f"equivalent dDelta_KH={d:+.3f} dex")
    os.makedirs(OUTDIR, exist_ok=True)
    np.savez(os.path.join(OUTDIR, "mah_systematic.npz"),
             eps=np.array(eps), A_yr=A, dA=dA, ddkh=ddkh)


if __name__ == "__main__":
    main()
