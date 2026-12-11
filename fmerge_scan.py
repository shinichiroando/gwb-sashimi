"""
fmerge_scan.py -- systematic-error scan of the galaxy-merger threshold
f_merge (satellite is 'merged' when r < f_merge * rvir_host).

Chandrasekhar dynamical friction is used as written (no free rescaling),
so the scan measures the raw sensitivity to the threshold. Reported: the
pure-power-law
amplitude A_yr = h_c(1/yr) and the W-weighted stalled fraction at
tau_hard = 0.5 Gyr.

Called manually: python fmerge_scan.py (writes output/fmerge_scan.npz)
"""

import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gwb_sashimi import gwb_calculator

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

F_MERGE = np.array([0.02, 0.035, 0.05, 0.07, 0.10])


def main():
    g = gwb_calculator()
    # match the paper's fiducial: Sheth-Tormen at its native virial mass
    # definition, and the co-evolving primary. Without these the scan runs
    # the pre-2026-07-12 configuration and its A_yr / stalled fraction do
    # not correspond to any number quoted in the paper.
    g.hmf_kind = "stvir"
    A_yr, stall, A_orb = [], [], []
    for fm in F_MERGE:
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g.compute(delay="tidal", growth="coev", sigma_dex=0.33,
                      tau_hard=0.5*g.Gyr,
                      tidal_kwargs=dict(f_merge=fm, n_eta=1),
                      verbose=False)
        a  = g.hc(np.array([1./g.yr]))[0]
        r  = g.res
        wv = (r["W"]*r["occ"]*g._cell_volumes())
        fs = 1.-np.sum(wv*r["f_merged"])/np.sum(wv)
        A_yr.append(a)
        stall.append(fs)
        A_orb.append(1.)
        print(f"  f_merge={fm:.3f}: A_yr={a:.3e}  "
              f"stalled={fs*100:.1f}%  [{time.time()-t0:.0f} s]", flush=True)

    A_yr, stall, A_orb = map(np.array, (A_yr, stall, A_orb))
    i0 = int(np.argmin(np.abs(F_MERGE-0.05)))
    print(f"  spread vs f_merge=0.05: A_yr {np.min(A_yr/A_yr[i0]-1.)*100:+.1f}%"
          f" .. {np.max(A_yr/A_yr[i0]-1.)*100:+.1f}%")
    os.makedirs(OUTDIR, exist_ok=True)
    np.savez(os.path.join(OUTDIR, "fmerge_scan.npz"),
             f_merge=F_MERGE, A_orb=A_orb, A_yr=A_yr, stall_frac=stall)
    print(f"  saved: {OUTDIR}/fmerge_scan.npz", flush=True)


if __name__ == "__main__":
    main()
