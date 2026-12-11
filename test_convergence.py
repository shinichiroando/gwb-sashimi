"""
test_convergence.py -- grid convergence and parameter sensitivity of A_yr.

Called manually: python gwb_dev/test_convergence.py
Writes no data files; prints a table only.
"""

import time

import numpy as np

from gwb_sashimi import gwb_calculator


# The paper fiducial. compute() defaults to bk08 + frozen and the
# calculator to hmf_kind='st', so these MUST be passed explicitly or the
# convergence table is measured at a configuration the paper never uses.
FIDUCIAL = dict(kernel='yang', delay='tidal', growth='coev', sigma_dex=0.33,
                tidal_kwargs=dict(f_merge=0.05, n_eta=1))


def a_yr(g, **kwargs):
    t0 = time.time()
    kw = dict(FIDUCIAL)
    kw.update(kwargs)
    g.compute(verbose=False, **kw)
    A = g.hc(np.array([1./g.yr]))[0]
    return A, time.time()-t0


def main():
    g = gwb_calculator()
    g.hmf_kind = 'stvir'          # paper fiducial mass-function definition

    print("=== grid convergence ===")
    A,dt = a_yr(g)
    print(f"  fiducial (36x48x64):            A_yr = {A:.3e}  [{dt:.1f} s]")
    A,dt = a_yr(g,N_M0=54,Nz=72,N_ma=96)
    print(f"  fine     (54x72x96):            A_yr = {A:.3e}  [{dt:.1f} s]")
    # the doubling quoted in Appendix B
    A,dt = a_yr(g,N_M0=72,Nz=96,N_ma=128)
    print(f"  doubled  (72x96x128):           A_yr = {A:.3e}  [{dt:.1f} s]")
    A,dt = a_yr(g,logM0max=16.2,logmamin=9.,logmamax=16.,zmax=8.,
                N_M0=54,Nz=72,N_ma=96)
    print(f"  extended ranges (M0<10^16.2, ma>10^9, z<8): A_yr = {A:.3e}  [{dt:.1f} s]")

    print("=== parameter sensitivity (fiducial grid) ===")
    for th_gyr in [0.,0.5,1.,3.]:
        A,dt = a_yr(g,tau_hard=th_gyr*g.Gyr)
        print(f"  tau_hard = {th_gyr:.1f} Gyr:  A_yr = {A:.3e}")
    for sd in [0.,0.2,0.32,0.4]:
        A,dt = a_yr(g,sigma_dex=sd)
        print(f"  sigma_dex = {sd:.2f}:      A_yr = {A:.3e}")
    for eta in [0.3,0.5,0.7]:
        A,dt = a_yr(g,eta_circ=eta)
        print(f"  eta_circ = {eta:.1f}:       A_yr = {A:.3e}")

    print("=== stripping-march step convergence ===")
    ref = None
    for ns in [250, 500, 1000]:
        A,dt = a_yr(g, tidal_kwargs=dict(f_merge=0.05, n_eta=1, n_step=ns))
        ref = A if ns == 500 else ref
        print(f"  n_step = {ns:4d}:         A_yr = {A:.4e}")

    print("=== spectral slope check ===")
    g.compute(verbose=False)
    f = np.array([1.e-9,1.e-8])/g.s
    hc = g.hc(f)
    slope = np.log(hc[1]/hc[0])/np.log(f[1]/f[0])
    print(f"  d ln h_c / d ln f = {slope:.4f} (expect -2/3)")


if __name__ == "__main__":
    main()
