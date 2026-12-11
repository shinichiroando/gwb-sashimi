"""
test_fm10.py -- validate the Yang et al. (2011) accretion-rate kernel against
the N-body-calibrated halo merger rate of Fakhouri, Ma & Boylan-Kolchin (2010).

This is the key validation flagged for the GWB application: the GWB amplitude
is driven by major mergers (xi -> 1) of massive halos, a regime where raw EPS
(Lacey-Cole) rates are known to deviate from simulations.

Called manually: python gwb_dev/test_fm10.py
No file I/O; prints a comparison table.
"""

import numpy as np

from gwb_sashimi import gwb_calculator


def fm10_rate(g, M, xi, z):
    """FM10 eq. (1): mean mergers per halo per dxi per dz (Millennium I+II fit)."""
    A, xit = 0.0104, 9.72e-3
    return A*(M/(1.2e12*g.Msun))**0.133*xi**-1.995 \
             *np.exp((xi/xit)**0.263)*(1.+z)**0.0993


def main():
    g  = gwb_calculator()
    xi = np.logspace(-2.,0.,60)

    print("ratio [Yang+11 (sashimi Na_calc)] / [Fakhouri-Ma-BK 2010 N-body fit]")
    print("  dN/(dxi dz) per halo; host mass M(z) at the merger epoch")
    header = "  z     M(z)/Msun   " + "".join([f"xi={x:.2f}  " for x in [0.01,0.03,0.1,0.3,1.0]])
    print(header)
    for z0 in [0.1,0.5,1.,2.]:
        for lgM in [12.,13.,14.]:
            # find M0 (z=0 mass) whose main branch has mass 10^lgM at z0
            M0g  = np.logspace(lgM-0.2,lgM+2.,400)*g.Msun
            Mzg  = g.Mzzi(M0g,z0,0.)
            M0   = np.interp(10.**lgM*g.Msun,Mzg,M0g)
            Mz   = np.interp(np.log10(M0/g.Msun),np.log10(M0g/g.Msun),Mzg/g.Msun)*g.Msun
            ma   = xi*Mz
            zarr = np.array([z0])
            Na   = g.Na_calc(ma,zarr,M0,z0=0.,N_herm=20,Nrand=1000,Na_model=3)[0]
            ours = Na/(xi*(1.+z0))          # d2N/(dln ma dln(1+z)) -> dN/(dxi dz)
            fm   = fm10_rate(g,Mz,xi,z0)
            ratio = ours/fm
            picks = [np.interp(x,xi,ratio) for x in [0.01,0.03,0.1,0.3,1.0]]
            print(f"  {z0:.1f}   1e{lgM:.0f}      " +
                  "".join([f"{p:7.2f}  " for p in picks]))
    print()
    print("(1 = perfect agreement; FM10 uses FoF masses & descendant-based")
    print(" counting, so O(tens of %) offsets are expected even if consistent.)")


if __name__ == "__main__":
    main()
