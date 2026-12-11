"""
hmf_scan.py -- sensitivity of the GWB amplitude to the halo mass function,
with CONSISTENT spherical-overdensity (SO) mass definitions.

The pipeline's native halo mass is M200c (200 x critical; sashimi Mzzi /
Na_calc). Different mass-function fits are calibrated on DIFFERENT halo
mass definitions, so a fair swap must express each one as the abundance of
the SAME physical M200c halos. We do that here, converting the SO mass
with sashimi's own Correa+15 concentration and an exact NFW solve, and
carrying the Jacobian dln M_def / dln M200c.

Mass definitions (literature-verified):
  * Sheth-Tormen 1999   : spherical-overdensity VIRIAL (Bryan-Norman Delta_vir,
                          rel critical; NOT FOF(0.2) -- that is a later
                          misattribution). ~180x mean only in the EdS limit.
                          Primary: M200c -> M_vir. 180m/200m kept as an
                          EdS-limit sensitivity bracket.
  * Tinker et al. 2008  : SO Delta relative to MEAN; we set Delta = 200/Om(z)
                          so it describes M200c EXACTLY, no NFW needed
  * Shirasaki+2021      : Bryan-Norman virial, Delta_vir relative to CRITICAL
  * sashimi / pipeline  : M200c (Correa+15 c-M and MAH are both M200c)

Conversion (exact NFW): for target overdensity Delta_c relative to critical,
  M_Delta / M200c = f(y)/f(c),  with y solving  f(y)/y^3 = (Delta_c/200) f(c)/c^3,
  f(x) = ln(1+x) - x/(1+x),  c = c200c(M200c,z).
Delta_c = Delta (if rel critical) or Delta*Om(z) (if rel mean).

Everything else is held fixed (Y11 kernel, tidal delay, tau_hard=0.5 Gyr,
sigma_dex=0.33). Writes paper/hmf_numbers.tex.

Units: multiplicative (Mpc = s = Msun = 1). Run: python hmf_scan.py
"""

import os
import warnings

import numpy as np

from gwb_sashimi import gwb_calculator

HERE = os.path.dirname(os.path.abspath(__file__))


class gwb_hmf(gwb_calculator):
    """gwb_calculator with a switchable, SO-consistent halo mass function.

    The mass-function logic (dispatch, SO conversion, and the ST/Tinker/SIA
    multiplicities) now lives in gwb_calculator.hmf_dndlnM so the MCMC
    pipeline and this scan share ONE implementation; here we only select it.

    hmf_kind:
      'st'      -- Sheth-Tormen LITERALLY at M200c (pipeline fiducial).
      'stvir'   -- Sheth-Tormen at its native Bryan-Norman VIRIAL definition
                   (M200c -> M_vir); primary ST-consistent number.
      'st180m' / 'st200m' -- ST at 180x / 200x mean (EdS-limit brackets).
      'tinker08'-- Tinker08 with Delta_mean = 200/Om(z) (== M200c exactly).
      'sia21'   -- Shirasaki+21 at Bryan-Norman virial (M200c -> M_vir).
    """

    def __init__(self, hmf_kind="st"):
        super().__init__()
        self.hmf_kind = hmf_kind


def validate_conversion():
    """Check the exact NFW converter against sashimi's own Mvir_from_M200_fit
    for the Bryan-Norman virial definition."""
    g = gwb_hmf("st")
    M = np.array([1.e12, 1.e13, 1.e14, 1.e15])*g.Msun
    z = 0.5
    Mdef, _ = g.MDelta_and_jac(M, z, g.Delc_bn(z), "crit")
    mv_fit = g.Mvir_from_M200_fit(M, z)
    print("  M200c-> Mvir  (this exact NFW vs sashimi fit), z=0.5:")
    print("    ratio Mvir/M200c (ours): "
          + np.array2string(Mdef/M, precision=3))
    print("    ratio Mvir/M200c (fit) : "
          + np.array2string(mv_fit/M, precision=3))
    print("    max frac diff vs fit   : "
          + f"{np.max(np.abs(Mdef/mv_fit-1.)):.4f}")


def run(kind):
    g = gwb_hmf(kind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # growth="coev" is the paper fiducial; compute() defaults to
        # "frozen", so it MUST be passed explicitly here.
        g.compute(kernel="yang", delay="tidal", growth="coev",
                  sigma_dex=0.33, tau_hard=0.5*g.Gyr, verbose=False)
        return g.hc(np.array([1./g.yr]))[0]


def main():
    validate_conversion()

    # sanity: mass-function ratios at z=0.5 before the full run
    g = gwb_hmf("st")
    Mtest = np.array([1.e12, 1.e13, 1.e14])*g.Msun
    st = g.hmf_dndlnM(Mtest, 0.5)
    for kind in ("stvir", "st180m", "st200m", "tinker08", "sia21"):
        alt = gwb_hmf(kind).hmf_dndlnM(Mtest, 0.5)
        print(f"  {kind:9s}/st  dn/dlnM @1e12/1e13/1e14, z=0.5: "
              + np.array2string(alt/st, precision=3))

    kinds = ("st", "stvir", "st180m", "st200m", "tinker08", "sia21")
    vals = {k: run(k) for k in kinds}
    a0 = vals["st"]
    print(f"\n  A_yr(st, M200c literal, fiducial) = {a0:.4e}")
    for k in kinds[1:]:
        print(f"  A_yr({k:9s}) = {vals[k]:.4e}   "
              f"({100.*(vals[k]/a0-1.):+.1f}% vs fiducial)")

    # ST's native definition is Bryan-Norman VIRIAL (stvir), same as SIA;
    # 180m/200m are only the EdS-limit brackets.
    #   (i)  mass-DEFINITION consistency of the fiducial: stvir vs st-literal.
    #   (ii) mass-function FIT spread at a consistent definition:
    #        tinker (M200c) & sia (virial) vs the consistent stvir.
    stc = vals["stvir"]
    dstdef = 100.*(stc/a0-1.)                    # ST mass-def effect (virial)
    dst180 = 100.*(vals["st180m"]/a0-1.)         # EdS-limit bracket (180m)
    dst200 = 100.*(vals["st200m"]/a0-1.)         # EdS-limit bracket (200m)
    dtinkfit = 100.*(vals["tinker08"]/stc-1.)    # pure fit: Tinker vs ST(vir)
    dsiafit = 100.*(vals["sia21"]/stc-1.)        # pure fit: SIA   vs ST(vir)
    dstbr = 100.*(vals["st180m"]/stc-1.)         # ST def residual: 180m vs virial
    dt = 100.*(vals["tinker08"]/a0-1.)           # tinker vs literal fiducial
    ds = 100.*(vals["sia21"]/a0-1.)              # sia    vs literal fiducial
    # (illustrative only) naive amplitude-implied Delta_KH shift; the ACTUAL
    # re-fit shift is \dkhshiftmf=+0.02 from the MCMC (make_numbers.py). Not
    # emitted to hmf_numbers.tex to avoid contradicting the measured value.
    rmax = min(stc, vals["tinker08"], vals["sia21"])/a0
    dkhmf = -(6./5.)*np.log10(rmax)
    out = os.path.join(HERE, "paper", "hmf_numbers.tex")
    with open(out, "w") as f:
        f.write("%% AUTO-GENERATED by hmf_scan.py; do not edit by hand\n")
        f.write("%% SO-consistent at M200c. A_yr(st literal)=%.4e\n" % a0)
        f.write("%% stvir=%.4e st180m=%.4e st200m=%.4e tinker08=%.4e sia21=%.4e\n"
                % (stc, vals["st180m"], vals["st200m"], vals["tinker08"],
                   vals["sia21"]))
        f.write("\\newcommand{\\dAstdef}{%+.1f\\%%}\n" % dstdef)
        f.write("\\newcommand{\\dAstdefabs}{%.1f\\%%}\n" % abs(dstdef))
        f.write("\\newcommand{\\dAsteds}{%+.1f\\%%}\n" % dst180)   # 180m bracket
        f.write("\\newcommand{\\dAstedstwo}{%+.1f\\%%}\n" % dst200)
        f.write("\\newcommand{\\dAtinkfit}{%+.1f\\%%}\n" % dtinkfit)
        f.write("\\newcommand{\\dAsiafit}{%+.1f\\%%}\n" % dsiafit)
        f.write("\\newcommand{\\dAstbr}{%+.1f\\%%}\n" % dstbr)
        f.write("\\newcommand{\\dAtink}{%+.1f\\%%}\n" % dt)
        f.write("\\newcommand{\\dAsia}{%+.1f\\%%}\n" % ds)
    print(f"  wrote {out}")
    print(f"  ST mass-def (virial) {dstdef:+.1f}% (180m bracket {dst180:+.1f}%); "
          f"pure fit vs ST(vir): tinker {dtinkfit:+.1f}%, sia {dsiafit:+.1f}%; "
          f"implied dkh {dkhmf:+.2f} dex")


if __name__ == "__main__":
    main()
