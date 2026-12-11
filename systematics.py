"""
systematics.py -- the amplitude-systematics table of the paper, computed
rather than typed.

Every entry below used to be a hand-written percentage in the manuscript.
When the delay physics changed (A_orb removed, Chandrasekhar used as
written) they all moved, and nothing flagged it. They are macros now.

Fiducial: Sheth-Tormen at its native virial mass definition, co-evolving
primary, sigma_dex = 0.33, tau_hard = 0.5 Gyr, mean orbit (n_eta = 1).

Called manually: python systematics.py
(`python systematics.py --tex-only` rewrites paper/sys_numbers.tex from
output/systematics.npz without the runs.)
Writes output/systematics.npz and paper/sys_numbers.tex.
"""

import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gwb_sashimi import gwb_calculator

HERE   = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "output")
TEXOUT = os.path.join(HERE, "paper", "sys_numbers.tex")
NPZ    = os.path.join(OUTDIR, "systematics.npz")

TAU_HARD_GYR = 0.5
SIGMA_DEX    = 0.33


def run(g, **kw):
    """A_yr and the W-weighted non-coalesced fraction for one configuration."""
    t0 = time.time()
    base = dict(growth="coev", sigma_dex=SIGMA_DEX,
                tau_hard=TAU_HARD_GYR*g.Gyr, verbose=False)
    base.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.compute(**base)
    A  = g.hc(np.array([1./g.yr]))[0]
    r  = g.res
    wv = (r["W"]*r["occ"]*g._cell_volumes())
    f_not = 1.-np.sum(wv*r["f_merged"])/np.sum(wv)
    tag = ", ".join(f"{k}={v}" for k, v in kw.items())
    print(f"  {tag:<58} A_yr={A:.4e}  not-coalesced={f_not*100:5.1f}%"
          f"  [{time.time()-t0:.0f} s]", flush=True)
    return A, f_not


def main():
    g = gwb_calculator()
    g.hmf_kind = "stvir"

    print("=== delay model, at the fiducial hardening time ===")
    A_td, f_td = run(g, delay="tidal", tidal_kwargs=dict(f_merge=0.05, n_eta=1))
    A_bk, f_bk = run(g, delay="bk08")

    print("=== primary black-hole growth ===")
    A_fro, _ = run(g, delay="tidal", growth="frozen",
                   tidal_kwargs=dict(f_merge=0.05, n_eta=1))

    print("=== infall circularity: marginalized vs the mean orbit ===")
    A_eta, _ = run(g, delay="tidal", tidal_kwargs=dict(f_merge=0.05, n_eta=8))

    print("=== orbit dependence: circularity marginalized, across kappa ===")
    KAPPA = (0., 1.9, 3.0, 3.8)
    d_orbit = 0.
    for kap in KAPPA:
        A_k, _ = run(g, delay="tidal",
                     tidal_kwargs=dict(f_merge=0.05, n_eta=8, kappa_strip=kap))
        d_orbit = max(d_orbit, abs(A_k/A_td-1.))
    print(f"  worst case over kappa {KAPPA}: {d_orbit*100:.2f}%")

    print("=== earliest-coalescence limit (BK08 with no hardening delay) ===")
    A_early, _ = run(g, delay="bk08", tau_hard=0.)

    print("=== merger kernel, against the F10 N-body rate ===")
    print("  (at the FIDUCIAL tidal delay: the kernel systematic is twice as")
    print("   large here as at the BK08 delay, because the tidal delay removes")
    print("   the low-xi satellites where the three kernels disagree most)")
    tk = dict(f_merge=0.05, n_eta=1)
    A_y, _ = run(g, delay="tidal", kernel="yang", tidal_kwargs=tk)
    A_f, _ = run(g, delay="tidal", kernel="fm10", tidal_kwargs=tk)
    A_l, _ = run(g, delay="tidal", kernel="lc",   tidal_kwargs=tk)

    os.makedirs(OUTDIR, exist_ok=True)
    np.savez(NPZ,
             A_tidal=A_td, A_bk08=A_bk, A_frozen=A_fro, A_eta=A_eta,
             A_yang=A_y, A_fm10=A_f, A_lc=A_l,
             A_early=A_early, d_orbit=d_orbit,
             f_not_tidal=f_td, f_not_bk08=f_bk,
             tau_hard_Gyr=TAU_HARD_GYR, sigma_dex=SIGMA_DEX)
    write_tex(np.load(NPZ))


def write_tex(c):
    """Derive every quoted number from the cached run outputs `c` and write
    TEXOUT. Split from main() so that a change of formatting does not force
    the runs again."""
    if (float(c["tau_hard_Gyr"]) != TAU_HARD_GYR
            or float(c["sigma_dex"]) != SIGMA_DEX):
        raise ValueError(f"{NPZ} was made at tau_hard = {float(c['tau_hard_Gyr'])} Gyr,"
                         f" sigma_dex = {float(c['sigma_dex'])}; rerun without --tex-only")
    A_td, A_bk = float(c["A_tidal"]), float(c["A_bk08"])
    f_td, f_bk = float(c["f_not_tidal"]), float(c["f_not_bk08"])
    d_delay  = A_td/A_bk-1.
    d_frozen = float(c["A_frozen"])/A_td-1.
    d_eta    = float(c["A_eta"])/A_td-1.
    d_early  = float(c["A_early"])/A_td-1.
    d_yang   = float(c["A_yang"])/float(c["A_fm10"])-1.
    d_lc     = float(c["A_lc"])/float(c["A_fm10"])-1.
    d_orbit  = float(c["d_orbit"])

    # the galaxy-merger threshold scan lives in its own driver; fold its
    # spread into the same table so the manuscript quotes one generated set
    fm_path = os.path.join(OUTDIR, "fmerge_scan.npz")
    fm = np.load(fm_path)
    fm_f, fm_A, fm_s = fm["f_merge"], fm["A_yr"], fm["stall_frac"]
    i0 = int(np.argmin(np.abs(fm_f-0.05)))
    dA_fm = fm_A/fm_A[i0]-1.
    print(f"=== f_merge scan (from {os.path.basename(fm_path)}) ===")
    print(f"  A_yr spread {dA_fm.min()*100:+.1f}% .. {dA_fm.max()*100:+.1f}%,"
          f"  not-coalesced {fm_s.min()*100:.1f}%--{fm_s.max()*100:.1f}%")

    # mean accretion history stretched in z (mah_systematic.py): the
    # +-10% response is the sensitivity to the mean history (cf. the ~10%
    # offset in z between the EPS and simulated medians, Hiroshima+22
    # Fig. 1); the symmetric average of the +-30% runs (~1 sigma
    # halo-to-halo scatter in z read off the same figure) is the
    # second-order bias that scatter leaves in A_yr
    mh = np.load(os.path.join(OUTDIR, "mah_systematic.npz"))
    mh_e, mh_A = mh["eps"], mh["A_yr"]
    A0 = float(mh_A[mh_e == 0.][0])
    def _A(e):
        return float(mh_A[np.isclose(mh_e, e)][0])
    d_mah10  = 0.5*(abs(_A(0.1)/A0-1.)+abs(_A(-0.1)/A0-1.))
    d_mah20  = 0.5*(abs(_A(0.2)/A0-1.)+abs(_A(-0.2)/A0-1.))
    d_scat30 = abs(0.5*(_A(0.3)+_A(-0.3))/A0-1.)

    print("\n=== summary ===")
    for k, v in (("tidal vs fixed-mass delay", d_delay),
                 ("frozen vs co-evolving BH masses", d_frozen),
                 ("circularity marginalized vs mean orbit", d_eta),
                 ("Y11 kernel vs F10", d_yang),
                 ("raw LC93 kernel vs F10", d_lc)):
        print(f"  {k:<42s} {v*100:+6.2f}%")
    print(f"  non-coalesced by z=0: tidal {f_td*100:.1f}%  BK08 {f_bk*100:.1f}%")
    print(f"  A_yr: tidal {A_td:.3e}  BK08 {A_bk:.3e}")

    def pct(x, d=1, signed=True):
        s = "+" if (signed and x >= 0) else ""
        return f"{s}{x*100:.{d}f}\\%"

    def amp(a):
        # two decimals, by the author's choice (2026-10-29): 1.64 and 1.45
        # give 11.6% by hand against the quoted 11.2%, and that is accepted
        e = int(np.floor(np.log10(a)))
        return f"{a/10.**e:.2f}\\times 10^{{{e}}}"

    lines = [
        "%% AUTO-GENERATED by systematics.py; do not edit by hand",
        f"%% tau_hard = {TAU_HARD_GYR} Gyr, sigma_dex = {SIGMA_DEX}, stvir, coev",
        f"\\newcommand{{\\dAdelay}}{{{pct(d_delay)}}}",
        f"\\newcommand{{\\dAdelayabs}}{{{pct(abs(d_delay), signed=False)}}}",
        # integer-percent variant for prose where 0.1% is false precision
        f"\\newcommand{{\\dAdelayabsr}}{{{pct(abs(d_delay), d=0, signed=False)}}}",
        f"\\newcommand{{\\dAfrozen}}{{{pct(d_frozen)}}}",
        f"\\newcommand{{\\dAfrozenabs}}{{{pct(abs(d_frozen), signed=False)}}}",
        f"\\newcommand{{\\dAeta}}{{{pct(abs(d_eta), signed=False)}}}",
        f"\\newcommand{{\\dAorbit}}{{{pct(d_orbit, signed=False)}}}",
        f"\\newcommand{{\\dAkernel}}{{{pct(d_yang)}}}",
        f"\\newcommand{{\\dAkernelabs}}{{{pct(abs(d_yang), signed=False)}}}",
        f"\\newcommand{{\\dAlc}}{{{pct(d_lc, d=0)}}}",
        f"\\newcommand{{\\dAlcabs}}{{{pct(abs(d_lc), d=0, signed=False)}}}",
        # how much the N-body recalibration buys, at the fiducial
        f"\\newcommand{{\\dAkernelgain}}{{{abs(d_lc)/abs(d_yang):.0f}}}",
        f"\\newcommand{{\\Ayrtidal}}{{{amp(A_td)}}}",
        f"\\newcommand{{\\Ayrbk}}{{{amp(A_bk)}}}",
        f"\\newcommand{{\\fnotfidT}}{{{f_td*100:.0f}\\%}}",
        f"\\newcommand{{\\fnotfidB}}{{{f_bk*100:.0f}\\%}}",
        f"\\newcommand{{\\dAearliest}}{{{pct(abs(d_early), signed=False)}}}",
        f"\\newcommand{{\\dAdelayup}}{{{pct(A_bk/A_td-1.)}}}",
        # A_yr ~ 10^(5 dkh/6), so an amplitude ratio maps to a dex offset
        f"\\newcommand{{\\dkhfrozen}}{{{1.2*np.log10(1./(1.+d_frozen)):.2f}}}",
        f"\\newcommand{{\\dkhearly}}{{{1.2*np.log10(1.+d_early):.2f}}}",
        "\\newcommand{\\dAfmlist}{"
        + ", ".join(f"{v*100:+.1f}" for v in dA_fm) + "\\%}",
        f"\\newcommand{{\\dAfmlo}}{{{pct(dA_fm.min())}}}",
        f"\\newcommand{{\\dAfmhi}}{{{pct(dA_fm.max())}}}",
        f"\\newcommand{{\\fnotfmlo}}{{{fm_s.min()*100:.1f}\\%}}",
        f"\\newcommand{{\\fnotfmhi}}{{{fm_s.max()*100:.1f}\\%}}",
        "\\newcommand{\\fnotfmlist}{"
        + ", ".join(f"{v*100:.1f}" for v in fm_s) + "\\%}",
        f"\\newcommand{{\\dAmah}}{{{pct(d_mah10, d=0, signed=False)}}}",
        f"\\newcommand{{\\dAmahtw}}{{{pct(d_mah20, d=0, signed=False)}}}",
        f"\\newcommand{{\\dAmahscat}}{{{pct(d_scat30, d=0, signed=False)}}}",
        "\\newcommand{\\fmergelist}{"
        + ", ".join(f"{v:g}" for v in fm_f) + "}",
    ]
    with open(TEXOUT, "w") as fh:
        fh.write("\n".join(lines)+"\n")
    print(f"\n  saved: {TEXOUT}")
    print("\n".join(lines))


if __name__ == "__main__":
    if "--tex-only" in sys.argv[1:]:
        write_tex(np.load(NPZ))
    else:
        main()
