"""
make_numbers.py -- generate paper/numbers.tex (posterior-value macros)
from the MCMC chains, so the manuscript always quotes the actual chains.

Macros written:
  \dkhT \sdexT \thardT \etT \lrhobT   tidal-delay posteriors (med +68%)
  \dkhB \etB                          bk08 comparisons
  \dkhval                             abstract headline (= \dkhT)
  \dkhsigT                            P(dkh>0) expressed as sigma
  \fstallT                            posterior stalled fraction (68% CI)

Called manually: python make_numbers.py  (rerun after chains finish)
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OD   = os.path.join(HERE, "output")
OUT  = os.path.join(HERE, "paper", "numbers.tex")


# --- fiducial chain selection ----------------------------------------------
# The fiducial likelihood EXCLUDES the 15.8 nHz bin (Sec. V A). Prefer the
# production 13-bin chains; fall back to the shorter 13-bin run while those
# are still in flight, and only then to the as-published 14-bin chains, which
# are always also read as the "as published" comparison.
# Fiducial chain resolution, in preference order. "_rhowide" are the
# 2026-10-09 refits with the log10 rho_boost ceiling raised from +1.5 to +4.0
# (the NG15 spectrum does not bound it from above; the old ceiling truncated
# 59% of the posterior). "_n13" are the narrow-prior 13-bin chains, now the
# prior systematic. Bare tags are the 14-bin as-published chains.
FID_TIDAL   = ("tidal_n13_rhowide", "tidal_n13", "tidal_no16nhz", "tidal")
FID_BK08    = ("bk08_n13_rhowide", "bk08_n13", "bk08")
FID_LC      = ("lc_n13_rhowide", "lc_n13", "lc")
FID_MM13    = ("mm13_n13_rhowide", "mm13_n13", "mm13")
FID_MH03    = ("mh03_n13_rhowide", "mh03_n13", "mh03")
FID_DKHZ    = ("dkhz_n13_rhowide", "dkhz_n13", "dkhz")
# fixed-power evolution delta_KH(z) = delta_0 + log10(1+z) (p = 1)
FID_DKHP    = ("dkhp1_n13_rhowide",)
# The "retain the 15.8 nHz bin" reference must use the SAME prior as the
# fiducial, or every comparison conflates the bin choice with the prior.
ASPUB_TIDAL = ("tidal_rhowide", "tidal")
RHONARROW   = "tidal_n13"          # the +1.5-ceiling refit, quoted as a systematic


def chain_complete(tag):
    """True only for a FINISHED chain. run_mcmc checkpoints every 500 steps
    with tau = NaN and writes the real tau only at the end, so a finite tau
    is the completion flag. Without this a mid-flight refit would silently
    be picked up as the fiducial."""
    p = os.path.join(OD, f"chain_{tag}.npz")
    if not os.path.exists(p):
        return False
    try:
        return bool(np.all(np.isfinite(np.load(p, allow_pickle=True)["tau"])))
    except Exception:
        return False


def resolve(cands):
    """First tag in cands whose chain exists AND has finished."""
    for t in cands:
        if chain_complete(t):
            return t
    return cands[-1]


def flat_chain(delay):
    path = os.path.join(OD, f"chain_{delay}.npz")
    if not os.path.exists(path):
        return None
    d    = np.load(path, allow_pickle=True)
    ch   = d["chain"]
    tau  = d["tau"]
    n    = ch.shape[0]
    burn = min(int(5*np.nanmax(tau)) if np.all(np.isfinite(tau))
               else n//4, n//2)
    return ch[burn:].reshape(-1, ch.shape[-1])


def _pm(md, lo, hi, digits, signed=False):
    """median with a 68% interval, as BARE math content (no $...$).

    When the two sides agree once rounded to the quoted precision, an
    asymmetric ^{+a}_{-b} is just noise: emit \\pm instead. Only the
    printed digits are compared, so the notation always matches what the
    reader actually sees.
    """
    d  = digits
    up = f"{hi-md:.{d}f}"
    dn = f"{md-lo:.{d}f}"
    s  = "+" if signed else ""
    if up == dn:
        return f"{md:{s}.{d}f} \\pm {up}"
    return f"{md:{s}.{d}f}^{{+{up}}}_{{-{dn}}}"


def qfmt_plain(x, digits=2):
    """BARE math content (no $...$): use inside math mode."""
    lo, md, hi = np.percentile(x, [16, 50, 84])
    return _pm(md, lo, hi, digits)


def qfmt_signed(x, digits=2):
    """BARE math content (no $...$): use inside math mode."""
    lo, md, hi = np.percentile(x, [16, 50, 84])
    return _pm(md, lo, hi, digits, signed=True)


def stall_fractions(fl, n_draw=400, seed=7, delay="tidal"):
    """(pure, posterior-not-coalesced): 'pure' is the W-weighted fraction
    of satellites that NEVER sink (t_gal = inf; permanent tidal-DF stall,
    independent of every sampled parameter). 'not-coalesced' additionally
    counts pairs whose galaxies merged but whose binary has not finished
    tau_hard by z=0 (nuclear, still-hardening binaries -- NOT wandering)."""
    d  = np.load(os.path.join(OD, f"mcmc_cache_{delay}.npz"))
    W  = d["W"]*d["occ"].astype(bool)*d["cellvol"]
    tg = d["t_gal"]
    t0 = float(d["t0"])
    Gyr = 1.e9*float(d["yr"])
    pure = np.sum(W*np.isinf(tg))/np.sum(W)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(fl), min(n_draw, len(fl)))
    out = []
    for i in idx:
        tau = fl[i, 2]*Gyr
        merged = (tg+tau) < t0
        out.append(1.-np.sum(W*merged)/np.sum(W))
    return pure, np.array(out)


def powerlaw_recovery():
    """Power-law refit of the free spectrum through the paper's own
    likelihood, with and without the excluded bin. Flat priors in
    (log10 A, gamma); median and 90% interval, matching Sec. V A."""
    from likelihood_ng15 import ng15_likelihood
    lgA = np.linspace(-16.5, -13.5, 601)
    gg  = np.linspace(1.0, 7.0, 601)

    def quant(w, x):
        c = np.cumsum(w)/np.sum(w)
        return np.interp([0.05, 0.50, 0.95], c, x)

    out = {}
    for key, kw in (("ap", {}), ("fid", dict(drop_bins=(8,)))):
        lk = ng15_likelihood(**kw)
        L = np.array([lk.lnlike_powerlaw(10**a, 13./3.) for a in lgA])
        w = np.exp(L-L.max())
        out[key+"A"] = 10**quant(w, lgA)
        L2 = np.array([[lk.lnlike_powerlaw(10**a, g) for g in gg]
                       for a in lgA])
        W = np.exp(L2-L2.max())
        out[key+"g"] = quant(W.sum(axis=0), gg)
    return out


def main():
    tag_t, tag_b = resolve(FID_TIDAL), resolve(FID_BK08)
    fl_t  = flat_chain(tag_t)
    fl_b  = flat_chain(tag_b)
    tag_ap = resolve(ASPUB_TIDAL)
    fl_ap = flat_chain(tag_ap)               # all 14 bins, fiducial prior
    lines = ["% numbers.tex -- AUTO-GENERATED by make_numbers.py; "
             "do not edit by hand",
             f"% fiducial chains: {tag_t} / {tag_b}  "
             f"(as-published reference: {tag_ap})"]

    # How prior-dominated e_t is, and how much of the density posterior the
    # old +1.5 ceiling used to cut. Both are quoted in Sec. VI A.
    from mcmc_model import PRIOR_LO as _PLO, PRIOR_HI as _PHI
    def _put(m, v):
        lines.append(f"\\newcommand{{\\{m}}}{{{v}}}")
    _put("etpriormed", f"{0.5*(_PLO[3]+_PHI[3]):.2f}")
    _put("rhonarrowceil", "+1.5")
    _put("rhoabovenarrow", f"{(fl_t[:, 4] > 1.5).mean()*100:.0f}\\%")

    # --- quantities the Sec. IV / Sec. VI A rewrite needs, all derived -----
    def _burn(tag):
        _d = np.load(os.path.join(OD, f"chain_{tag}.npz"), allow_pickle=True)
        _t = _d["tau"]
        return _d, min(int(5*np.nanmax(_t)), _d["chain"].shape[0]//2)

    _put("rhoxpriormed", f"{0.5*(_PLO[4]+_PHI[4]):+.2f}")
    _C = np.corrcoef(fl_t.T)
    _put("rhoetcorr", f"{_C[3, 4]:+.2f}")
    _put("rdkhrho", f"{_C[0, 4]:+.2f}")

    try:
        _d, _nb = _burn(tag_t)
        _L = _d["lnp"][_nb:].reshape(-1)
        _rng = []
        for _i in (3, 4):
            _edges = np.linspace(_PLO[_i], _PHI[_i], 21)
            _k = np.clip(np.digitize(fl_t[:, _i], _edges)-1, 0, 19)
            _mx = np.array([_L[_k == j].max() if np.any(_k == j) else np.nan
                            for j in range(20)])
            _rng.append(np.nanmax(_mx)-np.nanmin(_mx))
        _put("lnLflat", f"{max(_rng):.1f}")
    except Exception:
        _put("lnLflat", "$\\cdot\\cdot\\cdot$")

    for _c, _nm in ((1.5, "A"), (2.5, "B"), (3.0, "C"), (3.5, "D"),
                    (4.0, "E")):
        _sub = fl_t[fl_t[:, 4] <= _c]
        _put("dkhceil"+_nm, f"{np.median(_sub[:, 0]):+.2f}")
        _put("pdkhceil"+_nm, f"{(_sub[:, 0] > 0).mean()*100:.0f}\\%")
        _put("dkhloceil"+_nm, f"{np.percentile(_sub[:, 0], 16):+.2f}")

    def _ess(tag):
        _d, _b = _burn(tag)
        _ch, _t = _d["chain"], _d["tau"]
        return (_ch.shape[0]-_b)*_ch.shape[1]/_t, _ch.shape[0]/np.nanmax(_t)
    try:
        _e1, _n1 = _ess(tag_t)
        _e2, _n2 = _ess(tag_b)
        _et = [_e1[3], _e2[3]]
        _rest = np.concatenate([np.delete(_e1, 3), np.delete(_e2, 3)])
        def _rng(lo: float, hi: float) -> str:
            a, b = f"{lo/1e3:.1f}", f"{hi/1e3:.1f}"
            return a if a == b else f"{a}--{b}"
        _put("esset", _rng(min(_et), max(_et)))
        _put("essrest", _rng(_rest.min(), _rest.max()))
        _put("ntauprod", f"{min(_n1, _n2):.0f}")
        _rb = [_ess(resolve(t))[1] for t in (FID_LC, FID_MM13, FID_MH03,
                                             FID_DKHP)]
        _put("ntaurob", f"{min(_rb):.0f}--{max(_rb):.0f}")
    except Exception:
        for _m in ("esset", "essrest", "ntauprod", "ntaurob"):
            _put(_m, "$\\cdot\\cdot\\cdot$")

    # Shift in sigma_dex when the 15.8 nHz bin is retained, in units of the
    # fiducial 68% half-width. Hand-typed as "0.1 sigma" until 2026-10-09.
    if fl_ap is not None:
        _hw = 0.5*(np.percentile(fl_t[:, 1], 84)-np.percentile(fl_t[:, 1], 16))
        _put("sdexshiftaspub",
             f"{abs(np.median(fl_ap[:, 1])-np.median(fl_t[:, 1]))/_hw:.1f}")
    else:
        _put("sdexshiftaspub", "$\\cdot\\cdot\\cdot$")

    try:
        from mcmc_model import fast_evaluator as _fe2
        _ef = _fe2(os.path.join(OD, "mcmc_cache_tidal.npz"),
                   n_bins=14, drop_bins=(8,))
        _ff = _ef.like.freqs_hz
        _fyr = np.array([1./3.15576e7])*_ef.s

        def _hcyr(et):
            return _ef.hc_model([0., 0.33, 0.5, et, 0.], f=_fyr)[0]

        def _ge(et):
            _h = _ef.hc_model([0., 0.33, 0.5, et, 0.])
            return 3.-2.*np.polyfit(np.log(_ff), np.log(_h), 1)[0]
        _put("geffeccA", f"{_ge(0.8):.1f}")
        _put("geffeccB", f"{_ge(0.9):.1f}")
        _grid = np.linspace(0., 0.9, 91)
        _g = np.array([_hcyr(e)/_hcyr(0.) for e in _grid])
        _j = int(np.argmax(_g))
        _put("hcenhmax", f"{(_g[_j]-1.)*100:.0f}\\%")
        _put("etenhmax", f"{_grid[_j]:.2f}")
    except Exception:
        for _m in ("geffeccA", "geffeccB", "hcenhmax", "etenhmax"):
            _put(_m, "$\\cdot\\cdot\\cdot$")

    # Effective spectral slope versus the density factor, over the FITTED
    # band, at the posterior median of the other parameters and e_t = 0.
    # These were hand-typed until 2026-10-09 and had drifted: the quoted pair
    # reproduced the 2-10 nHz band, not the 2-30 nHz band the text named.
    try:
        from mcmc_model import fast_evaluator as _fe
        _ev = _fe(os.path.join(OD, "mcmc_cache_tidal.npz"),
                  n_bins=14, drop_bins=(8,))
        _f = _ev.like.freqs_hz
        _med = np.median(fl_t, axis=0)

        def _geff(lr):
            th = np.array([_med[0], _med[1], _med[2], 0., lr])
            hc = _ev.hc_model(th)
            return 3.-2.*np.polyfit(np.log(_f), np.log(hc), 1)[0]
        _put("gefffband", f"{_f[0]*1e9:.0f}--{_f[-1]*1e9:.0f}")
        for lr, nm in ((0., "one"), (1., "ten"), (2., "hun"),
                       (3., "thou"), (4., "tenthou")):
            _put("geff"+nm, f"{_geff(lr):.2f}")
    except Exception as _e:
        for nm in ("gefffband", "geffone", "gefften", "geffhun",
                   "geffthou", "gefftenthou"):
            _put(nm, "$\\cdot\\cdot\\cdot$")

    # Prior ranges, read off the fiducial chain so Table I can never disagree
    # with the sampler that produced the posterior.
    _d = np.load(os.path.join(OD, f"chain_{tag_t}.npz"), allow_pickle=True)
    if "prior_hi" in _d.files:
        _hi = float(np.atleast_1d(_d["prior_hi"])[4])
    else:
        _hi = 1.5
    lines.append(f"\\newcommand{{\\rhoxpriorhi}}{{{_hi:+.1f}}}")
    lines.append(f"\\newcommand{{\\rhoxpriorlo}}{{-1.5}}")

    # power-law recovery through our own likelihood, 14 bins vs fiducial 13
    pl = powerlaw_recovery()
    def _amp(q):
        return (f"{q[1]/1e-15:.2f}^{{+{(q[2]-q[1])/1e-15:.2f}}}"
                f"_{{-{(q[1]-q[0])/1e-15:.2f}}}\\times10^{{-15}}")
    def _gam(q):
        return f"{q[1]:.2f}^{{+{q[2]-q[1]:.2f}}}_{{-{q[1]-q[0]:.2f}}}"
    lines += [
        f"\\newcommand{{\\AyrPLaspub}}{{{_amp(pl['apA'])}}}",
        f"\\newcommand{{\\gammaPLaspub}}{{{_gam(pl['apg'])}}}",
        f"\\newcommand{{\\AyrPLfid}}{{{_amp(pl['fidA'])}}}",
        f"\\newcommand{{\\gammaPLfid}}{{{_gam(pl['fidg'])}}}",
        # fraction of the chromatic reanalysis' amplitude shift that the
        # single-bin removal already recovers
        f"\\newcommand{{\\capturedamp}}"
        f"{{{100.*(1.-pl['fidA'][1]/pl['apA'][1])/0.12:.0f}\\%}}",
        # same convention for the slope: our change divided by the change
        # the reanalysis itself reports (gamma 3.2 -> 3.5)
        f"\\newcommand{{\\capturedgam}}"
        f"{{{100.*(pl['fidg'][1]-pl['apg'][1])/0.3:.0f}\\%}}",
    ]

    if fl_t is None:
        # placeholder so the draft compiles before chains finish
        # (math-mode macros get bare content; text macros self-contained)
        for m in ("dkhT", "sdexT", "thardT", "etT", "lrhobT", "dkhB",
                  "etB", "dkhval", "dkhLC"):
            lines.append(f"\\newcommand{{\\{m}}}{{\\cdot\\cdot\\cdot}}")
        for m in ("dkhsigT", "pdkhT", "fstallpure", "fnotcoalT", "fnotcoalB",
                  "fnotcoalTmed", "fnotcoalBmed"):
            lines.append(f"\\newcommand{{\\{m}}}{{$\\cdot\\cdot\\cdot$}}")
        print("chains not found -> placeholder numbers.tex")
    else:
        dkh = qfmt_signed(fl_t[:, 0])
        lines += [
            f"\\newcommand{{\\dkhT}}{{{dkh}}}",
            f"\\newcommand{{\\sdexT}}{{{qfmt_plain(fl_t[:, 1])}}}",
            f"\\newcommand{{\\thardT}}{{{qfmt_plain(fl_t[:, 2], 1)}}}",
            f"\\newcommand{{\\etT}}{{{qfmt_plain(fl_t[:, 3])}}}",
            f"\\newcommand{{\\lrhobT}}{{{qfmt_signed(fl_t[:, 4])}}}",
            f"\\newcommand{{\\dkhval}}{{{dkh}}}",
        ]
        # significance of dkh>0: one-sided sigma AND posterior mass
        p = np.mean(fl_t[:, 0] > 0.)
        p = min(max(p, 1./len(fl_t)), 1.-1./len(fl_t))
        try:
            from scipy.stats import norm
            sig = norm.ppf(p)
        except ImportError:
            sig = np.nan
        lines.append(f"\\newcommand{{\\dkhsigT}}{{{sig:.1f}$\\sigma$}}")
        lines.append(f"\\newcommand{{\\pdkhT}}{{{p*100.:.0f}\\%}}")

        # Posterior correlations. The delta_KH-tau_hard "degeneracy" is in
        # fact weak; the one that actually limits delta_KH is with sigma_dex.
        Cm = np.corrcoef(fl_t.T)
        lines.append(f"\\newcommand{{\\rdkhtau}}{{{Cm[0, 2]:+.2f}}}")
        lines.append(f"\\newcommand{{\\rdkhsig}}{{{Cm[0, 1]:+.2f}}}")
        lines.append(f"\\newcommand{{\\rdkhet}}{{{Cm[0, 3]:+.2f}}}")
        # The delta_KH-tau_hard trade itself is real: a longer delay leaves
        # the latest, low-z mergers uncoalesced and delta_KH rises to make up
        # the amplitude. r is small only because tau_hard, free over its
        # prior, supplies a small part of the delta_KH spread:
        # r = slope*sd(tau)/sd(dkh).
        slope = np.polyfit(fl_t[:, 2], fl_t[:, 0], 1)[0]
        if slope <= 0.:
            raise ValueError(f"d(dkh)/d(tau_hard) = {slope:.3f} <= 0, "
                             "but s4_results.tex says dkh rises with tau_hard")
        lines.append(f"\\newcommand{{\\slopedkhtau}}{{{slope:.2f}}}")
        lines.append(f"\\newcommand{{\\sdkhtau}}"
                     f"{{{slope*np.std(fl_t[:, 2]):.2f}}}")
        lines.append(f"\\newcommand{{\\sdkhT}}{{{np.std(fl_t[:, 0]):.2f}}}")

        pure, st = stall_fractions(fl_t)
        st = st*100.
        lo, md, hi = np.percentile(st, [16, 50, 84])
        lines.append(f"\\newcommand{{\\fstallpure}}{{{pure*100.:.0f}\\%}}")
        lines.append(f"\\newcommand{{\\fnotcoalT}}"
                     f"{{${_pm(md, lo, hi, 0)}\\%$}}")
        # median only, for Table II (no other table entry carries errors)
        lines.append(f"\\newcommand{{\\fnotcoalTmed}}{{{md:.0f}\\%}}")

        if fl_b is not None:
            # same posterior-weighted non-coalesced fraction for the
            # fixed-mass delay (Table II, last block)
            _, stb = stall_fractions(fl_b, delay="bk08")
            lo, md, hi = np.percentile(stb*100., [16, 50, 84])
            lines.append(f"\\newcommand{{\\fnotcoalB}}"
                         f"{{${_pm(md, lo, hi, 0)}\\%$}}")
            lines.append(f"\\newcommand{{\\fnotcoalBmed}}"
                         f"{{{md:.0f}\\%}}")
            lines.append(f"\\newcommand{{\\dkhB}}"
                         f"{{{qfmt_signed(fl_b[:, 0])}}}")
            lines.append(f"\\newcommand{{\\etB}}"
                         f"{{{qfmt_plain(fl_b[:, 3])}}}")
            # |median dkh(tidal) - median dkh(bk08)|: how little the
            # spectral fit distinguishes the two delay models. Difference
            # taken of the ROUNDED medians so it is self-consistent with
            # the displayed \dkhT (+0.37) and \dkhB (+0.33).
            ddel = abs(round(np.percentile(fl_t[:, 0], 50), 2)
                       - round(np.percentile(fl_b[:, 0], 50), 2))
            lines.append(f"\\newcommand{{\\dkhdiffdel}}{{{ddel:.2f}}}")
        else:
            lines.append("\\newcommand{\\dkhB}{\\cdot\\cdot\\cdot}")
            lines.append("\\newcommand{\\etB}{\\cdot\\cdot\\cdot}")
            lines.append("\\newcommand{\\dkhdiffdel}{\\cdot\\cdot\\cdot}")

        fl_lc = flat_chain(resolve(FID_LC))
        if fl_lc is not None:
            lines.append(f"\\newcommand{{\\dkhLC}}"
                         f"{{{qfmt_signed(fl_lc[:, 0])}}}")
            dmed = (np.percentile(fl_lc[:, 0], 50)
                    - np.percentile(fl_t[:, 0], 50))
            lines.append(f"\\newcommand{{\\dkhshiftLC}}{{{dmed:+.2f}}}")
        else:
            lines.append("\\newcommand{\\dkhLC}{\\cdot\\cdot\\cdot}")
            lines.append("\\newcommand{\\dkhshiftLC}{\\cdot\\cdot\\cdot}")

        # The AS-PUBLISHED fit: all 14 bins, i.e. retaining the 15.8 nHz bin
        # that the chromatic-noise reanalysis identifies as an artifact.
        # This is now the systematic, not the fiducial.
        if fl_ap is not None:
            lines.append(f"\\newcommand{{\\dkhaspub}}"
                         f"{{{qfmt_signed(fl_ap[:, 0])}}}")
            lines.append(f"\\newcommand{{\\etaspub}}"
                         f"{{{qfmt_plain(fl_ap[:, 3])}}}")
            lines.append(f"\\newcommand{{\\lrhobaspub}}"
                         f"{{{qfmt_signed(fl_ap[:, 4])}}}")
            dmed = (np.percentile(fl_ap[:, 0], 50)
                    - np.percentile(fl_t[:, 0], 50))
            lines.append(f"\\newcommand{{\\dkhshiftaspub}}{{{dmed:+.2f}}}")
            lines.append(f"\\newcommand{{\\pdkhaspub}}"
                         f"{{{100.*(fl_ap[:, 0] > 0.).mean():.0f}\\%}}")
        else:
            for m in ("dkhaspub", "etaspub", "lrhobaspub", "dkhshiftaspub"):
                lines.append(f"\\newcommand{{\\{m}}}{{\\cdot\\cdot\\cdot}}")
            lines.append("\\newcommand{\\pdkhaspub}{$\\cdot\\cdot\\cdot$}")

        # dkh shifts vs archived backups, each ISOLATING one modeling change
        # so the two effects do not contaminate each other:
        #   dkhshiftmf : mass function (stvir vs literal-M200c) at FROZEN growth
        #                = frozen_backup(stvir) - stlit_backup(literal)
        #   dkhshiftgr : growth (coev fiducial vs frozen) at stvir mass function
        #                = current(coev) - frozen_backup(stvir)
        def _med0(p):
            d = np.load(p, allow_pickle=True)
            t = d["tau"]; n = d["chain"].shape[0]
            b = min(int(5*np.nanmax(t)) if np.all(np.isfinite(t)) else n//4,
                    n//2)
            return np.percentile(
                d["chain"][b:].reshape(-1, d["chain"].shape[-1])[:, 0], 50)
        bkp_st = os.path.join(OD, "frozen_backup", "chain_tidal.npz")
        bkp_lit = os.path.join(OD, "stlit_backup", "chain_tidal.npz")
        if os.path.exists(bkp_st) and os.path.exists(bkp_lit):
            lines.append(f"\\newcommand{{\\dkhshiftmf}}"
                         f"{{{_med0(bkp_st)-_med0(bkp_lit):+.2f}}}")
        else:
            lines.append("\\newcommand{\\dkhshiftmf}{\\cdot\\cdot\\cdot}")
        if os.path.exists(bkp_st):
            lines.append(f"\\newcommand{{\\dkhshiftgr}}"
                         f"{{{np.percentile(fl_t[:, 0], 50)-_med0(bkp_st):+.2f}}}")
        else:
            lines.append("\\newcommand{\\dkhshiftgr}{\\cdot\\cdot\\cdot}")

        # ---- redshift-evolving normalization (mcmc_model_dkhz refit) ----
        # dkh(z) = delta_0 + delta_1 z/(1+z); Savage-Dickey ratio at
        # delta_1 = 0 against its flat prior gives the Bayes factor of the
        # nested constant-offset model over the evolving one.
        fl_z = flat_chain(resolve(FID_DKHZ))
        if fl_z is not None:
            lines.append(f"\\newcommand{{\\dkhzZero}}"
                         f"{{{qfmt_signed(fl_z[:, 0])}}}")
            lines.append(f"\\newcommand{{\\dkhzOne}}"
                         f"{{{qfmt_signed(fl_z[:, 1])}}}")
            from scipy.stats import gaussian_kde
            from mcmc_model_dkhz import PRIOR6_LO, PRIOR6_HI
            post0 = gaussian_kde(fl_z[:, 1])(0.)[0]
            prior0 = 1./(PRIOR6_HI[1]-PRIOR6_LO[1])
            lines.append(f"\\newcommand{{\\bfdkhz}}{{{post0/prior0:.1f}}}")
        else:
            for m in ("dkhzZero", "dkhzOne"):
                lines.append(f"\\newcommand{{\\{m}}}{{\\cdot\\cdot\\cdot}}")
            lines.append("\\newcommand{\\bfdkhz}{\\cdot\\cdot\\cdot}")

        # local offset delta_0 when M_BH grows as (1+z)^1 (NANOGrav 2025
        # form with p fixed at 1)
        fl_p = flat_chain(resolve(FID_DKHP))
        if fl_p is not None:
            lines.append(f"\\newcommand{{\\dkhpZero}}"
                         f"{{{qfmt_signed(fl_p[:, 0])}}}")
        else:
            lines.append("\\newcommand{\\dkhpZero}{\\cdot\\cdot\\cdot}")

        # ---- M_BH-M_bulge relation swaps (MM13 / MH03 refits) -----------
        # pivot normalizations log10 M_BH(M_bulge = 1e11 Msun): the
        # published alpha of each relation plus the fitted offset; their
        # agreement shows the data fix the absolute mass scale.
        ALPHA = dict(kh13=8.69, mm13=8.46, mh03=8.376)
        fl_mm = flat_chain(resolve(FID_MM13))
        fl_mh = flat_chain(resolve(FID_MH03))
        if fl_mm is not None:
            lines.append(f"\\newcommand{{\\dkhMM}}"
                         f"{{{qfmt_signed(fl_mm[:, 0])}}}")
            lines.append(f"\\newcommand{{\\pivMM}}"
                         f"{{{qfmt_plain(ALPHA['mm13']+fl_mm[:, 0])}}}")
        else:
            lines.append("\\newcommand{\\dkhMM}{\\cdot\\cdot\\cdot}")
            lines.append("\\newcommand{\\pivMM}{\\cdot\\cdot\\cdot}")
        if fl_mh is not None:
            lines.append(f"\\newcommand{{\\dkhMH}}"
                         f"{{{qfmt_signed(fl_mh[:, 0])}}}")
            lines.append(f"\\newcommand{{\\pivMH}}"
                         f"{{{qfmt_plain(ALPHA['mh03']+fl_mh[:, 0])}}}")
        else:
            lines.append("\\newcommand{\\dkhMH}{\\cdot\\cdot\\cdot}")
            lines.append("\\newcommand{\\pivMH}{\\cdot\\cdot\\cdot}")
        lines.append(f"\\newcommand{{\\pivKH}}"
                     f"{{{qfmt_plain(ALPHA['kh13']+fl_t[:, 0])}}}")

        # ---- wandering-BH census (wandering_bh.npz) ---------------------
        # stall fraction converted to an EM-side prediction: wandering-BH
        # mass budget vs cosmological simulations (Ricarte+21 ~10%,
        # Tremmel+18 ~12/halo). Galaxy-scale (M0<1e13) matches; clusters
        # wandering-dominated; MW number count seed-floored (PTA-blind).
        wbz = os.path.join(OD, "wandering_bh.npz")
        if os.path.exists(wbz):
            d = np.load(wbz)
            lines.append(f"\\newcommand{{\\fwandgal}}"
                         f"{{{float(d['f_wander_gal'])*100:.0f}\\%}}")
            lines.append(f"\\newcommand{{\\fwandcos}}"
                         f"{{{float(d['f_wander_cosmic'])*100:.0f}\\%}}")
            lines.append(f"\\newcommand{{\\fwandclus}}"
                         f"{{{float(d['f_wander_clus'])*100:.0f}\\%}}")
            lgc = float(d['cross_lgM0'])
            man, ex = 10.**(lgc % 1.), int(lgc // 1.)
            lines.append(f"\\newcommand{{\\fwandcross}}"
                         f"{{{man:.0f}\\times10^{{{ex}}}}}")
            lines.append(f"\\newcommand{{\\fwandslope}}"
                         f"{{{float(d['slope']):.1f}}}")
            lines.append(f"\\newcommand{{\\Nwandmw}}"
                         f"{{{float(d['Nmw6']):.1f}}}")
            # BK08 (fixed-mass) also predicts a z=0 wandering population,
            # smaller than the tidal one: the census mildly favors tidal.
            if "fsat_bk08" in d.files:
                lines.append(f"\\newcommand{{\\fsatbk}}"
                             f"{{{float(d['fsat_bk08'])*100:.0f}\\%}}")
                lines.append(f"\\newcommand{{\\fwandgalbk}}"
                             f"{{{float(d['fgal_bk08'])*100:.1f}\\%}}")
                lines.append(f"\\newcommand{{\\fwandcosbk}}"
                             f"{{{float(d['fcos_bk08'])*100:.0f}\\%}}")
            # Ricarte+2021 quote the NUMBER scaling, so the like-for-like
            # comparison is slope_N, not the mass slope. Both are emitted.
            if "slope_N" in d.files:
                lines.append(f"\\newcommand{{\\fwandslopeN}}"
                             f"{{{float(d['slope_N']):.1f}}}")
            if "fw13" in d.files:
                lines.append(f"\\newcommand{{\\fwandthirteen}}"
                             f"{{{float(d['fw13'])*100:.0f}\\%}}")
                lines.append(f"\\newcommand{{\\fwandthirteenbk}}"
                             f"{{{float(d['fw13_bk'])*100:.0f}\\%}}")
                lines.append(f"\\newcommand{{\\fstalltransbk}}"
                             f"{{{float(d['ftrans_bk'])*100:.0f}\\%}}")
            # The same fractions for ONE 1e13 Msun host, the slice drawn in
            # Fig. 2. Roughly twice the all-host values, so the two must
            # never be quoted without saying which aperture is meant.
            if "f_perm13" in d.files:
                p13, t13 = float(d["f_perm13"]), float(d["f_trans13"])
                lines.append(f"\\newcommand{{\\fstallpureth}}"
                             f"{{{(p13+t13)*100:.0f}\\%}}")
                lines.append(f"\\newcommand{{\\fstallpermth}}"
                             f"{{{p13*100:.0f}\\%}}")
                lines.append(f"\\newcommand{{\\fstalltransth}}"
                             f"{{{t13*100:.0f}\\%}}")
                lines.append(f"\\newcommand{{\\fsatbkth}}"
                             f"{{{float(d['f_sat13_bk'])*100:.0f}\\%}}")
                lines.append(f"\\newcommand{{\\fstallbkth}}"
                             f"{{{float(d['f_perm13_bk'])*100:.0f}\\%}}")
                # still-in-transit = all minus stalled, the same way the
                # all-host ftrans_bk is built inside wandering_bh.py
                lines.append(f"\\newcommand{{\\fstalltransbkth}}"
                             f"{{{(float(d['f_sat13_bk'])-float(d['f_perm13_bk']))*100:.0f}\\%}}")
            # delay-model discrimination forecast: 3-sigma tidal-vs-BK08
            # census sizes (targeted galaxy/group, seed-floor-robust higher
            # threshold, and blind volume-limited), rounded to the nearest
            # 50 to reflect the order-unity forecast uncertainty
            # Why a satellite is non-merged at z=0. The NaN flag mixes the
            # mass-ratio-selected tidal stall (drag collapsed onto the stellar
            # core; still owes more than a Hubble time at z=0) with satellites
            # accreted too recently to finish a normal infall. BK08 produces
            # BOTH kinds as well, so the paper's discriminant is the boundary
            # SHAPE: the logarithmic tilt d ln xi_crit / d ln(1+z_a).
            if "f_stall_perm" in d.files:
                lines.append(f"\\newcommand{{\\fstallperm}}"
                             f"{{{float(d['f_stall_perm'])*100:.0f}\\%}}")
                lines.append(f"\\newcommand{{\\fstalltrans}}"
                             f"{{{float(d['f_stall_trans'])*100:.0f}\\%}}")
                lines.append(f"\\newcommand{{\\xiperm}}"
                             f"{{{float(d['xi_perm90']):.2f}}}")
            if "f_stall_perm_bk" in d.files:
                lines.append(f"\\newcommand{{\\fstallbk}}"
                             f"{{{float(d['f_stall_perm_bk'])*100:.0f}\\%}}")
                lines.append(f"\\newcommand{{\\xipermbk}}"
                             f"{{{float(d['xi_perm90_bk']):.2f}}}")
                lines.append(f"\\newcommand{{\\tiltwall}}"
                             f"{{{float(d['tilt_tidal']):+.2f}}}")
                lines.append(f"\\newcommand{{\\tiltbk}}"
                             f"{{{float(d['tilt_bk08']):+.2f}}}")
            if "Ndisc" in d.files:
                def _r50(x):
                    # nearest 10: rounding to 50 collapsed Ndisc and
                    # Ndisc_hi onto the same printed value although the
                    # text contrasts them
                    return int(round(float(x)/10.)*10.)
                lines.append(f"\\newcommand{{\\Ndisc}}{{{_r50(d['Ndisc'])}}}")
                lines.append(f"\\newcommand{{\\Ndischi}}"
                             f"{{{_r50(d['Ndisc_hi'])}}}")
                lines.append(f"\\newcommand{{\\Ndiscvol}}"
                             f"{{{_r50(d['Ndisc_vol'])}}}")
                # offset fractions behind Ndisc (BHs > 1e6 Msun at the
                # best-discriminating host mass, ~1e12 Msun)
                lines.append(f"\\newcommand{{\\fofft}}"
                             f"{{{float(d['foff_gal_t'])*100:.0f}\\%}}")
                lines.append(f"\\newcommand{{\\foffb}}"
                             f"{{{float(d['foff_gal_b'])*100:.0f}\\%}}")
        else:
            for m in ("fwandgal", "fwandcos", "fwandclus", "fwandcross",
                      "fwandslope", "Nwandmw", "fsatbk", "fwandgalbk",
                      "Ndisc", "Ndischi", "Ndiscvol", "fofft", "foffb",
                      "fstallbk", "xipermbk", "tiltwall", "tiltbk"):
                lines.append(f"\\newcommand{{\\{m}}}{{$\\cdot\\cdot\\cdot$}}")

        # ---- realization (finite-source) scatter (poisson_ppc.npz) ------
        ppz = os.path.join(OD, "poisson_ppc.npz")
        if os.path.exists(ppz):
            d = np.load(ppz)
            sig, ratio = d["sig_dex"], d["ratio"]
            imax = int(np.argmax(ratio))
            infl = (np.sqrt(1.+ratio[imax]**2)-1.)*100.
            lines.append(f"\\newcommand{{\\cvscatlow}}{{{sig[0]:.2f}}}")
            lines.append(f"\\newcommand{{\\cvscathigh}}{{{sig[-1]:.2f}}}")
            lines.append(f"\\newcommand{{\\cvratiomax}}"
                         f"{{{ratio[imax]:.2f}}}")
            bidx = (d["bin_index"] if "bin_index" in d.files
                    else np.arange(1, len(ratio)+1))
            lines.append(f"\\newcommand{{\\cvbinmax}}"
                         f"{{{int(bidx[imax]):d}}}")
            lines.append(f"\\newcommand{{\\nbinfid}}{{{len(ratio):d}}}")
            lines.append(f"\\newcommand{{\\cvinflmax}}{{{infl:.0f}\\%}}")
        else:
            for m in ("cvscatlow", "cvscathigh", "cvratiomax", "cvbinmax"):
                lines.append(f"\\newcommand{{\\{m}}}{{\\cdot\\cdot\\cdot}}")
            lines.append("\\newcommand{\\cvinflmax}{$\\cdot\\cdot\\cdot$}")
        print("numbers.tex written from chains "
              f"(n_tidal={len(fl_t)}, n_bk08="
              f"{len(fl_b) if fl_b is not None else 0})")
        for ln in lines[1:]:
            print("  "+ln)

    with open(OUT, "w") as f:
        f.write("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
