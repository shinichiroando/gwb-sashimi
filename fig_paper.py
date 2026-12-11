"""
fig_paper.py -- figures of the paper (PRD, REVTeX two-column).

Regenerates every figure from data with one command:
  python fig_paper.py            # all figures possible right now
Figures that need MCMC chains (corner, posterior-predictive) are skipped
with a notice if output/chain_<delay>.npz is not present yet.

Style: paper.mplstyle (STIX, Okabe-Ito, column width 3.40 in).
Output: paper/figs/*.pdf (vector).
"""

import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT  = os.path.join(HERE, "paper", "figs")
OD   = os.path.join(HERE, "output")

# Style sheet shipped with the repository (paper.mplstyle).
_STYLE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "paper.mplstyle")
plt.style.use(_STYLE)
# APS production and arXiv's AutoTeX both flag Type 3 fonts; matplotlib
# defaults to 3. Must come AFTER style.use, which would otherwise reset it.
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
OI = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9",
      "#000000"]

from mcmc_model import fast_evaluator, PARAM_LABELS
from likelihood_ng15 import ng15_likelihood

YR = 3.15576e7   # s


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def ng15_band(n_bins=14):
    """Per-bin h_c credible intervals from the KDE free spectrum.
    Returns freqs [Hz], and (2.5, 16, 50, 84, 97.5) percentiles of h_c."""
    like = ng15_likelihood(n_bins=n_bins)
    T    = 1./like.freqs_hz[0]
    out  = []
    for i in range(n_bins):
        p   = np.exp(like.lnpdf[i])
        cdf = np.cumsum(p)
        cdf = cdf/cdf[-1]
        q   = np.interp([0.025, 0.16, 0.5, 0.84, 0.975], cdf,
                        like.lgrho_grid)
        rho = 10.**q
        f   = like.freqs_hz[i]
        hc  = rho*np.sqrt(12.*np.pi**2*f**3*T)
        out.append(hc)
    return like.freqs_hz, np.array(out)


# A bin is "prior-limited" when its posterior density at the lower edge of
# the log10 rho grid (= the free-spectrum prior floor, log10 rho = -9 in
# NG15, Agazie+23 Table 1) is at least this fraction of its peak: the
# likelihood has not fallen off, so a two-sided interval there measures
# the prior volume. v2.0.0: bins 6,7,9-14 give 0.47-1.00, all others
# <= 0.06, so any threshold in 0.1-0.4 selects the same bins.
FLOOR_RATIO = 0.2


def ng15_floor_limited(n_bins: int = 14) -> tuple[np.ndarray, np.ndarray]:
    """(is_limited [bool], 95% one-sided upper limit on h_c) per bin."""
    like = ng15_likelihood(n_bins=n_bins)
    T    = 1./like.freqs_hz[0]
    lim, ul = [], []
    for i in range(n_bins):
        p   = np.exp(like.lnpdf[i])
        cdf = np.cumsum(p)/np.sum(p)
        lim.append(p[0]/p.max() >= FLOOR_RATIO)
        rho = 10.**np.interp(0.95, cdf, like.lgrho_grid)
        ul.append(rho*np.sqrt(12.*np.pi**2*like.freqs_hz[i]**3*T))
    return np.array(lim), np.array(ul)


NHZ = 1.e9          # Hz -> nHz, for plotting only


def legend_above_data(ax, ymin, ydata_max, margin=0.06, **kw):
    """Put the legend at the top and open the y range until it clears.

    The legend height is fixed in points, so the fraction of the panel it
    occupies is known once it is drawn; the upper limit that leaves the
    data entirely below it then follows in closed form. Iterated twice
    because the style sheet saves with bbox_inches="tight", which can
    change the axes height slightly on the first pass.
    """
    kw.setdefault("loc", "upper right")
    kw.setdefault("frameon", True)
    kw.setdefault("framealpha", 0.85)
    kw.setdefault("edgecolor", "0.7")
    leg = ax.legend(**kw)
    fig = ax.figure
    top = ax.get_ylim()[1]
    for _ in range(2):
        fig.canvas.draw()
        hL = leg.get_window_extent().height
        hA = ax.get_window_extent().height
        frac = min(hL/hA, 0.6)
        span = np.log10(ydata_max/ymin)/max(1.-frac-margin, 0.15)
        top = ymin*10.**span
        ax.set_ylim(ymin, top)
    return leg


def nhz_axis(ax, f_hz):
    """Frequency axis in nHz with explicit major ticks.

    matplotlib's log minor-tick labels collide badly over this narrow
    (1.5-40 nHz) range, which is why the ticks are set by hand.
    """
    import matplotlib.ticker as mticker
    ax.set_xscale("log")
    ax.set_xlim(f_hz.min()*NHZ, f_hz.max()*NHZ)
    ax.set_xlabel(r"$f\;[\mathrm{nHz}]$")
    ax.xaxis.set_major_locator(
        mticker.FixedLocator([2., 3., 5., 10., 20., 30.]))
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())


def add_ng15(ax, n_bins=14, color="0.35", xscale=1., drop_bins=(8,)):
    """NG15 free-spectrum medians with 68/95% intervals. Prior-limited
    bins (see FLOOR_RATIO) are drawn as 95% upper limits instead, since
    their two-sided intervals depend on where the prior floor sits.

    drop_bins: 1-based bins excluded from the likelihood (Sec. V A). They
    are PLOTTED, as open symbols, so the reader can audit the exclusion;
    only the marker fill distinguishes fitted from not-fitted."""
    f, hq = ng15_band(n_bins)
    lim, ul = ng15_floor_limited(n_bins)
    f = f*xscale
    excl = np.array([(i+1) in set(drop_bins) for i in range(len(f))])
    keep = ~excl & ~lim
    drop = excl & ~lim
    ulim = lim & ~excl
    if np.any(ulim):
        ax.errorbar(f[ulim], ul[ulim], yerr=0.4*ul[ulim], uplims=True,
                    fmt="_", ms=5, mew=0.9, color=color, ecolor=color,
                    lw=0.8, capsize=2.0, zorder=5)
    for m, fmt, fill, lab in ((keep, "o", color, "NG15 free spectrum"),
                              (drop, "o", "none",
                               "excluded (15.8 nHz)")):
        if not np.any(m):
            continue
        # Same marker SIZE for both: fitted and not-fitted are distinguished
        # by the fill alone, so neither reads as more important than the
        # other. The excluded bin is filled white rather than left
        # transparent, which would let the error bars show through and read
        # as a filled point.
        ax.errorbar(f[m], hq[m, 2],
                    yerr=[hq[m, 2]-hq[m, 1], hq[m, 3]-hq[m, 2]],
                    fmt=fmt, ms=3.4,
                    mfc="white" if fill == "none" else fill,
                    mec=color, mew=0.8 if fill == "none" else 0.5,
                    color=color, lw=0.8, capsize=1.2,
                    label=lab, zorder=6 if fill == "none" else 5)
        ax.errorbar(f[m], hq[m, 2],
                    yerr=[hq[m, 2]-hq[m, 0], hq[m, 4]-hq[m, 2]],
                    fmt="none", ecolor=color, alpha=0.35, lw=0.6, zorder=4)


# the fiducial excludes the 15.8 nHz bin; prefer those chains
# Keep in step with make_numbers.py: the "_rhowide" refits (log10 rho_boost
# ceiling raised from +1.5 to +4.0) are the fiducial as of 2026-10-09.
FID = {"tidal": ("tidal_n13_rhowide", "tidal_n13", "tidal_no16nhz", "tidal"),
       "bk08":  ("bk08_n13_rhowide", "bk08_n13", "bk08")}


def _complete(tag):
    """Finished chains only: checkpoints carry tau = NaN."""
    p = os.path.join(OD, f"chain_{tag}.npz")
    if not os.path.exists(p):
        return False
    try:
        return bool(np.all(np.isfinite(np.load(p, allow_pickle=True)["tau"])))
    except Exception:
        return False


_ANNOUNCED = set()


def flat_chain(delay, thin=1):
    for cand in FID.get(delay, (delay,)):
        if _complete(cand):
            delay = cand
            break
    path = os.path.join(OD, f"chain_{delay}.npz")
    if not os.path.exists(path):
        return None
    if delay not in _ANNOUNCED:
        _ANNOUNCED.add(delay)
        print(f"  [chain] {delay}")
    d   = np.load(path, allow_pickle=True)
    ch  = d["chain"]
    tau = d["tau"]
    n   = ch.shape[0]
    burn = min(int(5*np.nanmax(tau)) if np.all(np.isfinite(tau))
               else n//4, n//2)
    return ch[burn::thin].reshape(-1, ch.shape[-1])


# ---------------------------------------------------------------------------
# fig 1: model spectra vs NG15
# ---------------------------------------------------------------------------

def fig_spectrum():
    ev_t = fast_evaluator(os.path.join(OD, "mcmc_cache_tidal.npz"))
    ev_b = fast_evaluator(os.path.join(OD, "mcmc_cache_bk08.npz"))
    f    = np.logspace(np.log10(1.5e-9), np.log10(4.e-8), 40)   # Hz
    fs   = f*ev_t.s                                             # sashimi units

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    th0 = [0., 0.33, 0.5, 0., 0.]
    ax.loglog(f*NHZ, ev_b.hc_model(th0, f=fs), color=OI[0], ls="--", lw=1.,
              label=r"fixed-mass delay")
    ax.loglog(f*NHZ, ev_t.hc_model(th0, f=fs), color=OI[1], ls="-", lw=1.2,
              label=r"SASHIMI tidal delay")
    # (The dotted f^{-2/3} reference line was removed 2026-12-10: it lay on
    # top of the tidal curve and duplicated \Ayrtidal in the text.)
    add_ng15(ax, xscale=NHZ)
    ax.set_ylabel(r"$h_c(f)$")
    nhz_axis(ax, f)
    ax.set_ylim(2.e-16, 1.e-13)
    legend_above_data(ax, 2.e-16, ng15_band(14)[1][:, 4].max(),
                      fontsize=6.2, ncol=2, columnspacing=1.0)
    fig.savefig(os.path.join(OUT, "fig_spectrum.pdf"))
    plt.close(fig)
    print("  fig_spectrum.pdf")


# ---------------------------------------------------------------------------
# fig 2: kernel comparison (Yang+11 vs FM10 vs raw LC)
# ---------------------------------------------------------------------------

def fig_kernels():
    from gwb_sashimi import gwb_calculator
    g = gwb_calculator()
    g.hmf_kind = "stvir"        # consistent with the new fiducial mass function

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.06, 2.5),
                                   constrained_layout=True)
    # (a) rate ratios vs xi at M0 = 1e13 Msun
    M0   = 1.e13*g.Msun
    xi   = np.logspace(-3., 0., 60)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for z, ls in ((0.5, "-"), (2.0, "--")):
            Mz  = g.Mzzi(M0, z, 0.)
            ma  = xi*Mz
            fm  = g.fm10_rate(Mz, xi, z)*xi*(1.+z)
            lc  = g.lc_rate(Mz, ma, z)
            ya  = g.Na_calc(ma, np.array([z-1.e-4, z, z+1.e-4]), M0, z0=0.,
                            N_herm=20, Nrand=1000, Na_model=3)[1]
            ax1.semilogx(xi, ya/fm, color=OI[0], ls=ls, lw=1.,
                         label=rf"Y11 / F10, $z={z}$")
            ax1.semilogx(xi, lc/fm, color=OI[1], ls=ls, lw=1.,
                         label=rf"raw LC93 / F10, $z={z}$")
    ax1.axhline(1., color="0.7", lw=0.6, zorder=0)
    ax1.set_xlabel(r"$\xi = m_a/M(z)$")
    # all three kernels are expressed as the SAME quantity, the per-host
    # accretion distribution N_a = d^2N/(dln m_a dln(1+z_a)) of Eq. (1), so
    # the ratio is well defined; name it on the axis rather than say "kernel"
    ax1.set_ylabel(r"$\mathcal{N}_a\,/\,\mathcal{N}_a^{\rm F10}$")
    ax1.set_xlim(xi.min(), xi.max())
    ax1.set_ylim(0., 2.6)
    ax1.legend(fontsize=6., ncol=1, loc="lower left")
    ax1.text(0.03, 0.92, "(a)", transform=ax1.transAxes, va="top")
    # upper right: clear of the curves (which fall towards large xi) and of
    # the legend, which moves to lower left to make room
    ax1.text(0.97, 0.92, r"$M_0=10^{13}\,M_\odot$", transform=ax1.transAxes,
             ha="right", va="top", fontsize=7)

    # (b) resulting A_yr at the FIDUCIAL configuration (tidal delay, coev).
    # Quoting this panel at the BK08 delay understated the kernel systematic
    # by a factor of two, because the tidal delay strips the low-xi satellites
    # where the three kernels disagree most. Everything here is the fiducial.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vals = []
        for k in ("yang", "fm10", "lc"):
            g.compute(kernel=k, delay="tidal", growth="coev", sigma_dex=0.33,
                      tau_hard=0.5*g.Gyr,
                      tidal_kwargs=dict(f_merge=0.05, n_eta=1), verbose=False)
            vals.append(g.hc(np.array([1./g.yr]))[0])
    names = ["Y11\n(SASHIMI)", "F10\n(N-body fit)", "raw LC93\n(EPS)"]
    bars  = ax2.bar(names, np.array(vals)/1.e-15,
                    color=[OI[0], "0.55", OI[1]], width=0.55)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x()+b.get_width()/2., v/1.e-15+0.03,
                 f"{v/1.e-15:.2f}", ha="center", fontsize=7)
    ax2.set_ylabel(r"$A_{\rm yr}\,[10^{-15}]$")
    ax2.set_ylim(0., 2.4)
    ax2.text(0.03, 0.92, "(b)", transform=ax2.transAxes)
    fig.savefig(os.path.join(OUT, "fig_kernels.pdf"))
    plt.close(fig)
    print("  fig_kernels.pdf")


# ---------------------------------------------------------------------------
# fig 3: tidal stall region + sinking time
# ---------------------------------------------------------------------------

def fig_stall():
    """Delay surface, separating the two physically distinct reasons a
    satellite can be non-merged at z=0: the mass-ratio-selected tidal stall
    (drag collapsed onto the stellar core, still owing more than a Hubble
    time) and the satellites that were simply accreted too recently to
    finish a normal infall.  The BK08 stall boundary is overplotted: the
    fixed-mass model has such a population too, and what distinguishes the
    two is that the tidal boundary is a nearly vertical wall in xi while
    BK08's sweeps steeply with accretion redshift."""
    from gwb_sashimi import gwb_calculator
    from tidal_df import compute_zsink, remaining_sink_time
    import matplotlib.ticker as mticker
    g = gwb_calculator()
    g.hmf_kind = "stvir"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ao   = 1.
        M0   = np.array([1.e13*g.Msun])
        zacc = np.exp(np.linspace(np.log(1.02), np.log(7.), 40))-1.
        Mz   = g.Mzzi(M0[0], zacc, 0.)
        xi   = np.logspace(-3., 0., 44)
        res_zs = np.full((len(zacc), len(xi)), np.nan)
        res_tr = np.full((len(zacc), len(xi)), np.nan)
        for j, za in enumerate(zacc):
            ma = xi*Mz[j]
            o  = compute_zsink(g, M0, np.array([za]), ma, A_orb=ao,
                               n_eta=1)
            res_zs[j] = o["z_sink"][0, 0, :, 0]
            res_tr[j] = remaining_sink_time(g, o, M0, np.array([za]),
                                            ma, ao)[0, 0, :, 0]
    nonmerged = np.isnan(res_zs)
    perm  = nonmerged & (res_tr >= g.t0)   # stalled: still owes > t_H
    trans = nonmerged & (res_tr <  g.t0)   # still sinking, out of time

    # the same criterion under the fixed-mass BK08 delay, for the overplotted
    # comparison boundary: at z=0 a BK08 satellite still owes
    # t_rem = tau_df - (time elapsed since accretion)
    tau_bk = np.array([g.tau_df_bk08(Mz[j], xi*Mz[j], zacc[j], eta=0.5)
                       for j in range(len(zacc))])
    t_rem_bk = tau_bk-(g.t0-g.cosmic_time(zacc))[:, None]

    tdel = np.where(nonmerged, np.nan,
                    (g.cosmic_time(np.nan_to_num(res_zs))
                     - g.cosmic_time(zacc)[:, None])/g.Gyr)

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    pc = ax.pcolormesh(xi, 1.+zacc, tdel, cmap="viridis", shading="auto",
                       vmin=0., vmax=12., rasterized=True)
    ax.contourf(xi, 1.+zacc, perm.astype(float), levels=[0.5, 1.5],
                colors="none", hatches=["////"])
    ax.contourf(xi, 1.+zacc, trans.astype(float), levels=[0.5, 1.5],
                colors="none", hatches=["...."])
    ax.contour(xi, 1.+zacc, perm.astype(float), levels=[0.5],
               colors="k", linewidths=0.9)
    ax.contour(xi, 1.+zacc, trans.astype(float), levels=[0.5],
               colors="0.35", linewidths=0.6, linestyles="--")
    # BK08's own two boundaries, so the comparison is symmetric with the two
    # tidal regions: t_rem = t_H separates its stalled set (analogue of the
    # hatched region) and t_rem = 0 is its z=0 arrival edge (analogue of the
    # outer edge of hatched+dotted). Both are swept in z_a rather than
    # standing as a wall in xi.
    ax.contour(xi, 1.+zacc, t_rem_bk/g.t0, levels=[1.],
               colors=[OI[1]], linewidths=1.2, linestyles="-.")
    ax.contour(xi, 1.+zacc, t_rem_bk/g.t0, levels=[0.],
               colors=[OI[1]], linewidths=0.9, linestyles="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(xi.min(), xi.max())
    ax.set_ylim((1.+zacc).min(), (1.+zacc).max())
    ax.set_xlabel(r"$\xi = m_a/M(z_a)$")
    ax.set_ylabel(r"$1+z_a$")
    # plain scalar ticks; the lowest tick (1.02) makes explicit that the
    # bottom of the panel is z_a = 0.02, not z_a = 0 (which is at 1+z_a = 1)
    ax.set_yticks([1.02, 1.5, 2., 3., 4., 6.])
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    LBOX = dict(facecolor="white", alpha=0.88, edgecolor="0.65",
                linewidth=0.3, pad=1.6)
    ax.text(1.4e-3, 2.6, "tidal stall", fontsize=6.2, zorder=10, bbox=LBOX)
    # placed in AXES coordinates with va="bottom" so the box cannot spill
    # past the frame however the data limits change
    ax.text(0.74, 0.035, "not yet arrived", transform=ax.transAxes,
            fontsize=5.8, ha="center", va="bottom", zorder=10, bbox=LBOX)
    ax.plot([], [], color=OI[1], ls="-.", lw=1.2, label="fixed-mass stall edge")
    ax.plot([], [], color=OI[1], ls="--", lw=0.9,
            label="fixed-mass arrival edge")
    # lower left sits inside the (white) hatched region, clear of both text
    # labels, of the M_0 annotation, and of the colored delay surface
    # paper.mplstyle sets legend.frameon: False, so the box must be asked
    # for explicitly here -- without it the BK08 labels sit unreadable on
    # top of the hatching.
    ax.legend(fontsize=6.0, loc="lower left", frameon=True, framealpha=0.90,
              facecolor="white", handlelength=1.8, borderpad=0.35,
              labelspacing=0.3, edgecolor="0.65",
              fancybox=False).set_zorder(10)
    cb = fig.colorbar(pc, ax=ax, pad=0.02)
    cb.set_label(r"$t_{\rm sink}-t_{\rm acc}\,[\mathrm{Gyr}]$")
    ax.text(0.97, 0.97, r"$M_0=10^{13}\,M_\odot$", transform=ax.transAxes,
            fontsize=7, color="w", ha="right", va="top",
            bbox=dict(facecolor="black", alpha=0.35, edgecolor="none",
                      pad=1.5))
    fig.savefig(os.path.join(OUT, "fig_stall.pdf"))
    plt.close(fig)
    print("  fig_stall.pdf")


# ---------------------------------------------------------------------------
# fig 4: spectral shape (hardening + eccentricity family)
# ---------------------------------------------------------------------------

def fig_ecc():
    ev = fast_evaluator(os.path.join(OD, "mcmc_cache_tidal.npz"))
    f  = np.logspace(np.log10(1.5e-9), np.log10(4.e-8), 40)
    fs = f*ev.s

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for e_t, c, ls in ((0., "0.6", ":"), (0.3, OI[0], "-"),
                       (0.6, OI[1], "--"), (0.9, OI[2], "-.")):
        hc = ev.hc_model([0., 0.33, 0.5, e_t, 0.], f=fs)
        ax.loglog(f*NHZ, hc, color=c, ls=ls, lw=1.,
                  label=rf"$e_t={e_t:.1f}$")
    hc = ev.hc_model([0., 0.33, 0.5, 0.9, 1.0], f=fs)
    ax.loglog(f*NHZ, hc, color=OI[3], ls="-", lw=1.,
              label=r"$e_t=0.9,\ \rho_\times=10$")
    add_ng15(ax, xscale=NHZ)
    ax.set_ylabel(r"$h_c(f)$")
    nhz_axis(ax, f)
    ax.set_ylim(2.e-16, 1.e-13)
    legend_above_data(ax, 2.e-16, ng15_band(14)[1][:, 4].max(),
                      fontsize=6.2, ncol=3, columnspacing=0.9)
    fig.savefig(os.path.join(OUT, "fig_ecc.pdf"))
    plt.close(fig)
    print("  fig_ecc.pdf")


# ---------------------------------------------------------------------------
# fig 5: corner plot (needs chains)
# ---------------------------------------------------------------------------

def _corner(flats, colors, labels, names, fname, styles=None):
    nd = flats[0].shape[1]
    if styles is None:
        styles = ["-"]*len(flats)
    lims = [np.percentile(np.vstack(flats)[:, i], [0.5, 99.5])
            for i in range(nd)]
    fig, axes = plt.subplots(nd, nd, figsize=(7.06, 7.06))
    for i in range(nd):
        for j in range(nd):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if i == j:
                for fl, c, ls in zip(flats, colors, styles):
                    h, edges = np.histogram(fl[:, i], bins=40,
                                            range=lims[i], density=True)
                    ax.stairs(h, edges, color=c, lw=1., ls=ls)
                ax.set_xlim(lims[i])
                ax.set_yticks([])
            else:
                for fl, c, ls in zip(flats, colors, styles):
                    h, xe, ye = np.histogram2d(fl[:, j], fl[:, i], bins=36,
                                               range=[lims[j], lims[i]])
                    from scipy.ndimage import gaussian_filter
                    h = gaussian_filter(h.T, 1.2)
                    hs  = np.sort(h.ravel())[::-1]
                    cs  = np.cumsum(hs)/np.sum(hs)
                    l68 = hs[np.searchsorted(cs, 0.68)]
                    l95 = hs[np.searchsorted(cs, 0.95)]
                    xc  = 0.5*(xe[1:]+xe[:-1])
                    yc  = 0.5*(ye[1:]+ye[:-1])
                    ax.contour(xc, yc, h, levels=[l95, l68], colors=c,
                               linewidths=(0.6, 1.1), linestyles=ls)
                ax.set_xlim(lims[j])
                ax.set_ylim(lims[i])
            if i == nd-1:
                ax.set_xlabel(names[j], fontsize=8)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(names[i], fontsize=8)
            elif i != j:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=6)
    hh = [plt.Line2D([], [], color=c, lw=1.2, ls=ls)
          for c, ls in zip(colors, styles)]
    axes[0, nd-1].set_visible(True)
    axes[0, nd-1].axis("off")
    axes[0, nd-1].legend(hh, labels, loc="center", fontsize=9,
                         frameon=False)
    fig.subplots_adjust(hspace=0.08, wspace=0.08, left=0.09, bottom=0.08,
                        right=0.98, top=0.98)
    fig.savefig(fname)
    plt.close(fig)


def fig_corner():
    fl_t = flat_chain("tidal")
    fl_b = flat_chain("bk08")
    if fl_t is None or fl_b is None:
        print("  fig_corner: chains not ready, skipped")
        return
    # tidal is the paper's main result, so it is drawn first, solid, in
    # the emphasis color; BK08 is the comparison and is dashed.
    _corner([fl_t, fl_b], [OI[1], OI[0]],
            ["SASHIMI tidal delay", "fixed-mass delay"], PARAM_LABELS,
            os.path.join(OUT, "fig_corner.pdf"), styles=["-", "--"])
    print("  fig_corner.pdf")


# ---------------------------------------------------------------------------
# fig 6: posterior-predictive spectrum (needs chains)
# ---------------------------------------------------------------------------

def fig_ppc():
    fl = flat_chain("tidal", thin=20)
    if fl is None:
        print("  fig_ppc: chain not ready, skipped")
        return
    ev = fast_evaluator(os.path.join(OD, "mcmc_cache_tidal.npz"))
    f  = np.logspace(np.log10(1.5e-9), np.log10(4.e-8), 30)
    fs = f*ev.s
    rng = np.random.default_rng(3)
    draws = fl[rng.integers(0, len(fl), 200)]
    hcs = np.array([ev.hc_model(th, f=fs) for th in draws])
    q   = np.percentile(hcs, [2.5, 16, 50, 84, 97.5], axis=0)

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.fill_between(f*NHZ, q[0], q[4], color=OI[1], alpha=0.15, lw=0)
    ax.fill_between(f*NHZ, q[1], q[3], color=OI[1], alpha=0.35, lw=0)
    ax.loglog(f*NHZ, q[2], color=OI[1], lw=1.2, label="posterior median")
    # realization (finite-source) 68% scatter at the posterior median
    # (poisson_ppc.py, circular limit = conservative). The FRACTIONAL
    # envelope q/mean is re-centered on the posterior-median curve so the
    # band describes scatter around the plotted model, not around the
    # circular-limit mean it was computed with.
    pz = os.path.join(OD, "poisson_ppc.npz")
    if os.path.exists(pz):
        dp  = np.load(pz)
        fb  = dp["fbins_hz"]
        med = np.exp(np.interp(np.log(fb), np.log(f), np.log(q[2])))
        lo  = dp["hc_q"][1]/dp["hc_det"]*med
        hi  = dp["hc_q"][3]/dp["hc_det"]*med
        ax.plot(fb*NHZ, lo, color=OI[2], lw=0.8, ls="--", zorder=3)
        ax.plot(fb*NHZ, hi, color=OI[2], lw=0.8, ls="--", zorder=3,
                label="realization scatter (68%)")
    add_ng15(ax, xscale=NHZ)
    ax.set_ylabel(r"$h_c(f)$")
    nhz_axis(ax, f)
    ax.set_ylim(2.e-16, 1.e-13)
    legend_above_data(ax, 2.e-16, ng15_band(14)[1][:, 4].max(),
                      fontsize=6.2, ncol=2, columnspacing=1.0)
    fig.savefig(os.path.join(OUT, "fig_ppc.pdf"))
    plt.close(fig)
    print("  fig_ppc.pdf")


# ---------------------------------------------------------------------------
# fig 7: wandering-BH census vs cosmological simulations (needs cache)
# ---------------------------------------------------------------------------

def fig_wander():
    pz = os.path.join(OD, "wandering_bh.npz")
    if not os.path.exists(pz):
        print("  fig_wander: wandering_bh.npz not ready, skipped")
        return
    d  = np.load(pz)
    M0 = d["M0_Msun"]
    fig, ax = plt.subplots(2, 1, figsize=(3.4, 4.4), sharex=True)

    # Ricarte+2021 (arXiv:2103.12124): wandering and central SMBH masses
    # both scale linearly with halo mass (Sec. 3.1.2), so their ~10% ratio
    # holds across Romulus25, whose halos span ~2e11 (Fig. 1) to 2.1e13 Msun
    # (Sec. 2.2). The band covers that range and no further.
    RIC_MLO, RIC_MHI = 2.e11, 2.1e13
    ax[0].fill_between([RIC_MLO, RIC_MHI], 8., 12., color=OI[2], alpha=0.22,
                       lw=0, label=r"Ricarte+21 (local, $\sim$10%)")
    ax[0].loglog(M0, np.clip(d["f_wander_host"], 1e-4, None)*100.,
                 color=OI[1], lw=1.4, label="tidal delay")
    if "f_wander_bk08" in d.files:
        ax[0].loglog(M0, np.clip(d["f_wander_bk08"], 1e-4, None)*100.,
                     color=OI[0], lw=1.2, ls=":", label="fixed-mass delay")
    ax[0].set_ylabel(r"$f_{\rm wander}$ (BH mass) [%]")
    ax[0].set_ylim(0.3, 120.)
    ax[0].legend(fontsize=6.5, loc="upper left", frameon=False)

    ax[1].loglog(M0, np.clip(d["N_wander_host"], 1e-2, None), color=OI[1],
                 lw=1.4, label="tidal (all)")
    ax[1].loglog(M0, np.clip(d["N_wander_host_1e6"], 1e-2, None), color=OI[1],
                 lw=1.4, ls="--", label=r"tidal ($M_{\rm BH}>10^6\,M_\odot$)")
    if "N_wander_bk08" in d.files:
        ax[1].loglog(M0, np.clip(d["N_wander_bk08"], 1e-2, None), color=OI[0],
                     lw=1.2, ls=":", label="fixed-mass (all)")
    ax[1].plot([1.e12], [12.], "o", color=OI[0], ms=4,
               label=r"Tremmel+18 ($<R_{\rm vir}$)")
    ax[1].plot([1.e12], [5.], "s", color=OI[0], ms=4,
               label=r"Tremmel+18 ($<10$ kpc)")
    # No lower-limit arrow: both panels omit sub-floor seeds, and the
    # caption states once that every curve is a lower limit.
    ax[1].set_xlabel(r"$M_{200c}\,[M_\odot]$")
    ax[1].set_ylabel(r"$N_{\rm wander}$ per halo")
    ax[1].set_ylim(1.e-2, 3.e3)
    ax[1].set_xlim(M0.min(), M0.max())      # limit x to the computed range
    ax[1].legend(fontsize=6.0, loc="upper left", frameon=False)
    fig.tight_layout(h_pad=0.4)
    fig.savefig(os.path.join(OUT, "fig_wander.pdf"))
    plt.close(fig)
    print("  fig_wander.pdf")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_spectrum()
    fig_ecc()
    fig_stall()
    fig_kernels()
    fig_corner()
    fig_ppc()
    fig_wander()
    print("done")
