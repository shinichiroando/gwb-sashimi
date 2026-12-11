"""
mcmc_model.py -- fast unified h_c(f; theta) evaluator for NANOGrav 15-yr
inference, built on the tree-free SASHIMI GWB framework.

Parameters theta = (delta_KH, sigma_dex, tau_hard[Gyr], e_t, log10 rho_boost):
  delta_KH  : log10 offset of the Kormendy-Ho M_BH normalization
  sigma_dex : lognormal M_BH scatter at fixed halo (GH-averaged chirp mass)
  tau_hard  : post-galaxy-merger binary hardening delay
  e_t       : binary eccentricity at the stellar->GW transition f_t
  rho_boost : stellar density at the influence radius, relative to the
              SIS value (degenerate with the hardening rate H, fixed at 16)

Design: everything theta-INDEPENDENT is computed once by build_cache
(Yang+11 kernel x ST HMF weights W, Moster+13/KH13 base masses, the
galaxy-merger epoch t_gal from either the BK08 formula or the SASHIMI
tidal-stripping + Chandrasekhar sinking march of tidal_df) and stored in
an npz. fast_evaluator then needs ONLY numpy + that npz + the NG15 KDE
tables: one likelihood call costs ~0.1-0.3 s, so the posterior can be
sampled directly -- no emulator, no precomputed library.

Per evaluation:
  Mc53   = 10^{5 delta/3} <Mc^{5/3}>_GH(sigma_dex)      [KH13 scaling]
  t_m    = t_gal + tau_hard -> merged, z_m
  f_t    : per-binary stellar->GW transition (Quinlan 96 hardening,
           M-sigma environment as spectral_bend), direct array ops
  Phi(y; e_t): Peters-Mathews harmonic sum tabulated on y = f_r/f_t once
           per call, then interpolated per cell (exact same physics as
           eccentric.hc_ecc, which loops harmonics per cell instead)
  h_c^2(f_i) = pref f_i^{-4/3} sum_cells base * Phi((1+z_m) f_i / f_t)

Units: sashimi multiplicative convention (Mpc = s = Msun = 1).
Called manually: python mcmc_model.py  (builds caches + validation tests)
"""

import os
import sys
import time
import warnings

import numpy as np
from numpy.polynomial.hermite import hermgauss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

# flat prior bounds: delta_KH, sigma_dex, tau_hard [Gyr], e_t, log10 rho_boost
# NOTE (2026-10-09): the upper bound on log10 rho_boost was +1.5 through the
# arXiv v1 posting. The NG15 free spectrum does not bound rho_boost from above
# -- the profile likelihood is flat to within 0.16 in lnL from -1.5 to +4.0 --
# and the old ceiling truncated 59% of the posterior mass, which propagated
# into Delta_KH and into the apparent preference for eccentric binaries. The
# fiducial ceiling is now +4.0. Pass --rho-max 1.5 to reproduce the v1 prior.
PRIOR_LO = np.array([-1.0, 0.02, 0.0, 0.0, -1.5])
PRIOR_HI = np.array([ 1.0, 0.80, 6.0, 0.9,  4.0])
PARAM_NAMES  = ["delta_KH", "sigma_dex", "tau_hard_Gyr", "e_t",
                "log10_rho_boost"]
PARAM_LABELS = [r"$\Delta_{\rm KH}$ [dex]", r"$\sigma_{\rm dex}$",
                r"$\tau_{\rm hard}$ [Gyr]", r"$e_t$",
                r"$\log_{10}\rho_\times$"]


# ---------------------------------------------------------------------------
# cache builder (heavy, needs sashimi; run once per delay model)
# ---------------------------------------------------------------------------

def build_cache(delay="tidal", kernel="yang", n_max=600, verbose=True,
                outdir=OUTDIR, hmf_kind="st", growth="coev", tag=None,
                mbh_norm=None, mbh_slope=None, **compute_kwargs):
    """Assemble all theta-independent tables and save to
    output/mcmc_cache_<delay>[_<tag>].npz. Returns the path.

    hmf_kind selects the halo mass function and its mass definition
    (gwb_calculator.hmf_dndlnM). Default 'st' = Sheth-Tormen literally at
    M200c (unchanged); 'stvir' = ST at its native Bryan-Norman virial
    definition, the mass-definition-consistent fiducial.

    growth selects the primary-BH mass epoch (gwb_calculator.compute).
    'coev' (fiducial) regrows the host BH along its main branch to the
    galaxy-merger epoch -- tau_hard-independent, so the cached Mbh1_0 stays
    valid under the evaluator's per-theta tau_hard; 'frozen' fixes it at
    infall (conservative comparison).

    mbh_norm [Msun at M_bulge = 1e11 Msun] / mbh_slope override the KH13
    M_BH-M_bulge painting (gwb_calculator.mbh_of_mstar) for the
    relation-choice systematic; None keeps the KH13 defaults. Pass tag to
    keep swap caches separate from the fiducial one."""
    from eccentric import eccentric_calculator

    g = eccentric_calculator()
    g.hmf_kind = hmf_kind
    if mbh_norm is not None:
        g.mbh_norm = mbh_norm
    if mbh_slope is not None:
        g.mbh_slope = mbh_slope
    g.setup_harmonics(n_max=n_max)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # sigma_dex / tau_hard passed here are dummies: everything that
        # depends on them is recomputed per-theta by fast_evaluator
        if delay == "tidal":
            g.compute(kernel=kernel, delay="tidal", sigma_dex=0.33,
                      tau_hard=0., growth=growth,
                      tidal_kwargs=dict(n_eta=1),
                      verbose=verbose, **compute_kwargs)
            z_sink = g.sink["z_sink"][:, :, :, 0]            # n_eta=1
            t_gal  = np.where(np.isnan(z_sink), np.inf,
                              g.cosmic_time(np.nan_to_num(z_sink)))
        elif delay == "bk08":
            g.compute(kernel=kernel, delay="bk08", sigma_dex=0.33,
                      tau_hard=0., growth=growth, verbose=verbose,
                      **compute_kwargs)
            r      = g.res
            tau_df = g.tau_df_bk08(r["Mz"][:, :, None],
                                   r["ma"].reshape(1, 1, -1),
                                   r["zdist"].reshape(1, -1, 1), eta=0.5)
            t_gal  = g.cosmic_time(r["zdist"]).reshape(1, -1, 1)+tau_df
            t_gal  = np.broadcast_to(t_gal, r["W"].shape).copy()
        else:
            raise ValueError(f"unknown delay: {delay}")

    r = g.res
    # z(t) interpolation table
    zg = np.concatenate(([0.], np.logspace(-4., 3., 1024)))
    tg = g.cosmic_time(zg)

    suffix = f"_{tag}" if tag else ""
    path = os.path.join(outdir, f"mcmc_cache_{delay}{suffix}.npz")
    os.makedirs(outdir, exist_ok=True)
    np.savez_compressed(
        path,
        W=r["W"], occ=r["occ"].astype(np.uint8),
        Mbh1_0=r["Mbh1"], Mbh2_0=r["Mbh2"],
        t_gal=t_gal, cellvol=g._cell_volumes(),
        zdist=r["zdist"], t0=g.t0, zg=zg, tg=tg,
        g_tab=g.g_tab, e_tab=g.e_tab,
        G=g.G, c=g.c, s=g.s, yr=g.yr, Msun=g.Msun, km=g.km,
        delay=delay, kernel=kernel, hmf_kind=hmf_kind, growth=growth,
        mbh_norm=(0.49e9 if mbh_norm is None else mbh_norm),
        mbh_slope=(1.16 if mbh_slope is None else mbh_slope))
    if verbose:
        print(f"  cache written: {path}")
    return path


# ---------------------------------------------------------------------------
# fast evaluator (numpy-only; safe to construct in spawned workers)
# ---------------------------------------------------------------------------

def F_enhance(e):
    """Peters (1964) enhancement F(e) = sum_n g(n,e)."""
    return (1.+73./24.*e**2+37./96.*e**4)/(1.-e**2)**3.5


def peters_track(e_t, Ne=400):
    """x(e) = f_orb/f_orb(e_t) along the Peters track, as (log x, e)."""
    if e_t <= 0.:
        return np.array([0., 1.]), np.array([0., 0.])
    e  = np.linspace(1.e-5, e_t, Ne)
    gp = e**(12./19.)/(1.-e**2)*(1.+121./304.*e**2)**(870./2299.)
    x  = (gp/gp[-1])**-1.5
    return np.log(x[::-1]), e[::-1]


class fast_evaluator:
    """h_c(f; theta) + NG15 lnpost from a prebuilt cache. numpy only."""

    H_HARD = 16.            # Quinlan 96 hardening rate (deg. with rho_boost)
    N_GH   = 5              # Gauss-Hermite nodes per BH mass

    def __init__(self, cache_path, n_bins=14, base_floor=1.e-9,
                 drop_bins=()):
        d = np.load(cache_path, allow_pickle=False)
        self.W       = d["W"]
        self.occ     = d["occ"].astype(bool)
        self.Mbh1_0  = d["Mbh1_0"]
        self.Mbh2_0  = d["Mbh2_0"]
        self.t_gal   = d["t_gal"]
        self.cellvol = d["cellvol"]
        self.t0      = float(d["t0"])
        self.zg, self.tg = d["zg"], d["tg"]
        self.g_tab, self.e_tab = d["g_tab"], d["e_tab"]
        self.n_max   = self.g_tab.shape[0]-1
        for k in ("G", "c", "s", "yr", "Msun", "km"):
            setattr(self, k, float(d[k]))
        self.Gyr = 1.e9*self.yr
        self.delay = str(d["delay"])

        # NG15 likelihood (frequencies in sashimi units via s_unit)
        from likelihood_ng15 import ng15_likelihood
        self.like  = ng15_likelihood(n_bins=n_bins, s_unit=self.s,
                                     drop_bins=drop_bins)
        self.fbins = self.like.freqs

        # GH nodes/weights for the scattered chirp mass
        xx, ww = hermgauss(self.N_GH)
        self._gh_fac = 10.**(np.sqrt(2.)*xx)     # ^sigma_dex applied per call
        self._gh_w   = ww/np.sqrt(np.pi)

        # base-weight floor: cells contributing less than base_floor of the
        # peak are dropped from the harmonic sum (validated in _validate)
        self.base_floor = base_floor

        # z(t): tg decreases with zg; store ascending in t for np.interp
        o = np.argsort(self.tg)
        self._t_asc, self._z_desc = self.tg[o], self.zg[o]

        # Phi(y; e_t) master y-grid
        self._ly = np.linspace(np.log(1.e-6), np.log(1.e8), 700)

    # -- pieces -----------------------------------------------------------

    def z_of_t(self, t):
        return np.interp(t, self._t_asc, self._z_desc)

    def chirp53_gh(self, sigma_dex):
        """<Mc^{5/3}> under lognormal scatter on both masses (GH 5x5)."""
        if sigma_dex <= 0.:
            m1, m2 = self.Mbh1_0, self.Mbh2_0
            return m1*m2/(m1+m2)**(1./3.)
        fac = self._gh_fac**sigma_dex
        out = 0.
        for i in range(self.N_GH):
            m1s = self.Mbh1_0*fac[i]
            for j in range(self.N_GH):
                m2s  = self.Mbh2_0*fac[j]
                out  = out+self._gh_w[i]*self._gh_w[j] \
                            *m1s*m2s/(m1s+m2s)**(1./3.)
        return out

    def sigma_of_mbh(self, mbh):
        """Inverted Kormendy & Ho (2013) M-sigma relation."""
        return 200.*self.km/self.s*(mbh/(0.309e9*self.Msun))**(1./4.38)

    def f_t_grid(self, delta_kh, rho_boost):
        """Per-cell stellar->GW transition frequency (source frame)."""
        m1   = 10.**delta_kh*self.Mbh1_0
        m2   = 10.**delta_kh*self.Mbh2_0
        Mbin = m1+m2
        sig  = self.sigma_of_mbh(m1)
        rho  = rho_boost*sig**6/(2.*np.pi*self.G**3*Mbin**2)
        a_t  = ((64./(5.*self.H_HARD))*self.G**2*m1*m2*Mbin*sig
                /(self.c**5*rho))**(1./5.)
        return np.sqrt(self.G*Mbin/a_t**3)/np.pi

    def _n_cut(self, e_t, coverage=0.999):
        if e_t <= 0.:
            return 2
        j    = min(np.searchsorted(self.e_tab, e_t), len(self.e_tab)-1)
        cumg = np.cumsum(self.g_tab[:, j])
        k    = np.searchsorted(cumg, coverage*F_enhance(self.e_tab[j]))
        return min(max(int(k)+1, 2), self.n_max)

    def phi_table(self, e_t):
        """Phi(y = f_r/f_t; e_t) on the master log-y grid."""
        y     = np.exp(self._ly)
        lx_tr, e_tr = peters_track(e_t)
        n_use = self._n_cut(e_t)
        Phi   = np.zeros_like(y)
        for n in range(1, n_use+1):
            x   = 2.*y/n
            e_n = np.interp(np.log(x), lx_tr, e_tr, left=e_t, right=0.)
            g_n = np.interp(e_n, self.e_tab, self.g_tab[n])
            F_n = F_enhance(e_n)
            Phi += (2./n)**(2./3.)*g_n/(F_n+x**(-10./3.))
        return Phi

    # -- model ------------------------------------------------------------

    def hc_model(self, theta, f=None):
        """h_c at frequencies f (default: the NG15 bins)."""
        delta_kh, sigma_dex, tau_gyr, e_t, lg_rb = theta
        f = self.fbins if f is None else np.atleast_1d(f)

        Mc53   = 10.**(5.*delta_kh/3.)*self.chirp53_gh(sigma_dex)
        t_m    = self.t_gal+tau_gyr*self.Gyr
        merged = t_m < self.t0
        z_m    = self.z_of_t(np.clip(t_m, None, self.t0))

        base = (self.W*self.occ*Mc53*merged*(1.+z_m)**(-1./3.)
                *self.cellvol).ravel()
        keep = base > self.base_floor*base.max()
        base = base[keep]
        zf   = (1.+z_m).ravel()[keep]
        ft   = self.f_t_grid(delta_kh, 10.**lg_rb).ravel()[keep]

        Phi_tab = self.phi_table(e_t)
        pref = 4.*self.G**(5./3.)/(3.*np.pi**(1./3.)*self.c**2)
        out  = np.zeros(len(f))
        for i, fi in enumerate(f):
            ly    = np.log(np.clip(zf*fi/ft, 1.e-300, None))
            Phi   = np.interp(ly, self._ly, Phi_tab)
            out[i] = np.sqrt(pref*fi**(-4./3.)*np.sum(base*Phi))
        return out

    # -- posterior ---------------------------------------------------------

    def lnprior(self, theta):
        t = np.asarray(theta)
        if np.all(t >= PRIOR_LO) and np.all(t <= PRIOR_HI):
            return 0.
        return -np.inf

    def lnpost(self, theta):
        lp = self.lnprior(theta)
        if not np.isfinite(lp):
            return -np.inf
        return lp+self.like.lnlike_hc(self.hc_model(theta))


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def _validate():
    from eccentric import eccentric_calculator

    print("=== building caches (bk08 + tidal) ===")
    p_bk = build_cache(delay="bk08", hmf_kind="stvir", growth="coev", verbose=False)
    p_td = build_cache(delay="tidal", hmf_kind="stvir", growth="coev", verbose=True)

    print("=== validation against eccentric_calculator (bk08) ===")
    ev = fast_evaluator(p_bk)
    g  = eccentric_calculator()
    g.hmf_kind = "stvir"                       # match the cache's fiducial HMF
    g.setup_harmonics(n_max=600)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.build(H_hard=16., rho_boost=1., tau_hard=0.5*g.Gyr, growth="coev",
                verbose=False)
    fgrid = np.logspace(-9.5, -7.5, 7)/g.s
    for e_t in (0., 0.6, 0.9):
        ref = g.hc_ecc(fgrid, e_t)
        got = ev.hc_model([0., 0.33, 0.5, e_t, 0.], f=fgrid)
        dev = np.max(np.abs(got/ref-1.))
        print(f"  e_t={e_t:.1f}: max |dev| vs hc_ecc = {dev*100:.2f} %")

    print("=== tidal cache: reference amplitude ===")
    et = fast_evaluator(p_td)
    hc_ref = et.hc_model([0., 0.33, 0.5, 0., 0.],
                         f=np.array([1./et.yr]))[0]
    print(f"  tidal, theta=(0,0.33,0.5,0,0): h_c(1/yr) = {hc_ref:.3e}")
    print("  [pure-power-law tidal reference: A_yr = 1.48e-15; "
          "the hardening bend lowers h_c(1/yr) slightly]")

    print("=== timing ===")
    th = [0.15, 0.3, 1.0, 0.6, 0.2]
    t0 = time.time()
    n  = 20
    for _ in range(n):
        et.lnpost(th)
    dt = (time.time()-t0)/n
    print(f"  lnpost: {dt*1000:.0f} ms/eval "
          f"-> {dt*32*4000/3600.:.1f} h for 32x4000 single-core")

    print("=== base_floor sensitivity ===")
    for bf in (1.e-9, 1.e-12):
        et.base_floor = bf
        v = et.lnpost(th)
        print(f"  base_floor={bf:.0e}: lnpost = {v:.4f}")


if __name__ == "__main__":
    _validate()
