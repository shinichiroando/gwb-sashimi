"""
poisson_ppc.py -- realization (finite-source / "cosmic variance") scatter
of the GWB around the deterministic ensemble-mean spectrum.

The Phinney integral gives the ENSEMBLE MEAN h_c^2(f). The realized sky is
a finite Poisson draw of discrete binaries from the same population, and at
the lowest PTA frequency bins the expected number of loud contributors is
small, so the realized spectrum scatters around (and is skewed relative to)
the mean. This script quantifies that scatter for the tidal-delay fiducial
at the NG15 posterior-median parameters, per NG15 frequency bin
(Delta f = 1/T_span), and compares it with the per-bin width of the NG15
free-spectrum KDE posteriors: if the realization scatter is subdominant to
the measurement width, comparing the deterministic mean to the data (as the
likelihood of mcmc_model does) is safe.

Method (event decomposition validated in ind_sources.py: the product of
the SVC08-style count dN/dlnf and the sky-averaged single-source strain
h^2 reproduces the Phinney integrand exactly):
  per cell x Gauss-Hermite mass class, at each bin frequency f_i,
    lambda_k = dN/dlnf|_k / (f_i T_span)              expected count/bin
    dN/dlnf  = w_k 4 pi c chi^2(z_m) (1+z_m) tau_eff,
    tau_eff  = tau_GW(f_r; Mc) * S(f_r)  capped at t(z_m),
    S        = [1+(f_t/f_r)^{10/3}]^{-1}              (loss-cone turnover)
    h_k^2    = (32/5) pi^{4/3} (G Mc)^{10/3} c^{-8} f_r^{4/3} / chi^2
  realized  h_c^2(f_i) = (f_i T) [ sum_bulk lambda h^2 + N(0, var_bulk)
                                   + sum_rare Poisson-sampled h^2 ],
  where classes with lambda > LAM_CUT are treated as Gaussian bulk and the
  rare tail is sampled exactly (total count ~ Poisson, class by weight).

Eccentricity is set to zero for the scatter: an eccentric binary spreads
the same power over many harmonics, so the single-bin variance can only
DECREASE relative to the circular case; the envelope reported here is
therefore conservative. Only the count is Poisson-sampled (sky-averaged
strain per class); inclination scatter is subdominant to the count noise.

Reads  output/mcmc_cache_tidal.npz + output/chain_tidal.npz (+ NG15 KDE).
Writes output/poisson_ppc.npz for fig_paper.fig_ppc and make_numbers.
Called manually: python poisson_ppc.py
"""

import os
import sys

import numpy as np
from scipy.integrate import cumulative_trapezoid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcmc_model import fast_evaluator, OUTDIR

# The fiducial likelihood excludes the 15.8 nHz bin (Sec. V A). The PPC
# must use the SAME bin set, or its worst-case scatter can be reported
# for a bin the fit never sees.
DROP_BINS = (8,)
from likelihood_ng15 import ng15_likelihood

N_REAL   = 4000     # Poisson realizations per bin
LAM_CUT  = 25.      # classes with lambda > LAM_CUT -> Gaussian bulk
KEEP_TOL = 1.e-8    # keep classes covering (1 - KEEP_TOL) of sum lambda*h^2
SEED     = 7


def theta_median(chain_path):
    """Posterior median (same burn-in convention as fig_paper.flat_chain)."""
    d    = np.load(chain_path, allow_pickle=True)
    ch   = d["chain"]
    tau  = d["tau"]
    n    = ch.shape[0]
    burn = min(int(5*np.nanmax(tau)) if np.all(np.isfinite(tau))
               else n//4, n//2)
    return np.median(ch[burn:].reshape(-1, ch.shape[-1]), axis=0)


class poisson_ppc:
    """Event classes + per-bin Poisson realizations from the cache."""

    def __init__(self, cache_path, theta):
        self.ev  = fast_evaluator(cache_path, drop_bins=DROP_BINS)
        self.th  = np.asarray(theta)
        d = np.load(cache_path, allow_pickle=False)

        # comoving distance chi(z) from the cached t(z) table:
        # 1/H = (1+z)|dt/dz|  ->  chi = int c (1+z)|dt/dz| dz
        zg, tg = d["zg"], d["tg"]
        dtdz   = np.gradient(tg, zg)
        chi_g  = cumulative_trapezoid(self.ev.c*(1.+zg)*np.abs(dtdz), zg,
                                      initial=0.)
        self._chi = lambda z: np.interp(z, zg, chi_g)
        self._t_of_z = lambda z: np.interp(z, zg, tg)

        self._build_events()

    def _build_events(self):
        """Flattened (weight, z_m, Mc, f_t) event classes at theta."""
        ev = self.ev
        delta, sigma, tau_gyr, _, lg_rb = self.th

        t_m    = ev.t_gal+tau_gyr*ev.Gyr
        merged = t_m < ev.t0
        z_m    = ev.z_of_t(np.clip(t_m, None, ev.t0))
        w_cell = (ev.W*ev.occ*merged*ev.cellvol)                # [1/Mpc^3]

        sel0 = w_cell > 0.
        w0   = w_cell[sel0]
        zm0  = np.broadcast_to(z_m, w_cell.shape)[sel0]
        # Mbh2_0 is (1, Nz, N_ma) in the cache (satellite painting is
        # M0-independent); broadcast both mass grids to the cell grid
        m1b  = 10.**delta*np.broadcast_to(ev.Mbh1_0, w_cell.shape)[sel0]
        m2b  = 10.**delta*np.broadcast_to(ev.Mbh2_0, w_cell.shape)[sel0]

        H_HARD = ev.H_HARD
        rho_b  = 10.**lg_rb
        fac, wn = ev._gh_fac**sigma, ev._gh_w

        # per-cell transition frequency at the CENTRAL (unscattered) masses,
        # exactly as the likelihood model applies it (fast_evaluator.f_t_grid
        # takes no scatter), so the event-sum mean reproduces hc_model
        Mbin0 = m1b+m2b
        sig0  = ev.sigma_of_mbh(m1b)
        rho0  = rho_b*sig0**6/(2.*np.pi*ev.G**3*Mbin0**2)
        a_t0  = ((64./(5.*H_HARD))*ev.G**2*m1b*m2b*Mbin0*sig0
                 /(ev.c**5*rho0))**(1./5.)
        ft0   = np.sqrt(ev.G*Mbin0/a_t0**3)/np.pi

        w_l, zm_l, mc_l, ft_l = [], [], [], []
        for i in range(ev.N_GH):
            m1 = m1b*fac[i]
            for j in range(ev.N_GH):
                m2   = m2b*fac[j]
                Mbin = m1+m2
                mc   = (m1*m2)**(3./5.)/Mbin**(1./5.)
                w_l.append(w0*wn[i]*wn[j])
                zm_l.append(zm0)
                mc_l.append(mc)
                ft_l.append(ft0)
        self.w  = np.concatenate(w_l)
        self.zm = np.concatenate(zm_l)
        self.mc = np.concatenate(mc_l)
        self.ft = np.concatenate(ft_l)
        self.chi   = self._chi(self.zm)
        self.t_cos = self._t_of_z(self.zm)

    def bin_quantities(self, f):
        """(lambda, h^2) per event class at bin frequency f (counts per
        Delta f = 1/T_span)."""
        ev = self.ev
        T  = ev.like.T_span
        fr = (1.+self.zm)*f
        tau_gw = 5./96.*np.pi**(-8./3.) \
                 *(ev.G*self.mc/ev.c**3)**(-5./3.)*fr**(-8./3.)
        S      = 1./(1.+(self.ft/fr)**(10./3.))
        tau    = np.minimum(tau_gw*S, self.t_cos)
        dNdlnf = self.w*4.*np.pi*ev.c*self.chi**2*(1.+self.zm)*tau
        lam    = dNdlnf/(f*T)
        h2     = 32./5.*np.pi**(4./3.)*(ev.G*self.mc)**(10./3.)/ev.c**8 \
                 *fr**(4./3.)/self.chi**2
        return lam, h2

    def realize_bin(self, f, n_real, rng, eps_h2=1.e-4):
        """Realized h_c^2 samples at bin frequency f + diagnostics.

        Partition criterion: a class is safe to Gaussianize iff a SINGLE
        event of it cannot move the bin power appreciably, i.e.
        h^2 <= eps_h2 * sum(lambda h^2): the combined variance of all such
        classes is bounded by eps_h2 * mean^2, so their Gaussian residual
        is a <=1% perturbation. Every class with h^2 above the threshold
        and lambda <= LAM_CUT (the rare-loud tail that drives the skewed
        realization scatter) is Poisson-sampled event by event; loud
        classes with lambda > LAM_CUT fluctuate at <= 1/sqrt(LAM_CUT)
        relative and stay Gaussian."""
        ev = self.ev
        T  = ev.like.T_span
        lam, h2 = self.bin_quantities(f)

        # keep the classes carrying (1-KEEP_TOL) of the mean power
        p   = lam*h2
        o   = np.argsort(p)[::-1]
        cum = np.cumsum(p[o])
        n_k = np.searchsorted(cum, (1.-KEEP_TOL)*cum[-1])+1
        k   = o[:n_k]
        lam, h2 = lam[k], h2[k]

        # exact-sampling set: single-event-relevant AND rare
        mean_tot = np.sum(lam*h2)
        samp = (h2 > eps_h2*mean_tot) & (lam <= LAM_CUT)

        # Gaussian bulk = everything not exactly sampled
        gb = ~samp
        mean_bulk = np.sum(lam[gb]*h2[gb])
        sd_bulk   = np.sqrt(np.sum(lam[gb]*h2[gb]**2))
        lam_s, h2_s = lam[samp], h2[samp]
        Lam  = np.sum(lam_s)
        cumw = np.cumsum(lam_s)
        n_s  = int(np.sum(samp))

        hc2 = np.empty(n_real)
        for r in range(n_real):
            K   = rng.poisson(Lam)
            idx = np.searchsorted(cumw, rng.uniform(0., Lam, K))
            hc2[r] = mean_bulk+rng.normal(0., sd_bulk) \
                     +np.sum(h2_s[np.minimum(idx, len(h2_s)-1)])
        hc2 = np.clip(hc2, 0., None)*f*T   # Gaussian-bulk tail can graze 0
        diag = dict(mean=(mean_bulk+np.sum(lam_s*h2_s))*f*T,
                    lam_tot=np.sum(lam), lam_samp=Lam, n_samp=int(n_s),
                    sd_over_mean=sd_bulk/max(mean_bulk, 1e-300),
                    n_neg=int(np.sum(hc2 <= 0.)))
        return hc2, diag


def main():
    cache = os.path.join(OUTDIR, "mcmc_cache_tidal.npz")
    # the fiducial excludes the 15.8 nHz bin; use those chains when the
    # production refit is finished (checkpoints carry tau = NaN)
    def _done(tag):
        q = os.path.join(OUTDIR, f"chain_{tag}.npz")
        if not os.path.exists(q):
            return False
        try:
            return bool(np.all(np.isfinite(np.load(q, allow_pickle=True)["tau"])))
        except Exception:
            return False
    tag = next((t for t in ("tidal_n13_rhowide", "tidal_n13",
                            "tidal_no16nhz", "tidal")
                if _done(t)), "tidal")
    chain = os.path.join(OUTDIR, f"chain_{tag}.npz")
    print(f"posterior median from chain_{tag}.npz")
    th    = theta_median(chain)
    print(f"posterior median theta = {np.round(th, 3)}")

    pp  = poisson_ppc(cache, th)
    ev  = pp.ev
    print(f"event classes: {len(pp.w):d}")

    # cross-check: event-sum mean vs the deterministic evaluator (e_t = 0)
    th0 = th.copy()
    th0[3] = 0.                                   # circular limit
    hc_det = ev.hc_model(th0)
    rng  = np.random.default_rng(SEED)
    qs, sig_dex, lam_tot, hc_mean = [], [], [], []
    for i, f in enumerate(ev.fbins):
        hc2, diag = pp.realize_bin(f, N_REAL, rng)
        hc   = np.sqrt(hc2)
        qs.append(np.percentile(hc, [2.5, 16., 50., 84., 97.5]))
        # heavy-tail-robust scatter: half the 16-84 spread in log10 h_c
        sig_dex.append(0.5*(np.log10(qs[-1][3])-np.log10(qs[-1][1])))
        lam_tot.append(diag["lam_tot"])
        hc_mean.append(np.sqrt(diag["mean"]))
        print(f"  bin {i+1:2d}: <N> = {diag['lam_tot']:9.1f}  "
              f"mean/det = {np.sqrt(diag['mean'])/hc_det[i]:.4f}  "
              f"scatter = {sig_dex[-1]:.4f} dex  "
              f"[n_samp={diag['n_samp']}, sd/mu={diag['sd_over_mean']:.3f}, "
              f"n_neg={diag['n_neg']}]")
    qs = np.array(qs).T

    # NG15 per-bin 68% KDE half-width in dex (in h_c)
    like = ev.like          # same bin set as the fiducial likelihood
    kde68 = []
    for i in range(like.n_bins):
        pdf = np.exp(like.lnpdf[i])
        cdf = np.cumsum(pdf)
        cdf = cdf/cdf[-1]
        q16, q84 = np.interp([0.16, 0.84], cdf, like.lgrho_grid)
        kde68.append(0.5*(q84-q16))               # log10 rho = log10 hc + const
    kde68 = np.array(kde68)

    ratio = np.array(sig_dex)/kde68
    print("\nbin  <N>/bin    scatter[dex]  KDE68[dex]  ratio")
    for i in range(len(ev.fbins)):
        print(f" {i+1:2d}  {lam_tot[i]:9.1f}   {sig_dex[i]:.4f}       "
              f"{kde68[i]:.4f}      {ratio[i]:.3f}")

    out = os.path.join(OUTDIR, "poisson_ppc.npz")
    np.savez_compressed(out,
                        fbins_hz=ev.like.freqs_hz, hc_det=hc_det,
                        hc_mean=np.array(hc_mean), hc_q=qs,
                        sig_dex=np.array(sig_dex), kde68_dex=kde68,
                        ratio=ratio, lam_tot=np.array(lam_tot),
                        theta_med=th, n_real=N_REAL, seed=SEED,
                        bin_index=np.array(
                            [i for i in range(1, 15)
                             if i not in set(DROP_BINS)], dtype=int),
                        drop_bins=np.array(DROP_BINS, dtype=int))
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
