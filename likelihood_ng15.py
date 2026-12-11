"""
likelihood_ng15.py -- NANOGrav 15-yr free-spectrum likelihood from the
official KDE representations (Lamb, Taylor & van Haasteren 2023, PRD 108,
103019; data: Zenodo 21844115, v2.0.0, CC-BY-4.0, which corrects the
PTMCMCSampler parallel-tempering bug of v1.x; Agazie et al. 2026, ApJL
1006, L67).  Another KDE directory can be selected with NG15_KDE_DIR.

The data directory 30f_fs{hd}_ceffyl contains, for each of 30 frequency
bins f_i = i/T_span (T_span = 16.03 yr), the natural log of the KDE
posterior density of log10 rho_i, normalized over the log10 rho grid
(verified: int exp(den) dlog10rho = 1.000 per bin). rho_i is the
free-spectrum excess-power amplitude [s] related to the characteristic
strain by (e.g. Agazie et al. 2023, ApJL 951 L8; Lamb et al. 2023)

    rho_i^2 = h_c^2(f_i) / (12 pi^2 f_i^3 T_span).

The factorized-likelihood approximation (ceffyl) treats bins as
independent:  ln L = sum_i ln p_i(log10 rho_i(model)).

We use the first N_BINS = 14 bins by default, matching the frequency
range NANOGrav used for the HD-correlated GWB analyses (Agazie et al.
2023); higher bins are white-noise dominated.

Units: sashimi multiplicative convention (Mpc = s = Msun = 1); the KDE
data are in plain seconds, so rho is converted by dividing by `s_unit`.
"""

import os

import numpy as np

# NG15_KDE_DIR overrides the data set without touching the callers, e.g.
#   NG15_KDE_DIR=data_ng15/ceffyl_data_v2.0.0/30f_fs{hd}_ceffyl
# for the Zenodo v2.0.0 release (PTMCMCSampler PT-swap fix, Agazie et al.
# 2026 erratum). Environment variables reach "spawn" worker processes.
DATA_DIR = os.environ.get("NG15_KDE_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data_ng15", "ceffyl_data_v2.0.0", "30f_fs{hd}_ceffyl")
if not os.path.isabs(DATA_DIR):
    DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            DATA_DIR)
N_BINS_DEFAULT = 14


class ng15_likelihood:
    """Factorized free-spectrum likelihood, ceffyl-style."""

    def __init__(self, n_bins=N_BINS_DEFAULT, s_unit=1., data_dir=DATA_DIR,
                 drop_bins=()):
        """s_unit: value of one second in the caller's unit system
        (sashimi convention: pass calculator.s).

        drop_bins: 1-based bin indices to exclude from the factorized
        product, e.g. drop_bins=(8,) removes the 15.8 nHz bin that the
        NANOGrav chromatic-noise reanalysis identifies as a noise-model
        artifact.  T_span is always set by the fundamental of the FULL
        frequency array, so dropping bins never rescales the grid."""
        freqs_hz  = np.load(os.path.join(data_dir, "freqs.npy"))
        self.lgrho_grid = np.load(os.path.join(data_dir, "log10rhogrid.npy"))
        lnpdf_all       = np.load(os.path.join(data_dir, "density.npy"))[0]
        if not (1 <= n_bins <= len(freqs_hz)):
            raise ValueError(f"n_bins must be in [1, {len(freqs_hz)}]")
        self.s_unit = s_unit
        # observing span: 1/f_1 of the full grid, independent of drop_bins
        self.T_span = s_unit/freqs_hz[0]                 # caller units
        drop = {int(b) for b in drop_bins}
        if any(b < 1 or b > n_bins for b in drop):
            raise ValueError(f"drop_bins must lie in [1, {n_bins}]")
        keep = np.array([i for i in range(n_bins) if i+1 not in drop],
                        dtype=int)
        if keep.size == 0:
            raise ValueError("drop_bins removed every bin")
        self.drop_bins = tuple(sorted(drop))
        self.n_bins   = int(keep.size)
        self.freqs_hz = freqs_hz[keep]
        self.freqs    = self.freqs_hz/s_unit            # caller units
        # per-bin normalized ln pdf tables
        self.lnpdf    = lnpdf_all[keep]

    def lnlike_hc(self, hc_bins):
        """ln L for model characteristic strain h_c evaluated at self.freqs.
        hc_bins: array (n_bins,), dimensionless h_c."""
        hc2   = np.asarray(hc_bins)**2
        rho2  = hc2/(12.*np.pi**2*self.freqs**3*self.T_span)   # [time^2]
        # convert to plain seconds^2 before comparing with the KDE tables
        lgrho = 0.5*np.log10(np.clip(rho2, 1.e-300, None)/self.s_unit**2)
        lnL   = 0.
        for i in range(self.n_bins):
            # np.interp clamps to the table edges. v2.0.0 spans log10rho in
            # [-9, -4] (the free-spectrum prior); v1.1 spanned [-15.1, -0.9].
            # Below -9 the noise-dominated bins are flat in v1.1 (plateau),
            # so clamping at the edge value loses no information.
            lnL += np.interp(lgrho[i], self.lgrho_grid, self.lnpdf[i])
        return lnL

    def lnlike_powerlaw(self, A_yr, gamma, yr_unit=None):
        """Convenience: ln L of a pure power law
        h_c = A_yr (f yr)^{(3-gamma)/2}. yr_unit: one year in caller units
        (default: 3.15576e7 * s_unit)."""
        yr = 3.15576e7*self.s_unit if yr_unit is None else yr_unit
        hc = A_yr*(self.freqs*yr)**((3.-gamma)/2.)
        return self.lnlike_hc(hc)


def _selftest():
    like = ng15_likelihood()
    print(f"bins: {like.n_bins}, f_1 = {like.freqs_hz[0]:.4e} Hz, "
          f"T_span = {like.T_span/3.15576e7:.2f} yr")
    # the published gamma=13/3 fit should sit near the likelihood peak
    Agrid = np.linspace(1.e-15, 4.5e-15, 71)
    lnL   = np.array([like.lnlike_powerlaw(A, 13./3.) for A in Agrid])
    Abest = Agrid[np.argmax(lnL)]
    # 1-sigma from delta lnL = 0.5
    ok    = lnL > lnL.max()-0.5
    print(f"power-law gamma=13/3: A_yr(best) = {Abest:.2e} "
          f"(+{Agrid[ok][-1]-Abest:.1e}/-{Abest-Agrid[ok][0]:.1e})")
    print("  [published: 2.4 (+0.7/-0.6) e-15, Agazie et al. 2023]")
    # free gamma
    gg  = np.linspace(2.0, 5.5, 71)
    L2  = np.array([[like.lnlike_powerlaw(A, g) for g in gg] for A in Agrid])
    ib  = np.unravel_index(np.argmax(L2), L2.shape)
    print(f"free power law: A_yr = {Agrid[ib[0]]:.2e}, gamma = {gg[ib[1]]:.2f}")
    print("  [published free fit: gamma = 3.2 +- 0.6]")


if __name__ == "__main__":
    _selftest()
