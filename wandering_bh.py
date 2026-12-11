"""
wandering_bh.py -- convert the tidal-stall prediction into a wandering-BH
census comparable to cosmological-simulation demographics, turning the GWB
fit into a falsifiable EM-side prediction that a fixed-mass merger delay
cannot make: the GWB constrains the merged binaries, and the SAME calibrated
dynamics predict the ones that never merge.

Definition of a wanderer here: a satellite that has not delivered its BH to
the host nucleus by z=0 (galaxy-merger redshift z_sink = NaN under the
fiducial tidal model).  This is a LOWER bound on the wandering population:
it excludes GW-recoil kicks and disruption AFTER arrival, and counts only
the kpc-scale halo-stage stall.  The satellite BH is frozen at infall (the
paper's satellite treatment).

NB on "permanent": with the stellar floor m_eff = m_DM + m_star the drag
never switches off, so du/dt -> -K m_star < 0 and EVERY satellite arrives
eventually.  "Stalled" here is therefore a statement about timescales, not
about eternity: the sinking time still owed at z=0 exceeds a Hubble time
(see remaining_sink_time).  BK08 has such a population too -- measured
below -- so the discriminant is the SHAPE of the boundary, not its
existence: the tidal criterion is on the mass ratio alone (a nearly
vertical wall in xi), while BK08's boundary sweeps steeply with z_a.

Per host of z=0 mass M0, from the Yang+11 accretion distribution
Na = d2N/(dln m_a dln(1+z_a)) per host (recovered as W / n_lnM0):
  N_wander(M0) = int Na * 1_stall * occ  dln m_a dln(1+z_a)
  M_wander(M0) = int Na * Mbh_sat * 1_stall * occ  ...
Central (nuclear) BH of the host at z=0, from the same scaling relation:
  M_cen(M0)    = mbh_of_mstar( mstar_moster13(M0, 0) )
  f_wander(M0) = M_wander / (M_cen + M_wander)

Cosmic budget (host-HMF-weighted; the analogue of a simulation's "locally
~10% of BH mass is wandering"): the two comoving mass densities
  rho_wander = int W  Mbh_sat 1_stall occ  dV   (per-merger-event density)
  rho_cen    = int (dn/dlnM0)|_{z=0} Mbh_cen occ_cen  dlnM0
give  f_wander_cosmic = rho_wander / (rho_wander + rho_cen).
The census is a z=0 snapshot, which is what a survey measures; the model
does not track spatial position, so N_wander is the total halo inventory,
closer to a within-virial-radius count than a within-10-kpc count.

Comparison anchors (fetched values quoted in the printout, verify before
citing): Tremmel+2018 (Romulus25) ~12 wanderers (M_BH>1e6 Msun) within
R_vir of a MW-mass halo; Ricarte+2021 ~10% of the local BH mass budget
wandering, scaling ~linearly with halo mass.

Rebuilds the fiducial population (coev + tidal + stvir), a few seconds.
Writes output/wandering_bh.npz + output/wandering_bh.png.
Called manually: python wandering_bh.py
"""

import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gwb_sashimi import gwb_calculator

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

MW_M200 = 1.0e12      # Msun; MW-mass host for the Tremmel comparison
MBH_CUT = 1.0e6       # Msun; Tremmel wanderer mass threshold

# delay-model discrimination forecast (offset-AGN / astrometric census):
# observability thresholds on the wanderer BH mass (both well above the
# seed floor Mbh(Mstar=1e8) ~ 1.6e5 Msun, so the discriminating fraction
# is robust to the seed model), the target confidence, and the galaxy/
# group host-mass window where the two delays diverge most.
DISC_MBH_THR  = (1.0e6, 1.0e7)   # Msun; localized-BH observability cuts
DISC_NSIGMA   = 3.0              # separation confidence (Gaussian sigma)
DISC_M0_RANGE = (11.5, 13.5)     # log10 M0 window for the sweet spot


def _axis_logweights(x):
    """Trapezoidal quadrature weights for an integral in ln(x)."""
    lx = np.log(x)
    dl = np.gradient(lx)
    dl[0] *= 0.5
    dl[-1] *= 0.5
    return dl


def _cosmic_budget(g, stall, Mbh_sat, occ):
    """(f_sat, f_wander_gal, f_wander_cosmic) for an arbitrary wandering
    mask `stall` on a computed population g.res. f_sat = W-weighted
    fraction of accreted satellites in the mask; the two f_wander are the
    z=0 BH-mass-budget fractions (galaxy scale M0<1e13, and full)."""
    Msun = g.Msun
    M0   = g.res["M0"]
    cellvol = g._cell_volumes()
    W = g.res["W"]
    rho_wander = np.sum(W*Mbh_sat*stall*occ*cellvol)/Msun
    f_sat = np.sum(W*stall*occ*cellvol)/np.sum(W*occ*cellvol)
    wM   = _axis_logweights(M0/Msun)
    n0   = g.hmf_dndlnM(M0, 0.)
    Mbh_cen0 = g.mbh_of_mstar(g.mstar_moster13(M0, 0.))/Msun
    occ_cen0 = g.mstar_moster13(M0, 0.) > 1.e8*Msun
    rho_cen  = np.sum(n0*Mbh_cen0*Msun*occ_cen0*wM)/Msun
    f_cosmic = rho_wander/(rho_wander+rho_cen)
    rho_w_M0 = np.sum(W*Mbh_sat*stall*occ*cellvol, axis=(1, 2))/Msun
    rho_c_M0 = n0*Mbh_cen0*occ_cen0*wM
    lgM0 = np.log10(M0/Msun)
    cw, cc = np.cumsum(rho_w_M0), np.cumsum(rho_c_M0)
    f_gal = np.interp(13., lgM0, cw/(cw+cc))
    return f_sat, f_gal, f_cosmic


def _per_host_fwander(g, mask, Mbh_sat, occ):
    """Per-host f_wander(M0) and N_wander(M0) for a wandering mask, via the
    per-host accretion distribution Na = W/n_lnM0 (used to overplot the BK08
    curve on the tidal one)."""
    Msun = g.Msun
    M0   = g.res["M0"]
    z    = g.res["zdist"]
    ma   = g.res["ma"]
    dlnM = np.clip(np.gradient(np.log(g.res["Mz"]/Msun),
                               np.log(M0/Msun), axis=0), 0., None)
    nl = g.hmf_dndlnM(g.res["Mz"], z.reshape(1, -1))*dlnM
    Na = np.where(nl[:, :, None] > 0.,
                  g.res["W"]/np.where(nl[:, :, None] > 0., nl[:, :, None], 1.),
                  0.)
    wz = _axis_logweights(1.+z).reshape(1, -1, 1)
    wm = _axis_logweights(ma/Msun).reshape(1, 1, -1)
    keep = (Na*occ*mask)*wz*wm
    N_w = np.sum(keep, axis=(1, 2))
    M_w = np.sum(keep*Mbh_sat, axis=(1, 2))/Msun
    Mcen = g.mbh_of_mstar(g.mstar_moster13(M0, 0.))/Msun
    return M_w/(Mcen+M_w), N_w


def _per_host_frac(g, mask, lgM0_target=13.):
    """N_a-weighted fraction of the satellites accreted by a SINGLE host of
    mass 10^lgM0_target that satisfy `mask`.

    The fractions quoted in the paper are integrated over the whole host
    mass function, which is the right weighting for a cosmological census
    but is NOT what Fig. 2 shows: that panel is one 1e13 Msun host, where
    the fractions are roughly twice as large. Both are reported so the
    figure and the text cannot be confused for one another."""
    Msun = g.Msun
    M0   = g.res["M0"]
    z    = g.res["zdist"]
    ma   = g.res["ma"]
    dlnM = np.clip(np.gradient(np.log(g.res["Mz"]/Msun),
                               np.log(M0/Msun), axis=0), 0., None)
    nl = g.hmf_dndlnM(g.res["Mz"], z.reshape(1, -1))*dlnM
    Na = np.where(nl[:, :, None] > 0.,
                  g.res["W"]/np.where(nl[:, :, None] > 0., nl[:, :, None], 1.),
                  0.)
    wz = _axis_logweights(1.+z).reshape(1, -1, 1)
    wm = _axis_logweights(ma/Msun).reshape(1, 1, -1)
    w  = (Na*g.res["occ"])*wz*wm
    i0 = int(np.argmin(np.abs(np.log10(M0/Msun)-lgM0_target)))
    return float(np.sum((w*mask)[i0])/np.sum(w[i0]))


def _number_offset(g, mask, Mthr):
    """Per-host NUMBER of massive wanderers N_w(M0; M_BH_sat > Mthr) and the
    per-host central count N_cen(M0) in {0,1}.  Counting (not mass-budget)
    is the observable an offset-AGN or astrometric census measures; the
    seed population below the occupation floor is excluded by Mthr, so the
    resulting fraction is robust to the seed model."""
    Msun = g.Msun
    M0   = g.res["M0"]
    z    = g.res["zdist"]
    ma   = g.res["ma"]
    Mbh_sat = np.broadcast_to(g.res["Mbh2"], g.res["W"].shape)
    dlnM = np.clip(np.gradient(np.log(g.res["Mz"]/Msun),
                               np.log(M0/Msun), axis=0), 0., None)
    nl = g.hmf_dndlnM(g.res["Mz"], z.reshape(1, -1))*dlnM
    Na = np.where(nl[:, :, None] > 0.,
                  g.res["W"]/np.where(nl[:, :, None] > 0., nl[:, :, None], 1.),
                  0.)
    wz = _axis_logweights(1.+z).reshape(1, -1, 1)
    wm = _axis_logweights(ma/Msun).reshape(1, 1, -1)
    keep = (Na*g.res["occ"]*mask)*wz*wm
    N_w  = np.sum(keep*(Mbh_sat > Mthr*Msun), axis=(1, 2))
    occ_cen = (g.mstar_moster13(M0, 0.) > 1.e8*Msun).astype(float)
    return N_w, occ_cen


def _volume_offset(g, mask, Mthr):
    """Volume-limited (HMF-weighted) comoving number densities of massive
    wanderers and of nuclear BHs above Mthr, for the offset fraction a
    volume-limited survey would measure."""
    Msun = g.Msun
    M0   = g.res["M0"]
    cv   = g._cell_volumes()
    Mbh_sat = np.broadcast_to(g.res["Mbh2"], g.res["W"].shape)
    n_w = np.sum(g.res["W"]*mask*g.res["occ"]*(Mbh_sat > Mthr*Msun)*cv)
    wM  = _axis_logweights(M0/Msun)
    n0  = g.hmf_dndlnM(M0, 0.)
    ms  = g.mstar_moster13(M0, 0.)
    Mbh_cen = g.mbh_of_mstar(ms)/Msun
    n_c = np.sum(n0*(ms > 1.e8*Msun)*(Mbh_cen > Mthr)*wM)
    return n_w, n_c


def discrimination_forecast(g, stall, gb, bk08_z0):
    """How large an offset-AGN / wandering-BH census separates the tidal
    from the fixed-mass BK08 delay?  The two predict different NUMBER
    offset fractions f_off = N_w(>Mthr)/(N_w(>Mthr)+N_cen); localizing the
    nuclear-vs-offset status of N massive black holes measures f_off with
    binomial error, so a DISC_NSIGMA separation needs

        N_sys = DISC_NSIGMA^2 * f_bar (1-f_bar) / (f_tidal - f_bk08)^2 .

    Returns a dict keyed by Mthr with per-host curves, the galaxy/group
    sweet spot (smallest N_sys), and the volume-limited count; prints a
    summary.  Reuses the already-built tidal (g/stall) and BK08 (gb/
    bk08_z0) populations so nothing is recomputed."""
    lgM0 = np.log10(g.res["M0"]/g.Msun)
    out  = {}
    print("\n=== delay-model discrimination: offset-AGN / wandering census ===")
    print(f"  (N_sys = {DISC_NSIGMA:.0f}-sigma census of localized massive BHs)")
    for Mthr in DISC_MBH_THR:
        Nw_t, occ_cen = _number_offset(g,  stall,   Mthr)
        Nw_b, _       = _number_offset(gb, bk08_z0, Mthr)
        fo_t = Nw_t/(Nw_t+occ_cen+1.e-30)
        fo_b = Nw_b/(Nw_b+occ_cen+1.e-30)
        fbar = 0.5*(fo_t+fo_b)
        dfo  = fo_t-fo_b
        with np.errstate(divide="ignore", invalid="ignore"):
            Nsys = DISC_NSIGMA**2*fbar*(1.-fbar)/dfo**2
        win = ((lgM0 >= DISC_M0_RANGE[0]) & (lgM0 <= DISC_M0_RANGE[1])
               & (dfo > 0.) & np.isfinite(Nsys))
        ib  = np.where(win)[0][np.argmin(Nsys[win])]
        n_w, n_c = _volume_offset(g,  stall,   Mthr)
        m_w, _   = _volume_offset(gb, bk08_z0, Mthr)
        fov_t = n_w/(n_w+n_c)
        fov_b = m_w/(m_w+n_c)
        fbv   = 0.5*(fov_t+fov_b)
        Nvol  = DISC_NSIGMA**2*fbv*(1.-fbv)/(fov_t-fov_b)**2
        out[Mthr] = dict(lgM0=lgM0, fo_t=fo_t, fo_b=fo_b, Nsys=Nsys,
                         lgM0_best=lgM0[ib], fo_t_best=fo_t[ib],
                         fo_b_best=fo_b[ib], Nsys_best=Nsys[ib],
                         fov_t=fov_t, fov_b=fov_b, Nvol=Nvol)
        print(f"  M_BH>{Mthr:.0e}: sweet spot log10 M0={lgM0[ib]:.1f}  "
              f"f_off {fo_t[ib]*100:.0f}% (tidal) vs {fo_b[ib]*100:.0f}% (BK08)"
              f"  -> N_sys={Nsys[ib]:.0f};  volume-limited N={Nvol:.0f} "
              f"(f_off {fov_t*100:.0f}% vs {fov_b*100:.0f}%)")
    return out


def compare_delays():
    """Does the z=0 wandering census actually discriminate the tidal
    delay from the fixed-mass BK08 delay?  Both models leave satellites
    non-coalesced at z=0 (t_gal > t0), and both leave some owing more than
    another Hubble time, so the census has to be compared under a common
    z=0-non-coalesced criterion rather than by asserting that one model
    stalls and the other does not."""
    gt = gwb_calculator(); gt.hmf_kind = "stvir"
    gb = gwb_calculator(); gb.hmf_kind = "stvir"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gt.compute(kernel="yang", delay="tidal", growth="coev", sigma_dex=0.,
                   tidal_kwargs=dict(n_eta=1), verbose=False)
        gb.compute(kernel="yang", delay="bk08", growth="coev", sigma_dex=0.,
                   verbose=False)
    Mbh_t = np.broadcast_to(gt.res["Mbh2"], gt.res["W"].shape)
    Mbh_b = np.broadcast_to(gb.res["Mbh2"], gb.res["W"].shape)
    z_sink = gt.sink["z_sink"][:, :, :, 0]
    tidal_perm = np.isnan(z_sink)                                # permanent
    t_gal_t = np.where(tidal_perm, np.inf,
                       gt.cosmic_time(np.nan_to_num(z_sink)))
    tidal_z0 = t_gal_t > gt.t0                                   # by z=0
    tau_df = gb.tau_df_bk08(gb.res["Mz"][:, :, None],
                            gb.res["ma"].reshape(1, 1, -1),
                            gb.res["zdist"].reshape(1, -1, 1), eta=0.5)
    t_gal_b = gb.cosmic_time(gb.res["zdist"]).reshape(1, -1, 1)+tau_df
    bk08_z0 = t_gal_b > gb.t0                                    # by z=0

    print("=== does the z=0 wandering census discriminate tidal vs BK08? ===")
    print(f"{'criterion':34s}  f_sat   f_gal   f_cosmic")
    for name, g, mask, Mbh in (
        ("tidal not-arrived (z_sink=NaN)", gt, tidal_perm, Mbh_t),
        ("tidal not-merged by z=0",      gt, tidal_z0,   Mbh_t),
        ("BK08  not-merged by z=0",      gb, bk08_z0,    Mbh_b)):
        fs, fg, fc = _cosmic_budget(g, mask, Mbh, g.res["occ"])
        print(f"  {name:32s} {fs*100:5.1f}%  {fg*100:5.1f}%  {fc*100:5.1f}%")
    print("  [f_sat: W-weighted fraction of accreted satellites wandering;")
    print("   f_gal: BH-mass budget wandering at M0<1e13; f_cosmic: full]")

    # where do the two z=0 populations differ? median accretion redshift
    def _zmed(g, mask):
        w = (g.res["W"]*mask*g.res["occ"]*g._cell_volumes())
        wz = np.sum(w, axis=(0, 2)); zc = g.res["zdist"]
        c = np.cumsum(wz)/np.sum(wz)
        return np.interp(0.5, c, zc)
    print(f"  median z_acc of wanderers: tidal(perm) {_zmed(gt, tidal_perm):.2f}, "
          f"tidal(z0) {_zmed(gt, tidal_z0):.2f}, BK08(z0) {_zmed(gb, bk08_z0):.2f}")


def main():
    g = gwb_calculator()
    g.hmf_kind = "stvir"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.compute(kernel="yang", delay="tidal", growth="coev",
                  sigma_dex=0.0,           # census is a mass inventory, no
                                            # scatter needed on the mean masses
                  tidal_kwargs=dict(n_eta=1), verbose=True)
    r   = g.res
    M0  = r["M0"]                          # (N_M0,)   [Msun units internal]
    z   = r["zdist"]                       # (Nz,)
    ma  = r["ma"]                          # (N_ma,)
    Msun = g.Msun

    # permanently stalled cells: z_sink = NaN (same criterion as build_cache)
    z_sink = g.sink["z_sink"][:, :, :, 0]  # n_eta = 1
    stall  = np.isnan(z_sink)              # (N_M0, Nz, N_ma)
    occ    = r["occ"]                      # (N_M0, Nz, N_ma) bool

    # satellite BH (frozen at infall), broadcast to the cell grid
    Mbh_sat = np.broadcast_to(r["Mbh2"], r["W"].shape)   # (N_M0,Nz,N_ma)

    # recover the per-host accretion distribution Na = W / n_lnM0
    dlnM_dlnM0 = np.gradient(np.log(r["Mz"]/Msun),
                             np.log(M0/Msun), axis=0)
    dlnM_dlnM0 = np.clip(dlnM_dlnM0, 0., None)
    n_lnM0 = g.hmf_dndlnM(r["Mz"], z.reshape(1, -1))*dlnM_dlnM0
    Na = np.where(n_lnM0[:, :, None] > 0., r["W"]/np.where(
        n_lnM0[:, :, None] > 0., n_lnM0[:, :, None], 1.), 0.)

    # ---- per-host census -------------------------------------------------
    wz = _axis_logweights(1.+z).reshape(1, -1, 1)
    wm = _axis_logweights(ma/Msun).reshape(1, 1, -1)
    cell2 = wz*wm                                    # (1,Nz,N_ma)

    keep      = (Na*occ*stall)*cell2
    N_wander  = np.sum(keep, axis=(1, 2))            # per host, all masses
    N_wander6 = np.sum(keep*(Mbh_sat > MBH_CUT*Msun), axis=(1, 2))
    M_wander  = np.sum(keep*Mbh_sat, axis=(1, 2))/Msun   # Msun per host

    ms_cen0  = g.mstar_moster13(M0, 0.)
    Mbh_cen0 = g.mbh_of_mstar(ms_cen0)/Msun          # Msun
    occ_cen0 = ms_cen0 > 1.e8*Msun
    f_wander = M_wander/(Mbh_cen0+M_wander)

    # MW-mass host (log-interpolate in M0)
    lgM0 = np.log10(M0/Msun)
    Nmw  = np.interp(np.log10(MW_M200), lgM0, N_wander)
    Nmw6 = np.interp(np.log10(MW_M200), lgM0, N_wander6)
    fmw  = np.interp(np.log10(MW_M200), lgM0, f_wander)

    # ---- cosmic BH mass budget (HMF-weighted) ----------------------------
    cellvol = g._cell_volumes()
    rho_wander = np.sum(r["W"]*Mbh_sat*stall*occ*cellvol)/Msun   # Msun/Mpc^3
    N_wander_dens = np.sum(r["W"]*stall*occ*cellvol)            # /Mpc^3

    wM   = _axis_logweights(M0/Msun)
    n0   = g.hmf_dndlnM(M0, 0.)                                  # dn/dlnM0
    rho_cen  = np.sum(n0*Mbh_cen0*Msun*occ_cen0*wM)/Msun        # Msun/Mpc^3
    N_cen_dens = np.sum(n0*occ_cen0*wM)                         # /Mpc^3
    f_wander_cosmic = rho_wander/(rho_wander+rho_cen)
    n_per_cen       = N_wander_dens/N_cen_dens

    # robustness of the cosmic fraction to the cluster end (f_wander rises
    # steeply with M0, so check it is not an extrapolation artifact): the
    # fraction restricted to hosts below an M0 ceiling
    rho_w_M0 = np.sum(r["W"]*Mbh_sat*stall*occ*cellvol, axis=(1, 2))/Msun
    rho_c_M0 = n0*Mbh_cen0*occ_cen0*wM                          # per-M0 cell
    cw, cc = np.cumsum(rho_w_M0), np.cumsum(rho_c_M0)
    f_cum = cw/(cw+cc)

    # ---- provenance of wanderers (for a figure): dN/dz, dN/dlnMbh --------
    # cosmic comoving number density of wanderers, resolved in z and in
    # satellite BH mass
    w_sel  = r["W"]*stall*occ*cellvol
    dNdz   = np.sum(w_sel, axis=(0, 2))/_axis_logweights(1.+z)   # per dln(1+z)
    lgmbh  = np.log10(np.clip(Mbh_sat/Msun, 1., None))
    edges  = np.linspace(4., 10., 25)
    dNdlnMbh, _ = np.histogram(lgmbh.ravel(), bins=edges,
                               weights=w_sel.ravel())

    # ---- report ----------------------------------------------------------
    print("\n=== cosmic BH mass budget (host-HMF-weighted) ===")
    print(f"  rho_wander = {rho_wander:.3e} Msun/Mpc^3")
    print(f"  rho_cen    = {rho_cen:.3e} Msun/Mpc^3")
    print(f"  f_wander_cosmic (mass) = {f_wander_cosmic*100:.1f} %")
    print(f"    [Ricarte+2021 Romulus: ~10% of local BH mass wandering]")
    print(f"  wanderers per central BH (number) = {n_per_cen:.2f}")
    print("  f_wander_cosmic with an M0 ceiling (cluster-extrapolation test):")
    for lgm in (12.5, 13.0, 13.5, 14.0):
        print(f"    M0 < 1e{lgm:.1f}: f_wander = "
              f"{np.interp(lgm, lgM0, f_cum)*100:.1f} %")

    print("\n=== MW-mass host (M200 = 1e12 Msun) ===")
    print(f"  N_wander (all)          = {Nmw:.1f} per halo")
    print(f"  N_wander (M_BH > 1e6)   = {Nmw6:.1f} per halo")
    print(f"    [Tremmel+2018 Romulus25: ~12 within R_vir, ~5 within 10 kpc,"
          f" M_BH>1e6]")
    print(f"  M_cen(MW)               = {np.interp(np.log10(MW_M200),lgM0,Mbh_cen0):.2e} Msun")
    print(f"  f_wander(MW)            = {fmw*100:.1f} %")

    print("\n=== f_wander(M0) scaling ===")
    for lgm in (11.5, 12., 12.5, 13., 13.5, 14.):
        fw = np.interp(lgm, lgM0, f_wander)
        Nw = np.interp(lgm, lgM0, N_wander6)
        Mw = 10.**np.interp(lgm, lgM0, np.log10(np.clip(M_wander, 1., None)))
        print(f"  log10 M0={lgm:.1f}: f_wander={fw*100:5.1f}%  "
              f"N(>1e6)={Nw:7.1f}  M_wander={Mw:.2e} Msun")
    # crude power-law slope of M_wander(M0) over 1e12-1e14 (Ricarte: ~linear)
    slope = np.nan
    sel = (lgM0 > 12.) & (lgM0 < 14.) & (M_wander > 0.)
    if np.sum(sel) > 2:
        slope = np.polyfit(lgM0[sel], np.log10(M_wander[sel]), 1)[0]
        print(f"  d log M_wander / d log M0 (1e12-1e14) = {slope:.2f}")
    # Ricarte+2021 state that the NUMBER of wanderers scales roughly
    # linearly with halo mass, so the like-for-like comparison is the slope
    # of N_wander, not of M_wander. Quoting the mass slope against their
    # number statement compares two different quantities.
    slope_N = np.nan
    selN = (lgM0 > 12.) & (lgM0 < 14.) & (N_wander > 0.)
    if np.sum(selN) > 2:
        slope_N = np.polyfit(lgM0[selN], np.log10(N_wander[selN]), 1)[0]
        print(f"  d log N_wander / d log M0 (1e12-1e14) = {slope_N:.2f}  "
              f"[Ricarte+2021: number ~ linear in halo mass]")
    # f_wander at a fixed 1e13 Msun host, for both delays (the Fig. 7 panel
    # value the text quotes; distinct from the M0-integrated budgets)
    fw13    = float(np.interp(13., lgM0, f_wander))

    # galaxy-scale fraction (M0 < 1e13, the regime a 25-Mpc box resolves)
    f_wander_gal = np.interp(13., lgM0, f_cum)
    # halo mass where f_wander crosses 10% (the Ricarte value)
    fh = f_wander*100.
    cross = np.interp(10., fh[fh.argsort()], lgM0[fh.argsort()])
    f_wander_clus = np.interp(14., lgM0, f_wander)

    # BK08 comparison: the fixed-mass delay ALSO leaves a tail of satellites
    # unmerged by z=0 (t_gal > t0), so it too predicts a wandering population
    # -- smaller than the tidal one. Computed here so the paper can quote it.
    gb = gwb_calculator()
    gb.hmf_kind = "stvir"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gb.compute(kernel="yang", delay="bk08", growth="coev", sigma_dex=0.,
                   verbose=False)
    Mbh_b = np.broadcast_to(gb.res["Mbh2"], gb.res["W"].shape)
    tau_df = gb.tau_df_bk08(gb.res["Mz"][:, :, None],
                            gb.res["ma"].reshape(1, 1, -1),
                            gb.res["zdist"].reshape(1, -1, 1), eta=0.5)
    bk08_z0 = (gb.cosmic_time(gb.res["zdist"]).reshape(1, -1, 1)+tau_df) > gb.t0
    fsat_bk, fgal_bk, fcos_bk = _cosmic_budget(gb, bk08_z0, Mbh_b,
                                               gb.res["occ"])
    fsat_td = np.sum(r["W"]*stall*occ*cellvol)/np.sum(r["W"]*occ*cellvol)
    # per-host BK08 curve for the figure (diverges from tidal at galaxy scale,
    # converges at cluster scale)
    f_wander_bk, N_wander_bk = _per_host_fwander(gb, bk08_z0, Mbh_b,
                                                 gb.res["occ"])
    print("\n=== BK08 (fixed-mass) also predicts wandering, but smaller ===")
    print(f"  BK08 z=0 non-coalesced: f_sat={fsat_bk*100:.1f}% "
          f"f_gal={fgal_bk*100:.1f}% f_cosmic={fcos_bk*100:.1f}%")
    print(f"  tidal  permanent stall: f_sat={fsat_td*100:.1f}% "
          f"f_gal={f_wander_gal*100:.1f}% f_cosmic={f_wander_cosmic*100:.1f}%")

    # delay-model discrimination forecast (makes the paper's "sharpest
    # near-term discriminant" statement quantitative), reusing both
    # already-built populations
    disc = discrimination_forecast(g, stall, gb, bk08_z0)
    d6 = disc[MBH_CUT]     # Mthr = 1e6 curves + sweet spot for the paper
    d7 = disc[1.0e7]       # Mthr = 1e7 threshold-robustness cross-check

    # ---- why is a satellite non-merged? long-lived stall vs still in transit
    # z_sink = NaN only means "has not arrived BY z=0", which mixes the
    # mass-ratio-selected tidal stall (drag collapsed onto the stellar core)
    # with satellites accreted too recently to finish a normal few-Gyr infall.
    # Split by the sinking time still owed at z=0, t_rem >= t_H or not.
    #
    # BK08 must be put through the SAME test rather than argued about: it too
    # owes t_rem = tau_df - (time available since z_a) at z=0, and because
    # tau_df ~ xi^-1.3 diverges at small xi it has a t_rem >= t_H population
    # as well.  What actually separates the two models is the SHAPE of the
    # boundary in the (xi, z_a) plane, measured below as the logarithmic tilt
    # d ln xi_crit / d ln(1+z_a): the tidal criterion compares two clocks that
    # both scale with tau_dyn, so it is a nearly vertical wall in xi, whereas
    # BK08's tau_df and the available time both move with z_a.
    from tidal_df import remaining_sink_time
    t_rem = remaining_sink_time(g, g.sink, M0, z, ma, 1.)[:, :, :, 0]
    perm  = stall & (t_rem >= g.t0)
    trans = stall & (t_rem <  g.t0)
    Wo    = r["W"]*occ*cellvol
    f_perm, f_trans = (np.sum(Wo*perm)/np.sum(Wo),
                       np.sum(Wo*trans)/np.sum(Wo))
    xi_all = np.broadcast_to(ma.reshape(1, 1, -1)/r["Mz"][:, :, None],
                             Wo.shape)

    def _q90(w, mask, val):
        wq, xq = (w*mask).ravel(), np.broadcast_to(val, w.shape).ravel()
        o_ = np.argsort(xq)
        return np.interp(0.9, np.cumsum(wq[o_])/max(wq.sum(), 1.e-300), xq[o_])

    xi_perm90 = _q90(Wo, perm, xi_all)

    # same criterion applied to the fixed-mass baseline
    Wb_ = gb.res["W"]*gb.res["occ"]*gb._cell_volumes()
    xi_b = np.broadcast_to(gb.res["ma"].reshape(1, 1, -1)
                           /gb.res["Mz"][:, :, None], Wb_.shape)
    t_avail = gb.t0-gb.cosmic_time(gb.res["zdist"]).reshape(1, -1, 1)
    t_rem_b = np.clip(tau_df-t_avail, 0., None)
    perm_b  = bk08_z0 & (t_rem_b >= gb.t0)
    f_perm_bk = np.sum(Wb_*perm_b)/np.sum(Wb_)
    xi_perm90_bk = _q90(Wb_, perm_b, xi_b)

    # boundary shape at the M0 = 1e13 Msun slice shown in the paper's Fig. 2:
    # xi_crit(z_a) = largest mass ratio still owing more than a Hubble time
    def _tilt(mask, xiv):
        i0 = int(np.argmin(np.abs(np.log10(M0/Msun)-13.)))
        zz, xc = [], []
        for j in range(len(z)):
            if mask[i0, j].any():
                zz.append(z[j])
                xc.append(xiv[i0, j][mask[i0, j]].max())
        zz, xc = np.array(zz), np.array(xc)
        if len(zz) < 3:
            return np.nan, zz, xc
        return np.polyfit(np.log(1.+zz), np.log(xc), 1)[0], zz, xc

    tilt_t, zc_t, xic_t = _tilt(perm,   xi_all)
    tilt_b, zc_b, xic_b = _tilt(perm_b, xi_b)

    # the same fractions for ONE 1e13 Msun host, the slice drawn in Fig. 2
    f_perm13  = _per_host_frac(g,  perm,  13.)
    f_trans13 = _per_host_frac(g,  trans, 13.)
    f_perm13_bk = _per_host_frac(gb, perm_b, 13.)
    f_sat13_bk  = _per_host_frac(gb, bk08_z0, 13.)

    print("\n=== why non-merged? long-lived stall vs still in transit ===")
    print(f"  tidal, non-merged by z=0 (what the GWB sees) = "
          f"{(f_perm+f_trans)*100:.1f}%")
    print(f"    owes t_rem >= t_H (stalled) = {f_perm*100:.1f}%  "
          f"(90% below xi = {xi_perm90:.3f})")
    print(f"    owes t_rem <  t_H (transit) = {f_trans*100:.1f}%")
    print(f"  [at ONE 1e13 Msun host, the Fig. 2 slice: tidal "
          f"{(f_perm13+f_trans13)*100:.0f}% non-merged = {f_perm13*100:.0f}% "
          f"stalled + {f_trans13*100:.0f}% transit;  BK08 "
          f"{f_sat13_bk*100:.0f}% = {f_perm13_bk*100:.0f}% stalled]")
    print(f"  BK08, same criterion: stalled = {f_perm_bk*100:.1f}%  "
          f"(90% below xi = {xi_perm90_bk:.3f})")
    print("  -> BK08 DOES have a stalled population; the discriminant is the")
    print(f"     boundary shape: d ln xi_crit / d ln(1+z_a) = {tilt_t:+.2f} "
          f"(tidal, a wall) vs {tilt_b:+.2f} (BK08, swept)")

    out = os.path.join(OUTDIR, "wandering_bh.npz")
    np.savez_compressed(out,
                        M0_Msun=M0/Msun, N_wander_host=N_wander,
                        N_wander_host_1e6=N_wander6, M_wander_host=M_wander,
                        M_cen_host=Mbh_cen0, f_wander_host=f_wander,
                        f_cum=f_cum, f_wander_cosmic=f_wander_cosmic,
                        f_wander_gal=f_wander_gal, f_wander_clus=f_wander_clus,
                        cross_lgM0=cross, slope=slope,
                        n_wander_per_cen=n_per_cen,
                        fsat_bk08=fsat_bk, fgal_bk08=fgal_bk,
                        fcos_bk08=fcos_bk, slope_N=slope_N, fw13=fw13,
                        fw13_bk=float(np.interp(13., lgM0, f_wander_bk)),
                        f_perm13=f_perm13, f_trans13=f_trans13,
                        f_perm13_bk=f_perm13_bk, f_sat13_bk=f_sat13_bk,
                        ftrans_bk=fsat_bk-f_perm_bk,
                        f_wander_bk08=f_wander_bk, N_wander_bk08=N_wander_bk,
                        disc_lgM0=d6["lgM0"], disc_foff_t=d6["fo_t"],
                        disc_foff_b=d6["fo_b"], disc_Nsys=d6["Nsys"],
                        Ndisc=d6["Nsys_best"], lgM0_disc=d6["lgM0_best"],
                        foff_gal_t=d6["fo_t_best"], foff_gal_b=d6["fo_b_best"],
                        Ndisc_vol=d6["Nvol"], Ndisc_hi=d7["Nsys_best"],
                        f_stall_perm=f_perm, f_stall_trans=f_trans,
                        xi_perm90=xi_perm90,
                        f_stall_perm_bk=f_perm_bk, xi_perm90_bk=xi_perm90_bk,
                        tilt_tidal=tilt_t, tilt_bk08=tilt_b,
                        zc_bnd_t=zc_t, xic_bnd_t=xic_t,
                        zc_bnd_b=zc_b, xic_bnd_b=xic_b,
                        zdist=z, dNdz=dNdz,
                        lgmbh_edges=edges, dNdlnMbh=dNdlnMbh,
                        Nmw=Nmw, Nmw6=Nmw6, fmw=fmw)
    print(f"\nsaved: {out}")

    # ---- figure ----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9., 3.6))
    ax[0].loglog(M0/Msun, np.clip(f_wander, 1e-4, None)*100., "C0-")
    ax[0].axhspan(8., 12., color="C1", alpha=0.2,
                  label="Ricarte+2021 (~10%)")
    ax[0].set_xlabel(r"$M_{200c}$ [$M_\odot$]")
    ax[0].set_ylabel(r"$f_{\rm wander}$ (BH mass) [%]")
    ax[0].legend(fontsize=8)
    ax[1].loglog(M0/Msun, np.clip(N_wander, 1e-2, None), "C0-",
                 label="all")
    ax[1].loglog(M0/Msun, np.clip(N_wander6, 1e-2, None), "C0--",
                 label=r"$M_{\rm BH}>10^6\,M_\odot$")
    ax[1].plot([MW_M200], [12.], "C3o", label="Tremmel+2018 ($<R_{\\rm vir}$)")
    ax[1].plot([MW_M200], [5.], "C3s", label="Tremmel+2018 ($<10$ kpc)")
    ax[1].set_xlabel(r"$M_{200c}$ [$M_\odot$]")
    ax[1].set_ylabel(r"$N_{\rm wander}$ per halo")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "wandering_bh.png"), dpi=150)
    print(f"saved: {os.path.join(OUTDIR, 'wandering_bh.png')}")


if __name__ == "__main__":
    main()
