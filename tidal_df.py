"""
tidal_df.py -- SASHIMI-native merger delay: tidal stripping coupled to
dynamical-friction sinking.

Delay model of the merger-tree-free GWB framework: instead of the
Boylan-Kolchin et al. (2008) fixed-mass fitting formula, integrate the
satellite orbit under Chandrasekhar dynamical friction while the satellite
mass follows SASHIMI's simulation-calibrated tidal-stripping law
(Hiroshima, Ando & Ishiyama 2018),

    dm/dt = -A(z) (m/tau_dyn) (m/M_host)^zeta(z),

the same law that defines the evolved subhalo population in sashimi_c
(TidalStrippingSolver.msolve). The sinking body keeps its stellar core
(m_eff = m_DM + m_star), so when stripping outpaces sinking the drag
collapses onto that core and the orbital decay all but halts -- a physical
origin for unmerged (wandering) BHs. The drag never vanishes, so this is a
statement about timescales: see remaining_sink_time. BK08 also leaves a
low-xi tail owing more than a Hubble time; the two models differ in WHICH
satellites stall (a xi threshold here, a xi-z_a boundary there), not in
whether any do.

For a singular-isothermal host the orbit equation r dr/dt = -0.428 lnLambda
G m_eff / V_c has an r-independent right-hand side in u = r^2, so the whole
(M0, z_acc, m_a) grid reduces to one vectorized march in redshift -- no
per-subhalo ODE solves, keeping the tree-free speed.

Units follow the sashimi multiplicative convention (Mpc = s = Msun = 1).
"""

import numpy as np


def _host_tables(g, M0, z):
    """Host Mvir, rvir, Vvir on a (N_M0, Nstep) grid."""
    M200 = g.Mzzi(M0.reshape(-1,1),z.reshape(1,-1),0.)
    Mv   = g.Mvir_from_M200_fit(M200,z.reshape(1,-1))
    Oz   = g.OmegaM*(1.+z)**3/g.g(z)
    rv   = (3.*Mv/(4.*np.pi*g.rhocrit0*g.g(z)*g.Delc(Oz-1.)))**(1./3.)
    Vv   = np.sqrt(g.G*Mv/rv)
    return Mv, rv, Vv


def _strip_coeffs(g, Mvir_h, z):
    """A(z), zeta(z), tau_dyn(z) of the sashimi stripping law (per host)."""
    lgM  = np.log10(Mvir_h/g.Msun)
    A    = 10.**((-0.0003*lgM+0.02)*z+(0.011*lgM-0.354))
    zeta = (0.00012*lgM-0.0033)*z+(-0.0011*lgM+0.026)
    Oz   = g.OmegaM*(1.+z)**3/g.g(z)
    tdyn = 1.628/g.h*(g.Delc(Oz-1.)/178.)**-0.5/(g.Hubble(z)/g.H0)*1.e9*g.yr
    return A, zeta, tdyn


def eta_quadrature(n_eta):
    """
    Circularity nodes/weights: Gauss-Legendre on (0,1) against the infall
    distribution of Zentner et al. (2005, astro-ph/0411586, eq. 5),
    P(eta) ~ eta^1.22 (1-eta)^1.22 (symmetric beta, mean 0.5).
    n_eta=1 collapses to the single mean orbit eta=0.5.
    """
    if n_eta==1:
        return np.array([0.5]), np.array([1.])
    x, w  = np.polynomial.legendre.leggauss(n_eta)
    eta   = 0.5*(x+1.)
    wgt   = 0.5*w*eta**1.22*(1.-eta)**1.22
    return eta, wgt/np.sum(wgt)


def compute_zsink(g, M0, zdist, ma, f_merge=0.05, A_orb=1., n_step=500,
                  z_end=1.e-3, include_mstar=True, rigid=False,
                  n_eta=1, kappa_sink=1.9, kappa_strip=3.0):
    """
    March in redshift from max(zdist) to z_end, integrating for every grid
    cell (M0, z_acc, m_a) x orbit circularity eta:
      m(z):  sashimi tidal-stripping law (skipped if rigid=True), and
      u(z)=r^2: Chandrasekhar sinking du/dz = 0.856 lnL G m_eff/(Vc H (1+z)).
    A satellite is 'sunk' (galaxy merger) when r < f_merge * rvir_host(z).

    Orbit dependence (n_eta>1): both clocks are scaled per circularity node,
      sinking rate   x exp(kappa_sink *(0.5-eta))   [BK08: tau ~ exp(1.9 eta)]
      stripping rate x exp(kappa_strip*(0.5-eta)),  renormalized so that the
      P(eta)-average equals 1 -- radial orbits sink faster AND strip faster,
      while the population-mean stripping stays at SASHIMI's calibration.
    kappa_strip ~ 2-4 (central 3) is implied by the eta-dependence of bound
    fractions in DASH (Ogiya et al. 2019, arXiv:1901.08601, fig. 7a) and
    Penarrubia et al. (2010, arXiv:1002.3376, fig. 3).

    Returns dict with:
      z_sink : (N_M0, Nz, N_ma, n_eta), NaN = stalled (never sinks by z_end)
      m_frac : bound DM mass fraction m/m_acc at z_end
      eta, w_eta : circularity nodes and weights
    """
    N_M0, Nz, N_ma = len(M0), len(zdist), len(ma)
    if z_end>=zdist.min():
        raise ValueError("z_end must be below min(zdist)")

    eta, w_eta = eta_quadrature(n_eta)
    s_sink  = np.exp(kappa_sink*(0.5-eta)).reshape(1,1,1,-1)
    s_strip = np.exp(kappa_strip*(0.5-eta))
    s_strip = (s_strip/np.sum(w_eta*s_strip)).reshape(1,1,1,-1)
    if n_eta==1:
        s_sink  = np.ones((1,1,1,1))
        s_strip = np.ones((1,1,1,1))

    # march grid (descending z), aligned so every z_acc lies on it
    lz_marchable = np.linspace(np.log(1.+zdist.max()),np.log(1.+z_end),n_step)
    lz    = np.sort(np.unique(np.concatenate([lz_marchable,np.log(1.+zdist)])))[::-1]
    zgrid = np.exp(lz)-1.
    # snap to the exact z_acc values: the exp(log(1+z))-1 roundtrip shifts
    # grid entries by ~1e-16, which made searchsorted activate every row one
    # step late (each cell then missed one full stripping step, an O(h) error)
    jact  = np.array([int(np.argmin(np.abs(zgrid-za))) for za in zdist])
    zgrid[jact] = zdist
    zmid  = 0.5*(zgrid[:-1]+zgrid[1:])

    Mv_h, rv_h, Vv_h = _host_tables(g,M0,zgrid)          # (N_M0, Nstep)
    A_z, zeta_z, tdyn_z = _strip_coeffs(g,Mv_h,zgrid)
    Mv_m, rv_m, Vv_m = _host_tables(g,M0,zmid)           # midpoint tables
    A_m, zeta_m, tdyn_m = _strip_coeffs(g,Mv_m,zmid)     # (true RK2 needs
                                                         #  coeffs at zmid)

    # satellite properties at accretion (independent of M0)
    mvir_a = g.Mvir_from_M200_fit(ma.reshape(1,-1),zdist.reshape(-1,1))  # (Nz,N_ma)
    ms_sat = g.mstar_moster13(ma.reshape(1,-1),zdist.reshape(-1,1)) if include_mstar \
             else np.zeros((Nz,N_ma))
    mvir_a4 = mvir_a.reshape(1,Nz,N_ma,1)
    ms_sat4 = ms_sat.reshape(1,Nz,N_ma,1)

    shape  = (N_M0,Nz,N_ma,n_eta)
    m      = np.zeros(shape)
    u      = np.full(shape,np.inf)      # inf = not yet accreted
    z_sink = np.full(shape,np.nan)
    active = np.zeros(shape,dtype=bool)
    diff_p = np.full(shape,np.inf)

    def h4(x, k):                        # host (N_M0,) at step k -> 4-axis
        return x[:,k].reshape(-1,1,1,1)

    for k in range(len(zgrid)-1):
        zk, zn = zgrid[k], zgrid[k+1]
        dz     = zn-zk                                   # negative
        newly  = np.where(jact==k)[0]
        for j in newly:
            m[:,j,:,:]      = mvir_a[j].reshape(1,-1,1)
            u[:,j,:,:]      = (rv_h[:,k]**2).reshape(-1,1,1)
            active[:,j,:,:] = True
            diff_p[:,j,:,:] = np.inf

        if not active.any():
            continue

        # --- stripping step (RK2 midpoint; coefficients re-evaluated at
        #     zmid so the scheme is genuinely second order) -----------------
        zm = zmid[k]
        if not rigid:
            # (m/Mv)^zeta is clipped at 1 for the unphysical ma>Mhost corner
            # of the fixed ma grid (msolve itself has no clip; effect on A_yr
            # verified negligible, <1e-7 relative)
            def rhs(mm, Ac, zc, td, Mv, zz):
                return s_strip*Ac*(mm/td)*np.clip(mm/Mv,None,1.)**zc \
                         /(g.Hubble(zz)*(1.+zz))
            k1   = rhs(m,h4(A_z,k),h4(zeta_z,k),tdyn_z[k],h4(Mv_h,k),zk)
            mmid = np.clip(m+0.5*dz*k1,0.,None)
            k2   = rhs(mmid,h4(A_m,k),h4(zeta_m,k),tdyn_m[k],h4(Mv_m,k),zm)
            m    = np.where(active,np.clip(m+dz*k2,0.,None),m)
        else:
            mmid = np.broadcast_to(mvir_a4,shape)

        # --- sinking step (midpoint; RHS independent of u) ------------------
        m_eff = mmid+ms_sat4
        Mv    = h4(Mv_m,k)
        lnL   = np.log(1.+np.clip(Mv/m_eff,1.,None))
        du    = 0.856*A_orb*s_sink*lnL*g.G*m_eff/(h4(Vv_m,k)
                                                  *g.Hubble(zm)*(1.+zm))*dz
        u     = np.where(active,np.clip(u+du,0.,None),u)

        # --- crossing detection ---------------------------------------------
        diff  = u-(f_merge*h4(rv_h,k+1))**2
        cross = active&(diff<=0.)&(diff_p>0.)&np.isnan(z_sink)
        if cross.any():
            # first-step sinkers have diff_p = inf; place them at zn instead
            # of letting inf/inf produce NaN (permanently mislabeling them
            # as stalled)
            finite_p = np.isfinite(diff_p)
            frac  = np.where(cross&finite_p,
                             diff_p/np.maximum(diff_p-diff,1.e-300),1.)
            frac  = np.where(cross,frac,0.)
            z_x   = zk+np.clip(frac,0.,1.)*(zn-zk)
            z_sink= np.where(cross,z_x,z_sink)
        diff_p = np.where(active,diff,diff_p)

    m_frac = m/np.clip(mvir_a4,1.e-300,None)
    # u = r^2 at the end of the march (z_end). For cells that never crossed
    # the merge threshold (z_sink = NaN) this is the orbital radius they are
    # left with at z=0, which -- with the surviving m_eff -- gives the
    # REMAINING sinking time and so separates the two distinct reasons a cell
    # can be non-merged: the drag has collapsed (true tidal stall), or the
    # satellite was accreted too recently to finish (time-limited).
    # Purely additive; existing keys and behavior are unchanged.
    return dict(z_sink=z_sink,m_frac=m_frac,u=u,zgrid=zgrid,eta=eta,
                w_eta=w_eta)


def remaining_sink_time(g, sink, M0, zdist, ma, A_orb, f_merge=0.05):
    """Sinking time still owed at z=0, for cells that have not arrived.

    A cell with z_sink = NaN has merely failed to reach the centre BY z=0.
    That happens for two physically distinct reasons, which the NaN flag
    alone cannot separate:

      (a) the drag has collapsed -- stripping has removed the dark matter,
          m_eff has floored on the stellar core, and the orbit is frozen;
          the satellite would still not arrive given many more Hubble times.
          This is the TRUE, mass-ratio-selected tidal stall.
      (b) the satellite was accreted so recently that a perfectly normal
          few-Gyr infall simply has not finished yet.  This is TIME-LIMITED
          and happens in ANY delay model (BK08 included); it is not a stall.

    Since the sinking equation linearizes in u = r^2 with a right-hand side
    independent of u, du/dt = -K m_eff with K = 0.856 A_orb lnLambda G / V_c,
    the time still owed at z=0 is exactly

        t_rem = [u(z=0) - (f_merge r_vir)^2] / (K m_eff) .

    t_rem >= t_H  ->  (a) true tidal stall;  t_rem < t_H  ->  (b) in transit.

    Returns t_rem with the shape of sink['z_sink'] (n_eta axis kept).
    """
    zend = np.array([1.e-3])
    Mv0, rv0, Vc0 = _host_tables(g, M0, zend)          # (N_M0, 1)
    Mv0 = Mv0[:, 0].reshape(-1, 1, 1, 1)
    rv0 = rv0[:, 0].reshape(-1, 1, 1, 1)
    Vc0 = Vc0[:, 0].reshape(-1, 1, 1, 1)

    ma3 = ma.reshape(1, 1, -1, 1)
    z3  = zdist.reshape(1, -1, 1, 1)
    mvir_a = g.Mvir_from_M200_fit(ma3, z3)
    m_star = g.mstar_moster13(ma3, z3)
    m_eff  = sink["m_frac"]*mvir_a + m_star            # surviving DM + stars

    lnL = np.log(1.+np.clip(Mv0/np.clip(m_eff, 1.e-300, None), 1., None))
    K   = 0.856*A_orb*lnL*g.G/Vc0
    with np.errstate(divide="ignore", invalid="ignore"):
        t_rem = (sink["u"]-(f_merge*rv0)**2)/np.clip(K*m_eff, 1.e-300, None)
    return np.clip(np.where(np.isfinite(t_rem), t_rem, np.inf), 0., None)
