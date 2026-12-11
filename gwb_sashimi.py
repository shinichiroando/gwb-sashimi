"""
gwb_sashimi.py -- core GWB calculator

SMBH binary gravitational-wave background (GWB) computed with the SASHIMI
machinery, WITHOUT Monte Carlo merger trees.

Idea: the EPS subhalo accretion-rate distribution of Yang et al. (2011)
implemented in sashimi_c.subhalo_properties.Na_calc is a *continuous*
distribution function d2N/(dln ma dln(1+z_acc)) per host. Combining it with
a halo mass function gives the comoving halo-halo merger rate density as a
deterministic integral (resolution-free, no tree shot noise). Painting
galaxies (SHMH relation) and black holes (M_BH-M_bulge) onto both halos,
and delaying each merger by dynamical friction + hardening, yields the
SMBH-SMBH merger rate density and hence h_c(f) via Phinney (2001).

All physical quantities follow the sashimi multiplicative-unit convention
(Mpc = s = Msun = 1); numbers are read out by dividing by a unit.
"""

import os
import sys
import warnings

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy import integrate
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sashimi_c import subhalo_properties


class gwb_calculator(subhalo_properties):
    """SMBH-binary GWB from EPS accretion rates (no merger trees)."""

    def __init__(self):
        subhalo_properties.__init__(self)
        self.Gyr = 1.e9*self.yr
        self._setup_cosmic_time()

    # ----- cosmic time ---------------------------------------------------

    def _setup_cosmic_time(self):
        zg   = np.logspace(-4.,3.,1024)
        zg   = np.concatenate(([0.],zg))
        lnzp = np.log(1.+zg)
        # t(z) = int_z^infty dln(1+z')/H(z'); add matter-dominated tail above z=1000
        integrand = 1./self.Hubble(zg)
        tail  = 2./(3.*self.Hubble(zg[-1]))
        tback = cumulative_trapezoid(integrand,lnzp,initial=0.)
        t     = tback[-1]+tail-tback
        self.t0      = t[0]
        self._t_of_z = interp1d(zg,t)
        self._z_of_t = interp1d(t[::-1],zg[::-1],bounds_error=False,
                                fill_value=(zg[-1],0.))

    def cosmic_time(self, z):
        return self._t_of_z(z)

    def z_of_t(self, t):
        return self._z_of_t(t)

    # ----- halo mass function (Sheth-Tormen) ------------------------------

    # Tinker+08 Table 2 (z=0), Delta relative to MEAN density (systematic use)
    _TK_DELTA = np.array([200.,300.,400.,600.,800.,1200.,1600.,2400.,3200.])
    _TK_A = np.array([0.186,0.200,0.212,0.218,0.248,0.255,0.260,0.260,0.260])
    _TK_a = np.array([1.47,1.52,1.56,1.61,1.87,2.13,2.30,2.53,2.66])
    _TK_b = np.array([2.57,2.25,2.05,1.87,1.59,1.51,1.46,1.44,1.41])
    _TK_c = np.array([1.19,1.27,1.34,1.45,1.58,1.80,1.97,2.24,2.44])

    def hmf_dndlnM(self, M, z):
        """Comoving dn/dlnM. self.hmf_kind selects the mass function AND its
        halo mass definition (default 'st' = Sheth-Tormen applied literally at
        the pipeline's M200c, unchanged). Consistent variants ('stvir',
        'sia21', 'tinker08', 'st180m', 'st200m') express the abundance for the
        SAME M200c halos, converting M200c to the fit's native spherical
        overdensity with the Correa+15 concentration and an exact NFW profile
        and carrying the Jacobian d ln M_def / d ln M200c (see hmf_scan.py)."""
        kind = getattr(self, "hmf_kind", "st")
        if kind == "st":
            A_ST, a_ST, p_ST = 0.3222, 0.707, 0.3
            sig  = self.sigmaMz(M,0.)
            nu   = self.deltac_func(z)/sig
            fnu  = A_ST*np.sqrt(2.*a_ST/np.pi)*nu*(1.+(a_ST*nu**2)**(-p_ST)) \
                       *np.exp(-a_ST*nu**2/2.)
            rhom = self.OmegaM*self.rhocrit0
            dlnsig_dlnM = M/(2.*sig**2)*self.dsdm(M,0.)
            return rhom/M*fnu*np.abs(dlnsig_dlnM)
        z = np.asarray(z, dtype=float)
        if kind == "stvir":      # ST at native Bryan-Norman virial (rel crit)
            Md, jac = self.MDelta_and_jac(M, z, self.Delc_bn(z), "crit")
            return self._dn_dlnM_from(Md, z, self._f_st, jac)
        if kind == "st180m":     # EdS-limit bracket
            Md, jac = self.MDelta_and_jac(M, z, 180., "mean")
            return self._dn_dlnM_from(Md, z, self._f_st, jac)
        if kind == "st200m":     # EdS-limit bracket
            Md, jac = self.MDelta_and_jac(M, z, 200., "mean")
            return self._dn_dlnM_from(Md, z, self._f_st, jac)
        if kind == "sia21":      # Shirasaki+21 at Bryan-Norman virial (rel crit)
            Md, jac = self.MDelta_and_jac(M, z, self.Delc_bn(z), "crit")
            return self._dn_dlnM_from(Md, z, lambda s: self._f_sia(s, z), jac)
        if kind == "tinker08":   # Delta = 200/Om(z) IS M200c; no conversion
            Dm = 200./self.Om_z(z)
            return self._dn_dlnM_from(M, z, lambda s: self._f_tinker(s, z, Dm),
                                      1.)
        raise ValueError(f"unknown hmf_kind: {kind}")

    # ---- spherical-overdensity mass conversion + alternative multiplicities
    def Om_z(self, z):
        return self.OmegaM*(1.+z)**3/self.g(z)

    def Delc_bn(self, z):
        """Bryan-Norman (1998) virial overdensity relative to CRITICAL."""
        x = self.Om_z(z)-1.
        return 18.*np.pi**2+82.*x-39.*x**2

    @staticmethod
    def _fnfw(x):
        return np.log(1.+x)-x/(1.+x)

    def _MDelta_over_M200(self, M200, z, Dc):
        """M_Delta/M200c for target overdensity Dc rel CRITICAL (exact NFW,
        Correa+15 concentration)."""
        c  = self.conc200(M200, z)
        fc = self._fnfw(c)
        rhs = (Dc/200.)*fc/c**3
        rhs = np.broadcast_to(rhs, np.broadcast(M200, z, Dc).shape).astype(float)
        ylo = np.full(rhs.shape, 1.e-3)
        yhi = np.full(rhs.shape, 500.)
        for _ in range(90):                       # vectorized bisection
            ym = 0.5*(ylo+yhi)
            small = self._fnfw(ym)/ym**3 > rhs    # f/y^3 decreasing in y
            ylo = np.where(small, ym, ylo)
            yhi = np.where(small, yhi, ym)
        return self._fnfw(0.5*(ylo+yhi))/fc

    def MDelta_and_jac(self, M200, z, Delta, ref):
        """(M_Delta, d ln M_Delta / d ln M200c). ref in {'crit','mean'}."""
        Dc = Delta if ref == "crit" else Delta*self.Om_z(z)
        r0 = self._MDelta_over_M200(M200, z, Dc)
        eps = 1.e-3
        rp = self._MDelta_over_M200(M200*np.exp(eps), z, Dc)
        rm = self._MDelta_over_M200(M200*np.exp(-eps), z, Dc)
        return M200*r0, 1.+(np.log(rp)-np.log(rm))/(2.*eps)

    def _dn_dlnM_from(self, Mdef, z, f_of_sigma, jac):
        """dn/dln M200c from a multiplicity f(sigma) evaluated at Mdef."""
        sig0 = self.sigmaMz(Mdef, 0.)
        dlnsig_dlnM = Mdef/(2.*sig0**2)*self.dsdm(Mdef, 0.)
        rhom = self.OmegaM*self.rhocrit0
        return rhom/Mdef*f_of_sigma(self.sigmaMz(Mdef, z)) \
            * np.abs(dlnsig_dlnM)*jac

    def _f_st(self, sig):
        """Sheth-Tormen multiplicity with sashimi's delta_c=1.686."""
        A, a, p = 0.3222, 0.707, 0.3
        nu = 1.686/sig
        return A*np.sqrt(2.*a/np.pi)*nu*(1.+(a*nu**2)**-p)*np.exp(-a*nu**2/2.)

    def _f_tinker(self, sig, z, Delta_mean):
        lgD = np.log10(Delta_mean)
        A0 = np.interp(lgD, np.log10(self._TK_DELTA), self._TK_A)
        a0 = np.interp(lgD, np.log10(self._TK_DELTA), self._TK_a)
        b0 = np.interp(lgD, np.log10(self._TK_DELTA), self._TK_b)
        c0 = np.interp(lgD, np.log10(self._TK_DELTA), self._TK_c)
        zc = np.minimum(z, 2.5)                    # freeze evolution above z=2.5
        alpha = 10.**(-(0.75/np.log10(Delta_mean/75.))**1.2)
        A = A0*(1.+zc)**-0.14
        a = a0*(1.+zc)**-0.06
        b = b0*(1.+zc)**-alpha
        return A*((sig/b)**-a+1.)*np.exp(-c0/sig**2)

    def _f_sia(self, sig, z):
        """Shirasaki+21 eq. (4) with eqs. (5)-(6), (17)-(20)."""
        DELC0 = 3.*(12.*np.pi)**(2./3.)/20.       # Kitayama-Suto normalization
        delcz = DELC0*(1.+0.123*np.log10(self.Om_z(z)))
        A = 0.325-0.017*z
        corr = np.where(z <= 0., 1.,
                        1./(1.-0.015*(np.maximum(z, 1e-30)/1.5)**0.01))
        a = 0.940*(1.+z)**-0.02*(1.686/delcz)**2*corr
        p = 0.692
        q = 1.611*(1.+z)**0.12
        nu = np.sqrt(a)*delcz/sig
        return A*np.sqrt(2./np.pi)*np.exp(-nu**2/2.)*(1.+nu**(-2.*p))*nu**q

    # ----- galaxy-halo-BH connection --------------------------------------

    def mstar_moster13(self, M, z):
        """Moster et al. (2013) stellar-mass--halo-mass relation."""
        zfac  = z/(1.+z)
        M1    = 10.**(11.590+1.195*zfac)*self.Msun
        N     = 0.0351-0.0247*zfac
        beta  = 1.376-0.826*zfac
        gamma = 0.608+0.329*zfac
        x     = M/M1
        return 2.*N*M/(x**-beta+x**gamma)

    def mbh_of_mstar(self, mstar):
        """Kormendy & Ho (2013) eq. (10), with M_bulge ~ M_* (massive-end proxy).

        The (normalization, slope) default to KH13.  Alternative local
        calibrations (e.g. McConnell & Ma 2013, Marconi & Hunt 2003) can be
        swapped in for the relation-choice systematic by setting the
        attributes mbh_norm [Msun at M_bulge = 1e11 Msun] and mbh_slope
        before compute() (see mcmc_model.build_cache)."""
        norm  = getattr(self, "mbh_norm", 0.49e9)
        slope = getattr(self, "mbh_slope", 1.16)
        return norm*self.Msun*(mstar/(1.e11*self.Msun))**slope

    # ----- alternative merger kernel ----------------------------------------

    def fm10_rate(self, M, xi, z):
        """Fakhouri, Ma & Boylan-Kolchin (2010) eq. (1): dN/(dxi dz) per halo."""
        A, xit = 0.0104, 9.72e-3
        return A*(M/(1.2e12*self.Msun))**0.133*xi**-1.995 \
                 *np.exp((xi/xit)**0.263)*(1.+z)**0.0993

    def lc_rate(self, M, ma, z):
        """RAW Lacey & Cole (1993, MNRAS 262, 627) EPS merger-rate kernel,
        their eq. (2.18) -- with NO N-body renormalization (unlike
        Na_calc/Yang et al. 2011 Model III, which recalibrates the same
        EPS excursion-set machinery against N-body merger trees). This is
        the kernel used by Ellis et al. (2023, A&A 676, A38,
        arXiv:2301.13854; 2024, PRD 109, L021302, arXiv:2306.17021) for
        their tree-free GWB calculation; kernel='lc' in compute() lets us
        quantify what the Yang+11 N-body calibration buys relative to
        that approach.

        LC93 eq. (2.18) [verified against the original paper, MNRAS 262,
        627, p. 632-633] gives the transition rate for a halo of mass M1,
        existing at cosmic time t, to merge with a companion of mass
        DeltaM and become part of a system of mass M2 = M1+DeltaM, at
        that same epoch t:

          d^2p/(dlnDeltaM dt) (M1->M2|t)
            = sqrt(2/pi) (1/t) |dln delta_c/dln t| (DeltaM/M2)
              x |dln sigma2/dln M2| (delta_c(t)/sigma2)
              x (1-sigma2^2/sigma1^2)^(-3/2)
              x exp[-delta_c(t)^2/2 (1/sigma2^2-1/sigma1^2)]

        with sigma1=sigma(M1), sigma2=sigma(M2) (both at z=0, i.e. self.s_func
        -- LC93/EPS factorizes all z-dependence into delta_c(t)=1.686/D(t))
        and M1 the SMALLER, tracked halo (i.e. the same "host at the
        accretion epoch" role that M(z_acc)=Mzzi(M0,z_acc,0) plays for
        kernel='yang'/'fm10' in compute(); DeltaM=ma is the companion being
        accreted, mirroring fm10_rate's convention exactly).

        Using (1/t)|dln delta_c/dln t| = |d delta_c/dt|/delta_c(t) and
        |dln sigma2/dln M2|/sigma2 = M2 |dS2/dM2|/(2 S2^1.5) (S=sigma^2),
        the M2 and delta_c(t) factors cancel between the first and third
        terms above, giving the algebraically-equivalent, numerically
        simpler form actually evaluated below (checked twice by hand):

          d^2p/(dlnDeltaM dt) = (2 pi)^(-1/2) |d delta_c/dt| DeltaM
              |dS2/dM2| S2^(-3/2) (1-S2/S1)^(-3/2)
              x exp[-delta_c(t)^2/2 (1/S2-1/S1)]

        Dimensional check: d delta_c/dt ~ [1/time]; DeltaM*|dS2/dM2| ~
        [mass]*[1/mass] = dimensionless (dsdm returns d(sigma^2)/dM);
        S1, S2, delta_c dimensionless. So the RHS ~ [1/time], as it must
        for a dt^-1 rate -- reproduces the known LC93 divergence
        d^2p/dlnDeltaM/dt ~ DeltaM^-1/2 for DeltaM<<M1 (their Section 2.3,
        just below eq. 2.18: "mergers with very small haloes dominate
        numerically").

        d delta_c/dt is obtained via the chain rule delta_c(z)=1.686/D(z):
          d delta_c/dz = -delta_c(z)*dDdz(z)/D(z)
          dz/dt        = -(1+z) H(z)
          => d delta_c/dt = delta_c(z) * [dDdz(z)/D(z)] * (1+z) * H(z)
        (self.dDdz(z)<0 since D grows with cosmic time, so d delta_c/dt<0,
        as delta_c decreases with time -- verified numerically below).

        Finally, this module's convention (Na_calc, fm10_rate) is
        d^2N/(dln ma dln(1+z)) PER HOST, i.e. per unit REDSHIFT not per
        unit cosmic time. Converting via dz/dt=-(1+z)H(z) and
        dln(1+z)=dz/(1+z), the two factors of (1+z) cancel, leaving a
        division by H(z) (itself ~[1/time], so the ratio is dimensionless,
        as required):

          Na_lc(ma; M=M(z), z) = [d^2p/(dlnDeltaM dt)] / H(z)

        Returns d2N/(dln ma dln(1+z)) per host of mass M at redshift z,
        accreting a companion of mass ma -- the SAME convention as the
        kernel='yang' (Na_calc) and kernel='fm10' branches of compute().
        No truncation is applied here; compute() imposes ma<=M (xi<=1) to
        count each merging pair once, exactly as it does for kernel='fm10'.
        """
        M1, M2 = M, M+ma
        S1, S2 = self.s_func(M1), self.s_func(M2)
        dS2dM2 = self.dsdm(M2,0.)
        delc   = self.deltac_func(z)
        ddelc_dt = delc*self.dDdz(z)/self.growthD(z)*(1.+z)*self.Hubble(z)
        rate_dt  = (1./np.sqrt(2.*np.pi))*np.abs(ddelc_dt)*ma*np.abs(dS2dM2) \
                   *S2**-1.5*(1.-S2/S1)**-1.5 \
                   *np.exp(-delc**2/2.*(1./S2-1./S1))
        return rate_dt/self.Hubble(z)

    # ----- merger delay ----------------------------------------------------

    def tau_df_bk08(self, Mhost, msat, z, eta=0.5):
        """Boylan-Kolchin et al. (2008) dynamical-friction merger time."""
        rvir = (3.*Mhost/(4.*np.pi*200.*self.rhocrit(z)))**(1./3.)
        tdyn = np.sqrt(rvir**3/(self.G*Mhost))
        xi   = Mhost/msat
        return 0.216*tdyn*xi**1.3/np.log(1.+xi)*np.exp(1.9*eta)

    # ----- chirp mass with scatter -----------------------------------------

    def chirp53_scattered(self, m1, m2, sigma_dex, N_gh=5):
        """<Mc^{5/3}> averaged over lognormal scatter in both BH masses."""
        if sigma_dex<=0.:
            return m1*m2/(m1+m2)**(1./3.)
        xx,ww = hermgauss(N_gh)
        fac   = 10.**(np.sqrt(2.)*sigma_dex*xx)
        wn    = ww/np.sqrt(np.pi)
        out   = 0.
        for i in range(N_gh):
            for j in range(N_gh):
                m1s  = m1*fac[i]
                m2s  = m2*fac[j]
                out += wn[i]*wn[j]*m1s*m2s/(m1s+m2s)**(1./3.)
        return out

    # ----- main computation --------------------------------------------------

    def compute(self, logM0min=11., logM0max=15.7, N_M0=36,
                zmin=0.02, zmax=6., Nz=48,
                logmamin=10., logmamax=15.5, N_ma=64,
                tau_hard=None, sigma_dex=0.33, eta_circ=0.5,
                N_hermNa=20, mstar_min=None, kernel='yang',
                delay='bk08', growth='frozen', tidal_kwargs=None,
                verbose=True):
        """
        Build the comoving SMBH-merger distribution on a (M0, z_acc, ma) grid
        and return everything needed for h_c(f).

        tau_hard:  post-galaxy-merger binary hardening time (default 0.5 Gyr).
        sigma_dex: lognormal scatter of each M_BH given the halo (KH13 0.29 dex
                   (+) SHMH ~0.15 dex).
        kernel:    'yang' = sashimi Na_calc (EPS, Yang et al. 2011 Model III;
                   truncated at m_a = M0/2), 'fm10' = Fakhouri-Ma-Boylan-Kolchin
                   2010 N-body fit (extends to xi=1), 'lc' = RAW Lacey & Cole
                   (1993) EPS merger rate (no N-body renormalization, unlike
                   'yang'; the kernel used by Ellis et al. 2023/2024;
                   truncated at xi<=1, like 'fm10', to count each pair once).
        delay:     'bk08'  = Boylan-Kolchin et al. (2008) fixed-mass formula;
                   'tidal' = sashimi tidal stripping coupled to Chandrasekhar
                   sinking (tidal_df.compute_zsink); satellites stripped
                   faster than they sink stall and never merge.
        growth:    'frozen' (this method's default) or 'coev' (the pipeline
                   FIDUCIAL, set explicitly by mcmc_model.build_cache).
                   'frozen' = both BH masses fixed at their infall (z_acc)
                   value, i.e. no accretion growth between infall and merger
                   (a conservative lower bound on A_yr).
                   'coev' = the PRIMARY (host) BH is regrown along its main
                   branch to the GALAXY-MERGER epoch z_gal (the redshift at
                   t_gal, BEFORE the binary-hardening time tau_hard): M_host
                   (z_gal) via Mzzi, then Moster+13 m*(M_host,z_gal) and KH13
                   M_BH(m*). Growing only to z_gal -- not to the coalescence
                   epoch z_m = t_gal+tau_hard -- keeps the coev primary mass
                   independent of tau_hard so the fast evaluators can cache it;
                   the host is held fixed once the bound binary forms. The
                   SECONDARY (satellite) BH stays frozen at infall, because
                   once it falls in its halo/galaxy is quenched and tidally
                   processed, so its central BH is not expected to keep
                   accreting the way the surviving host nucleus does. Works
                   with delay='bk08' and 'tidal' (the tidal branch regrows the
                   host per orbit-circularity node and folds the chirp mass
                   into the z_sink circularity average).
        tidal_kwargs: dict passed to compute_zsink (f_merge, ...).
        """
        if tau_hard is None:
            tau_hard = 0.5*self.Gyr
        if mstar_min is None:
            mstar_min = 1.e8*self.Msun
        if growth not in ('frozen','coev'):
            raise ValueError(f"unknown growth model: {growth}")

        M0    = np.logspace(logM0min,logM0max,N_M0)*self.Msun
        zdist = np.exp(np.linspace(np.log(1.+zmin),np.log(1.+zmax),Nz))-1.
        ma    = np.logspace(logmamin,logmamax,N_ma)*self.Msun

        # host mass along the main branch
        Mz = self.Mzzi(M0.reshape(-1,1),zdist.reshape(1,-1),0.)   # (N_M0,Nz)

        # merger kernel d2N/(dln ma dln(1+z_acc)) per host, no trees
        if kernel=='yang':
            Na_all = np.zeros((N_M0,Nz,N_ma))
            for i in range(N_M0):
                Na_all[i] = self.Na_calc(ma,zdist,M0[i],z0=0.,N_herm=N_hermNa,
                                         Nrand=1000,Na_model=3)
                if verbose and (i+1)%10==0:
                    print(f"  Na_calc: {i+1}/{N_M0} hosts done")
        elif kernel=='fm10':
            xi3    = ma.reshape(1,1,-1)/Mz[:,:,None]
            z3     = zdist.reshape(1,-1,1)
            Na_all = np.where(xi3<=1.,
                              self.fm10_rate(Mz[:,:,None],xi3,z3)*xi3*(1.+z3),
                              0.)
        elif kernel=='lc':
            # raw Lacey-Cole (1993) EPS kernel, no N-body renormalization;
            # lc_rate already returns d2N/(dln ma dln(1+z)), so unlike
            # fm10_rate above there is no extra xi*(1+z) conversion factor.
            # Truncate at xi<=1 (ma<=M(z)) to count each merging pair once,
            # exactly as for kernel='fm10'.
            xi3    = ma.reshape(1,1,-1)/Mz[:,:,None]
            z3     = zdist.reshape(1,-1,1)
            Na_all = np.where(xi3<=1.,
                              self.lc_rate(Mz[:,:,None],ma.reshape(1,1,-1),z3),
                              0.)
        else:
            raise ValueError(f"unknown kernel: {kernel}")

        # HMF weight at each epoch
        dlnM_dlnM0 = np.gradient(np.log(Mz/self.Msun),
                                 np.log(M0/self.Msun),axis=0)
        # the Mzi/Mzzi fit loses monotonicity in M0 beyond its calibrated
        # range (M0 >~ 3e14 Msun at z >~ 4); zero those cells instead of
        # letting negative densities leak into the integral
        n_neg = int(np.sum(dlnM_dlnM0<0.))
        if n_neg>0:
            warnings.warn(f"Mzzi non-monotonic in M0 for {n_neg} "
                          f"(M0,z) cells; clipped to zero density")
            dlnM_dlnM0 = np.clip(dlnM_dlnM0,0.,None)
        n_lnM0 = self.hmf_dndlnM(Mz,zdist.reshape(1,-1))*dlnM_dlnM0
        # d4n/(dlnM0 dln(1+za) dln ma) per comoving volume
        W = n_lnM0[:,:,None]*Na_all

        # galaxies and black holes on both sides of each merger. The PRIMARY
        # (host) BH mass is set at z_acc here for growth='frozen'; for
        # growth='coev' it is overwritten in the delay branch below, once the
        # per-cell galaxy-merger epoch is known (both bk08 and tidal). The
        # SECONDARY (satellite) BH is always frozen at infall (see the
        # growth= docstring above).
        ms_host = self.mstar_moster13(Mz,zdist.reshape(1,-1))        # (N_M0,Nz)
        ms_sat  = self.mstar_moster13(ma.reshape(1,1,-1),
                                      zdist.reshape(1,-1,1))         # (1,Nz,N_ma)
        Mbh2 = self.mbh_of_mstar(ms_sat)
        occ  = (ms_host[:,:,None]>mstar_min)&(ms_sat>mstar_min)

        Mbh1 = self.mbh_of_mstar(ms_host)[:,:,None]
        Mc53 = self.chirp53_scattered(Mbh1,Mbh2,sigma_dex)          # (N_M0,Nz,N_ma)

        # delay: infall -> galaxy merger (DF) -> binary hardening.
        # zfac = <merged * (1+z_merge)^(-1/3)> is the Phinney redshift factor
        # (averaged over orbit circularity for the tidal model); f_merged is
        # the merged probability of each cell. For growth='coev' the PRIMARY
        # (host) BH is regrown along its main branch to the GALAXY-MERGER epoch
        # z_gal (redshift at t_gal, EXCLUDING the subsequent hardening time
        # tau_hard): once the galaxies merge the binary forms and its primary is
        # held fixed through hardening. Growing only to z_gal -- not to the
        # coalescence epoch z_m = t_gal+tau_hard -- keeps the coev primary mass
        # independent of tau_hard, so the fast evaluators can cache it. The
        # SECONDARY (satellite) BH is always frozen at infall (quenched/tidally
        # processed). Mc53_zfac carries Mc53*zfac (folded into the circularity
        # average for the tidal branch so each node's host mass is respected).
        if delay=='bk08':
            tau_df = self.tau_df_bk08(Mz[:,:,None],ma.reshape(1,1,-1),
                                      zdist.reshape(1,-1,1),eta=eta_circ)
            t_gal  = self.cosmic_time(zdist).reshape(1,-1,1)+tau_df
            t_m    = t_gal+tau_hard
            merged = t_m<self.t0
            z_m    = self.z_of_t(np.clip(t_m,None,self.t0))
            zfac   = np.where(merged,(1.+z_m)**(-1./3.),0.)
            f_merged = merged.astype(float)
            if growth=='coev':
                # host regrown to the galaxy-merger epoch z_gal (t_gal), then
                # held fixed through hardening; satellite frozen at infall.
                z_gal = self.z_of_t(np.clip(t_gal,None,self.t0))
                Mbh1  = self.mbh_of_mstar(self.mstar_moster13(
                            self.Mzzi(M0.reshape(-1,1,1),z_gal,0.),z_gal))
                Mc53  = self.chirp53_scattered(Mbh1,Mbh2,sigma_dex)
            Mc53_zfac = Mc53*zfac
        elif delay=='tidal':
            from tidal_df import compute_zsink
            kw = dict(tidal_kwargs or {})
            if kw.get('A_orb') in (None,'auto'):
                # Chandrasekhar dynamical friction is used as written, with
                # no free rescaling: A_orb = 1 by construction.
                kw['A_orb'] = 1.
            sink = compute_zsink(self,M0,zdist,ma,**kw)
            self.sink = sink
            z_s    = sink['z_sink']                       # (...,n_eta) galaxy-merger z
            w_eta  = sink['w_eta']
            t_gal_e = np.where(np.isnan(z_s),np.inf,
                               self.cosmic_time(np.nan_to_num(z_s)))
            t_me   = t_gal_e+tau_hard
            merged_e = t_me<self.t0
            z_me   = self.z_of_t(np.clip(t_me,None,self.t0))
            zw     = np.where(merged_e,(1.+z_me)**(-1./3.),0.)      # (...,n_eta)
            zfac   = np.sum(zw*w_eta,axis=-1)
            f_merged = np.sum(merged_e*w_eta,axis=-1)
            if growth=='coev':
                # per-circularity node: regrow the host to that node's galaxy-
                # merger epoch z_s (stalled nodes -> zw=0, inert), freeze the
                # satellite, and fold Mc53 into the circularity average so each
                # node's host mass is weighted by its own merged/redshift factor.
                Mc53_zfac = np.zeros(zfac.shape)
                Mbh1_avg  = np.zeros(zfac.shape)
                for k in range(z_s.shape[-1]):
                    z_g_k  = np.where(np.isnan(z_s[...,k]),0.,z_s[...,k])
                    Mbh1_k = self.mbh_of_mstar(self.mstar_moster13(
                                 self.Mzzi(M0.reshape(-1,1,1),z_g_k,0.),z_g_k))
                    Mc53_k = self.chirp53_scattered(Mbh1_k,Mbh2,sigma_dex)
                    wk     = zw[...,k]*w_eta[...,k]
                    Mc53_zfac = Mc53_zfac+Mc53_k*wk
                    Mbh1_avg  = Mbh1_avg +Mbh1_k*wk
                nz    = zfac>0.
                denom = np.where(nz,zfac,1.)
                Mc53  = np.where(nz,Mc53_zfac/denom,Mc53)
                Mbh1  = np.where(nz,Mbh1_avg/denom,Mbh1)
            else:
                Mc53_zfac = Mc53*zfac
        else:
            raise ValueError(f"unknown delay model: {delay}")

        # integrand of h_c^2 (Phinney 2001), and bookkeeping arrays
        S = W*Mc53_zfac*occ

        res = dict(M0=M0,zdist=zdist,ma=ma,W=W,Mc53=Mc53,zfac=zfac,
                   f_merged=f_merged,occ=occ,S=S,Mbh1=Mbh1,Mbh2=Mbh2,
                   Mz=Mz,ms_host=ms_host,ms_sat=ms_sat)
        self.res = res
        return res

    def _integrate_grid(self, X):
        """Triple integral over (dlnM0, dln(1+z), dln ma) of grid X."""
        r   = self.res
        I_m = integrate.simpson(X,x=np.log(r['ma']/self.Msun),axis=2)
        I_z = integrate.simpson(I_m,x=np.log(1.+r['zdist']),axis=1)
        return integrate.simpson(I_z,x=np.log(r['M0']/self.Msun),axis=0)

    def hc(self, f):
        """Characteristic strain h_c(f) for circular GW-driven binaries."""
        I    = self._integrate_grid(self.res['S'])
        pref = 4.*self.G**(5./3.)/(3.*np.pi**(1./3.)*self.c**2)
        return np.sqrt(pref*f**(-4./3.)*I)

    # ----- diagnostics ---------------------------------------------------------

    def merger_rate_density(self, mstar_cut, qstar_cut):
        """Comoving halo-pair ACCRETION rate density [1/volume/time] vs grid z
        (no tau_df/tau_hard delay applied; proxy for the galaxy-merger rate)."""
        r  = self.res
        ms_host = r['ms_host'][:,:,None]
        ms_sat  = np.broadcast_to(r['ms_sat'],r['W'].shape)
        sel = (ms_host>mstar_cut)&(ms_sat/ms_host>qstar_cut)
        X   = r['W']*sel
        Iz  = integrate.simpson(X,x=np.log(r['ma']/self.Msun),axis=2)
        Iz  = integrate.simpson(Iz,x=np.log(r['M0']/self.Msun),axis=0)
        return Iz*self.Hubble(r['zdist'])

    def hc2_breakdown(self, bins_log10Msun, which='Mbh1'):
        """Contribution to h_c^2(1/yr), binned in log10 of a mass quantity."""
        r    = self.res
        pref = 4.*self.G**(5./3.)/(3.*np.pi**(1./3.)*self.c**2)
        f    = 1./self.yr
        x    = np.broadcast_to(r[which],r['S'].shape)
        contrib = (r['S']*self._cell_volumes()).ravel()
        lg   = np.log10(x/self.Msun).ravel()
        H,_  = np.histogram(lg,bins=bins_log10Msun,weights=contrib)
        return pref*f**(-4./3.)*H

    def hc2_z_breakdown(self):
        """d(h_c^2 at 1/yr)/dln(1+z_acc) on the z grid."""
        r    = self.res
        pref = 4.*self.G**(5./3.)/(3.*np.pi**(1./3.)*self.c**2)
        f    = 1./self.yr
        I_m  = integrate.simpson(r['S'],x=np.log(r['ma']/self.Msun),axis=2)
        I_z  = integrate.simpson(I_m,x=np.log(r['M0']/self.Msun),axis=0)
        return pref*f**(-4./3.)*I_z

    def _cell_volumes(self):
        """Trapezoidal quadrature weights (approximate vs simpson in hc())."""
        def wgt(x):
            dx = np.gradient(x)
            dx[0]  *= 0.5
            dx[-1] *= 0.5
            return dx
        r    = self.res
        dl1  = wgt(np.log(r['M0']/self.Msun)).reshape(-1,1,1)
        dl2  = wgt(np.log(1.+r['zdist'])).reshape(1,-1,1)
        dl3  = wgt(np.log(r['ma']/self.Msun)).reshape(1,1,-1)
        return dl1*dl2*dl3
