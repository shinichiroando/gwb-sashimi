"""
gw_sampler.py -- minimal affine-invariant ensemble sampler
(Goodman & Weare 2010, Comm. App. Math. Comp. Sci. 5, 65; the same
stretch-move algorithm as emcee, Foreman-Mackey et al. 2013), plus an
integrated-autocorrelation-time estimator. Pure numpy; no dependencies.

Written for the NANOGrav 15-yr inference of the SASHIMI GWB framework
(run_mcmc.py); at 43 ms per likelihood there is no need for emcee's
pool machinery -- chains for different delay models run as independent
processes instead.
"""

import numpy as np


def ensemble_sample(lnpost, p0, n_steps, a=2.0, seed=0, callback=None,
                    callback_every=500, pool=None):
    """
    Stretch-move ensemble MCMC.

    lnpost : callable(theta) -> float
    p0     : (n_walkers, ndim) initial positions (n_walkers even, >= 2*ndim)
    pool   : optional object with .map(f, iterable); the half-set of
             proposals is the only place the likelihood is called in bulk,
             so farming just that out parallelizes essentially all the cost.
             Proposals and accept/reject draws stay in the parent, so the
             RNG stream -- and therefore the chain -- is IDENTICAL to the
             serial run for a given seed.
    returns: chain (n_steps, n_walkers, ndim), lnp (n_steps, n_walkers),
             acceptance fraction
    """
    _map = (lambda f, xs: list(map(f, xs))) if pool is None else pool.map
    rng  = np.random.default_rng(seed)
    p    = np.array(p0, dtype=float)
    nw, nd = p.shape
    if nw % 2 or nw < 2*nd:
        raise ValueError("need an even number of walkers, >= 2*ndim")
    lp   = np.array([lnpost(x) for x in p])
    if not np.any(np.isfinite(lp)):
        raise ValueError("no walker has finite initial lnpost")
    # a walker that starts at -inf can never move (the stretch-move
    # acceptance ratio is NaN when both sides are -inf); resample such
    # walkers around finite ones before the run starts
    tries = 0
    while not np.all(np.isfinite(lp)):
        tries += 1
        if tries > 100:
            raise ValueError("cannot find finite start for all walkers")
        good  = np.where(np.isfinite(lp))[0]
        bad   = np.where(~np.isfinite(lp))[0]
        scale = np.std(p[good], axis=0)+1.e-12
        src   = rng.choice(good, len(bad))
        p[bad] = p[src]+0.01*scale*rng.standard_normal((len(bad), nd))
        lp[bad] = [lnpost(x) for x in p[bad]]

    chain = np.empty((n_steps, nw, nd))
    lnp   = np.empty((n_steps, nw))
    n_acc = 0

    half = nw//2
    sets = (np.arange(half), np.arange(half, nw))
    for it in range(n_steps):
        for s in (0, 1):
            move, other = sets[s], sets[1-s]
            z  = ((a-1.)*rng.random(half)+1.)**2/a       # g(z) ~ 1/sqrt(z)
            jj = rng.integers(0, half, half)
            prop = p[other][jj]+z[:, None]*(p[move]-p[other][jj])
            lp_prop = np.array(_map(lnpost, prop))
            lnratio = (nd-1.)*np.log(z)+lp_prop-lp[move]
            acc  = np.log(rng.random(half)) < lnratio
            p[move[acc]]  = prop[acc]
            lp[move[acc]] = lp_prop[acc]
            n_acc += int(np.sum(acc))
        chain[it] = p
        lnp[it]   = lp
        if callback is not None and (it+1) % callback_every == 0:
            callback(it+1, chain[:it+1], lnp[:it+1],
                     n_acc/((it+1)*nw))
    return chain, lnp, n_acc/(n_steps*nw)


def autocorr_time(chain, c=5.0):
    """
    Integrated autocorrelation time per parameter (Sokal window, as in
    emcee.autocorr). chain: (n_steps, n_walkers, ndim).
    """
    n_steps, nw, nd = chain.shape
    tau = np.empty(nd)
    for d in range(nd):
        x = chain[:, :, d]-np.mean(chain[:, :, d])
        # FFT autocorrelation averaged over walkers
        nfft = 1
        while nfft < 2*n_steps:
            nfft *= 2
        acf = np.zeros(n_steps)
        for w in range(nw):
            fw   = np.fft.rfft(x[:, w], nfft)
            acw  = np.fft.irfft(fw*np.conj(fw), nfft)[:n_steps].real
            acf += acw/acw[0]
        acf /= nw
        taus = 2.*np.cumsum(acf)-1.
        # Sokal automatic window
        win  = np.arange(len(taus)) >= c*taus
        idx  = np.argmax(win) if np.any(win) else len(taus)-1
        tau[d] = taus[idx]
    return tau


def _selftest():
    """Recover a correlated 5-D Gaussian."""
    nd  = 5
    rng = np.random.default_rng(42)
    A   = rng.standard_normal((nd, nd))*0.3+np.eye(nd)
    cov = A@A.T
    icov = np.linalg.inv(cov)
    mu  = np.arange(nd, dtype=float)

    def lnp(x):
        d = x-mu
        return -0.5*d@icov@d

    p0 = mu+0.1*rng.standard_normal((32, nd))
    chain, lnpv, facc = ensemble_sample(lnp, p0, 4000, seed=1)
    tau  = autocorr_time(chain)
    burn = int(5*np.max(tau))
    flat = chain[burn:].reshape(-1, nd)
    dmu  = np.max(np.abs(np.mean(flat, axis=0)-mu)/np.sqrt(np.diag(cov)))
    # covariance error in the whitened basis (element-wise relative error
    # is meaningless for near-zero off-diagonal elements)
    L    = np.linalg.cholesky(cov)
    Linv = np.linalg.inv(L)
    dcov = np.max(np.abs(Linv@np.cov(flat.T)@Linv.T-np.eye(nd)))
    print(f"acceptance = {facc:.2f} (healthy: 0.2-0.6)")
    print(f"tau = {np.round(tau,1)}, burn = {burn}")
    print(f"max |mean err| = {dmu:.3f} sigma, "
          f"max |whitened cov err| = {dcov:.3f}")
    assert 0.15 < facc < 0.9 and dmu < 0.1 and dcov < 0.15, \
        "sampler self-test FAILED"
    print("sampler self-test PASSED")


if __name__ == "__main__":
    _selftest()
