"""
run_mcmc_dkhp.py -- NANOGrav 15-yr inference driver for the fixed-power
redshift evolution delta_KH(z) = delta_0 + p log10(1+z) (mcmc_model_dkhp),
p fixed by --p (default 1). Otherwise identical to run_mcmc.py.

Samples theta = (delta_KH, sigma_dex, tau_hard, e_t, log10 rho_boost)
against the 14-bin HD free-spectrum KDE likelihood, with the population
model of mcmc_model.fast_evaluator (cache built beforehand by
mcmc_model.build_cache).

Usage:
  python run_mcmc_dkhp.py --p 1 --tag dkhp1 --steps 6000 --walkers 32 --seed 96

Writes output/chain_<tag>.npz (checkpointed every 500 steps):
  chain (n_steps, n_walkers, 5), lnp (n_steps, n_walkers),
  accept, tau (autocorr, 5), param_names, delay, seed.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gw_sampler import ensemble_sample, autocorr_time
from mcmc_model import PRIOR_LO, PRIOR_HI, OUTDIR
from mcmc_model_dkhp import fast_evaluator_dkhp, PARAM_NAMES_P as PARAM_NAMES

# --- worker state -----------------------------------------------------------
# Built once per process. Module level (not a closure) so that it survives
# pickling under multiprocessing's "spawn" start method, which is the macOS
# default; the parent sets _EV directly so both paths call the same function.
_EV = None


def _worker_init(cache, n_bins, drop_bins, rho_max=None, p=1.0):
    import warnings
    warnings.simplefilter("ignore")
    import mcmc_model
    from mcmc_model_dkhp import fast_evaluator_dkhp
    # "spawn" re-imports mcmc_model in the child, so a prior override applied
    # in the parent is NOT inherited. Re-apply it here or the workers would
    # silently sample the default prior while the parent used the override.
    if rho_max is not None:
        mcmc_model.PRIOR_HI[4] = rho_max
    global _EV
    _EV = fast_evaluator_dkhp(cache, p=p, n_bins=n_bins, drop_bins=drop_bins)


def _lnpost(theta):
    return _EV.lnpost(theta)


# initial ball: center and spread (clipped to the prior)
INIT_MU  = np.array([0.15, 0.30, 1.0, 0.5, 0.0])
INIT_SIG = np.array([0.10, 0.06, 0.4, 0.15, 0.25])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", choices=("tidal", "bk08"), default="tidal")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--walkers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--nbins", type=int, default=14)
    ap.add_argument("--drop-bins", default="",
                    help="comma-separated 1-based bin indices to drop, "
                         "e.g. '8' for the 15.8 nHz bin flagged as a "
                         "chromatic-noise artifact")
    ap.add_argument("--cache", default=None,
                    help="explicit cache path (default: by --delay)")
    ap.add_argument("--tag", default=None,
                    help="output tag (default: --delay)")
    ap.add_argument("--rho-max", type=float, default=None,
                    help="override the upper prior bound on log10 rho_boost "
                         "(default 1.5). The NG15 spectrum does not bound "
                         "rho_boost from above, so the ceiling is a physical "
                         "prior, not a measurement; this exposes it.")
    ap.add_argument("--p", type=float, default=1.0,
                    help="fixed power of (1+z) in M_BH(z)")
    ap.add_argument("--nproc", type=int, default=1,
                    help="worker processes for the per-walker likelihood "
                         "(the chain is bitwise identical to --nproc 1)")
    args = ap.parse_args()

    tag   = args.tag or args.delay
    cache = args.cache or os.path.join(OUTDIR,
                                       f"mcmc_cache_{args.delay}.npz")
    if not os.path.exists(cache):
        raise SystemExit(f"cache not found: {cache} "
                         "(run: python mcmc_model.py)")
    drop = tuple(int(b) for b in args.drop_bins.split(",") if b.strip())
    if args.rho_max is not None:
        PRIOR_HI[4] = args.rho_max        # in-place: fast_evaluator reads it
    ev  = fast_evaluator_dkhp(cache, p=args.p, n_bins=args.nbins,
                              drop_bins=drop)
    global _EV
    _EV = ev                      # the parent evaluates serially too
    out = os.path.join(OUTDIR, f"chain_{tag}.npz")

    rng = np.random.default_rng(args.seed)
    p0  = INIT_MU+INIT_SIG*rng.standard_normal((args.walkers, 5))
    p0  = np.clip(p0, PRIOR_LO+1.e-4, PRIOR_HI-1.e-4)

    t_start = time.time()

    def checkpoint(it, chain, lnp, facc):
        el = time.time()-t_start
        np.savez_compressed(out, chain=chain, lnp=lnp, accept=facc,
                            tau=np.full(5, np.nan),
                            param_names=PARAM_NAMES, delay=args.delay, p_fixed=args.p,
                            seed=args.seed,
                            drop_bins=np.array(drop, dtype=int),
                            n_bins=args.nbins,
                            prior_hi=np.array(PRIOR_HI, dtype=float))
        best = chain.reshape(-1, 5)[np.argmax(lnp)]
        print(f"[{args.delay}] step {it}/{args.steps} "
              f"acc={facc:.2f} lnp_max={lnp.max():.2f} "
              f"best={np.round(best,3)} [{el/60.:.1f} min]",
              flush=True)

    print(f"[{tag}] start: {args.walkers} walkers x {args.steps} "
          f"steps, {ev.like.n_bins} of {args.nbins} bins"
          + (f", dropped {drop}" if drop else "")
          + (f", {args.nproc} procs" if args.nproc > 1 else ""), flush=True)
    pool = None
    if args.nproc > 1:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(
            args.nproc, initializer=_worker_init,
            initargs=(cache, args.nbins, drop, args.rho_max, args.p))
    try:
        chain, lnp, facc = ensemble_sample(_lnpost, p0, args.steps,
                                           seed=args.seed+1,
                                           callback=checkpoint,
                                           callback_every=500,
                                           pool=pool)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    tau  = autocorr_time(chain)
    np.savez_compressed(out, chain=chain, lnp=lnp, accept=facc, tau=tau,
                        param_names=PARAM_NAMES, delay=args.delay, p_fixed=args.p,
                        seed=args.seed,
                        drop_bins=np.array(drop, dtype=int),
                        n_bins=args.nbins,
                        prior_hi=np.array(PRIOR_HI, dtype=float))

    burn = min(int(np.ceil(5.*np.nanmax(tau))), args.steps//2)
    flat = chain[burn:].reshape(-1, 5)
    print(f"[{args.delay}] DONE acc={facc:.2f} tau={np.round(tau,1)} "
          f"burn={burn} n_eff~{flat.shape[0]/np.nanmax(tau):.0f}",
          flush=True)
    for i, nm in enumerate(PARAM_NAMES):
        q = np.percentile(flat[:, i], [16, 50, 84])
        print(f"  {nm:16s} = {q[1]:+.3f} (+{q[2]-q[1]:.3f}/-{q[1]-q[0]:.3f})",
              flush=True)


if __name__ == "__main__":
    main()
