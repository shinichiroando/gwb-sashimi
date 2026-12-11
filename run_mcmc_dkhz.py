"""
run_mcmc_dkhz.py -- NANOGrav 15-yr inference driver for the
redshift-evolving M_BH normalization model (mcmc_model_dkhz).

Samples theta = (delta_0, delta_1, sigma_dex, tau_hard, e_t, log10 rho_x)
against the 14-bin HD free-spectrum KDE likelihood, with the tidal-delay
population cache of mcmc_model.build_cache (same npz as the fiducial run;
no rebuild needed).

Usage:
  python run_mcmc_dkhz.py --steps 6000 --walkers 32 --seed 40

Writes output/chain_dkhz.npz (checkpointed every 500 steps):
  chain (n_steps, n_walkers, 6), lnp (n_steps, n_walkers),
  accept, tau (autocorr, 6), param_names, seed.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gw_sampler import ensemble_sample, autocorr_time
from mcmc_model import OUTDIR
from mcmc_model_dkhz import (fast_evaluator_dkhz, PRIOR6_LO, PRIOR6_HI,
                             PARAM6_NAMES)

# initial ball: center and spread (clipped to the prior)
INIT_MU  = np.array([0.15, 0.0, 0.30, 1.0, 0.5, 0.0])
INIT_SIG = np.array([0.10, 0.15, 0.06, 0.4, 0.15, 0.25])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--walkers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=40)
    ap.add_argument("--nbins", type=int, default=14)
    ap.add_argument("--drop-bins", default="",
                    help="comma-separated 1-based bins to drop")
    ap.add_argument("--cache", default=None,
                    help="cache path (default: mcmc_cache_tidal.npz)")
    ap.add_argument("--tag", default="dkhz")
    args = ap.parse_args()

    cache = args.cache or os.path.join(OUTDIR, "mcmc_cache_tidal.npz")
    if not os.path.exists(cache):
        raise SystemExit(f"cache not found: {cache} "
                         "(run: python mcmc_model.py)")
    drop = tuple(int(b) for b in args.drop_bins.split(",") if b.strip())
    ev  = fast_evaluator_dkhz(cache, n_bins=args.nbins, drop_bins=drop)
    out = os.path.join(OUTDIR, f"chain_{args.tag}.npz")
    ndim = 6

    rng = np.random.default_rng(args.seed)
    p0  = INIT_MU+INIT_SIG*rng.standard_normal((args.walkers, ndim))
    p0  = np.clip(p0, PRIOR6_LO+1.e-4, PRIOR6_HI-1.e-4)

    t_start = time.time()

    def checkpoint(it, chain, lnp, facc):
        el = time.time()-t_start
        np.savez_compressed(out, chain=chain, lnp=lnp, accept=facc,
                            tau=np.full(ndim, np.nan),
                            param_names=PARAM6_NAMES, seed=args.seed,
                            drop_bins=np.array(drop, dtype=int),
                            prior_hi=np.array(PRIOR6_HI, dtype=float))
        best = chain.reshape(-1, ndim)[np.argmax(lnp)]
        print(f"[{args.tag}] step {it}/{args.steps} "
              f"acc={facc:.2f} lnp_max={lnp.max():.2f} "
              f"best={np.round(best,3)} [{el/60.:.1f} min]",
              flush=True)

    print(f"[{args.tag}] start: {args.walkers} walkers x {args.steps} "
          f"steps, {ev.like.n_bins} of {args.nbins} bins"
          + (f", dropped {drop}" if drop else ""), flush=True)
    chain, lnp, facc = ensemble_sample(ev.lnpost, p0, args.steps,
                                       seed=args.seed+1,
                                       callback=checkpoint,
                                       callback_every=500)

    tau  = autocorr_time(chain)
    np.savez_compressed(out, chain=chain, lnp=lnp, accept=facc, tau=tau,
                        param_names=PARAM6_NAMES, seed=args.seed,
                        drop_bins=np.array(drop, dtype=int),
                        prior_hi=np.array(PRIOR6_HI, dtype=float))

    burn = min(int(np.ceil(5.*np.nanmax(tau))), args.steps//2)
    flat = chain[burn:].reshape(-1, ndim)
    print(f"[{args.tag}] DONE acc={facc:.2f} tau={np.round(tau,1)} "
          f"burn={burn} n_eff~{flat.shape[0]/np.nanmax(tau):.0f}",
          flush=True)
    for i, nm in enumerate(PARAM6_NAMES):
        q = np.percentile(flat[:, i], [16, 50, 84])
        print(f"  {nm:16s} = {q[1]:+.3f} (+{q[2]-q[1]:.3f}/-{q[1]-q[0]:.3f})",
              flush=True)


if __name__ == "__main__":
    main()
