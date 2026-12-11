#!/bin/bash
# reproduce_paper.sh -- regenerate every chain, number and figure of the paper.
#
#   ./reproduce_paper.sh            # full run (~1 day on 8 cores)
#
# Chain settings (walkers, steps, seeds, dropped bins) are those stored in
# the published chains. Outputs go to output/ (chains, caches) and paper/
# (numbers.tex, sys_numbers.tex, hmf_numbers.tex, figs/*.pdf).
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p logs output paper/figs
say () { echo "[reproduce $(date +%H:%M)] $*"; }

# 1. theta-independent population caches ----------------------------------
say "1/5 building MCMC caches"
python3 - <<'PY'
from mcmc_model import build_cache
kw = dict(hmf_kind="stvir", growth="coev", verbose=False)
build_cache(delay="tidal", **kw)                                   # fiducial
build_cache(delay="bk08", **kw)                                    # fixed-mass delay
build_cache(delay="tidal", kernel="lc", tag="lc", **kw)            # raw Lacey-Cole kernel
build_cache(delay="tidal", mbh_norm=10**8.46, mbh_slope=1.05,
            tag="mm13", **kw)                                      # McConnell & Ma 2013
build_cache(delay="tidal", mbh_norm=10**8.376, mbh_slope=0.96,
            tag="mh03", **kw)                                      # Marconi & Hunt 2003
PY

# 2. fiducial and comparison chains (13 bins: the 15.8 nHz bin 8 dropped) --
say "2/5 fiducial chains"
python3 run_mcmc.py --delay tidal --tag tidal_n13_rhowide --drop-bins 8 \
    --steps 12000 --walkers 64 --seed 71 --nproc 8 > logs/mc_tidal.log 2>&1
python3 run_mcmc.py --delay bk08  --tag bk08_n13_rhowide  --drop-bins 8 \
    --steps 12000 --walkers 64 --seed 81 --nproc 8 > logs/mc_bk08.log 2>&1

# 3. robustness refits ------------------------------------------------------
say "3/5 robustness refits"
python3 run_mcmc.py --delay tidal --cache output/mcmc_cache_tidal_lc.npz \
    --tag lc_n13_rhowide   --drop-bins 8 --steps 6000 --walkers 32 --seed 91 --nproc 2 \
    > logs/mc_lc.log 2>&1 &
python3 run_mcmc.py --delay tidal --cache output/mcmc_cache_tidal_mm13.npz \
    --tag mm13_n13_rhowide --drop-bins 8 --steps 6000 --walkers 32 --seed 92 --nproc 2 \
    > logs/mc_mm13.log 2>&1 &
python3 run_mcmc.py --delay tidal --cache output/mcmc_cache_tidal_mh03.npz \
    --tag mh03_n13_rhowide --drop-bins 8 --steps 6000 --walkers 32 --seed 93 --nproc 2 \
    > logs/mc_mh03.log 2>&1 &
python3 run_mcmc_dkhz.py --tag dkhz_n13_rhowide --drop-bins 8 \
    --steps 6000 --walkers 32 --seed 94 > logs/mc_dkhz.log 2>&1 &
wait
python3 run_mcmc_dkhp.py --p 1 --tag dkhp1_n13_rhowide --drop-bins 8 \
    --steps 6000 --walkers 32 --seed 96 --nproc 4 > logs/mc_dkhp.log 2>&1 &
python3 run_mcmc.py --delay tidal --tag tidal_n13 --rho-max 1.5 --drop-bins 8 \
    --steps 12000 --walkers 64 --seed 71 --nproc 4 > logs/mc_rhonarrow.log 2>&1 &
wait
python3 run_mcmc.py --delay tidal --tag tidal_rhowide \
    --steps 12000 --walkers 64 --seed 10 --nproc 8 > logs/mc_14bin.log 2>&1

# 4. posterior-predictive and population scans ------------------------------
say "4/5 PPC, wandering BHs, systematics"
python3 poisson_ppc.py    > logs/poisson_ppc.log 2>&1
python3 wandering_bh.py   > logs/wandering_bh.log 2>&1
python3 systematics.py    > logs/systematics.log 2>&1
python3 hmf_scan.py       > logs/hmf_scan.log 2>&1
python3 hmf_overplot.py   > logs/hmf_overplot.log 2>&1
python3 mah_systematic.py > logs/mah_systematic.log 2>&1
python3 fmerge_scan.py    > logs/fmerge_scan.log 2>&1

# 5. numbers and figures ----------------------------------------------------
say "5/5 numbers and figures"
python3 make_numbers.py > logs/make_numbers.log 2>&1
python3 fig_paper.py    > logs/fig_paper.log 2>&1
say "done: paper/numbers.tex, paper/figs/"
