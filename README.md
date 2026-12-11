# gwb-sashimi
[![arXiv](https://img.shields.io/badge/arXiv-2610.06220-green.svg)](https://arxiv.org/abs/2610.06220)

Semi-analytic model of the nanohertz gravitational-wave background (GWB) from supermassive black hole (SMBH) binaries, built on the [SASHIMI](https://github.com/shinichiroando/sashimi-c) machinery and fitted directly to pulsar-timing data.

This repository contains the code behind

> S. Ando, *Gravitational-wave background from supermassive black holes without merger trees: Tidally regulated mergers and direct inference from the NANOGrav 15 yr data* (2026), [arXiv:2610.06220](https://arxiv.org/abs/2610.06220) [astro-ph.CO]

## What it does

- **No merger trees.** The N-body-recalibrated extended Press–Schechter accretion kernel of Yang et al. (2011) is a continuous distribution, so the halo merger rate density is computed as a deterministic integral. The result is resolution-free, has no shot noise, and takes about 0.2 s per model.
- **Tidally regulated mergers.** Satellite tidal mass loss (SASHIMI's simulation-calibrated stripping law) is coupled continuously to Chandrasekhar dynamical friction. Satellites stripped faster than they sink stall, and their black holes wander instead of merging.
- **Binary spectra.** Each binary carries a stellar-hardening turnover and an eccentric (Peters–Mathews harmonic) spectrum.
- **Direct inference.** A five-parameter posterior is sampled against the NANOGrav 15 yr Hellings–Downs free spectrum (KDE likelihood) with no emulator, at about 40 ms per likelihood.

## Installation

Requires Python ≥ 3.10 with numpy, scipy and matplotlib; nothing else.

```bash
git clone https://github.com/shinichiroando/gwb-sashimi.git
cd gwb-sashimi
pip install -r requirements.txt
```

The scripts import each other by module name, so run them from the repository root.

## Quick start

```python
import numpy as np
from gwb_sashimi import gwb_calculator

g = gwb_calculator()
g.hmf_kind = "stvir"                          # paper fiducial mass function
g.compute(delay="tidal", growth="coev")       # paper fiducial delay and BH growth
A_yr = g.hc(np.array([1.0/g.yr]))[0]          # h_c at f = 1/yr
```

The same calculation with the fixed-mass Boylan-Kolchin et al. (2008) delay is `delay="bk08"`.

`python run_gwb.py` runs sanity checks and the default h_c(f) calculation.

## Files

| Module | Role |
|---|---|
| `sashimi_c.py` | SASHIMI-C: halo model, EPS accretion kernel, tidal stripping (`prompt_cusps.py` is an optional extension it imports lazily) |
| `gwb_sashimi.py` | `gwb_calculator`: merger rate density, galaxy/SMBH painting, delays, h_c(f) |
| `tidal_df.py` | tidal stripping coupled to dynamical-friction sinking |
| `spectral_bend.py`, `eccentric.py` | stellar-hardening turnover; eccentric harmonic spectra |
| `likelihood_ng15.py` | NANOGrav 15 yr free-spectrum KDE likelihood |
| `mcmc_model.py` | fast θ-dependent evaluator on a θ-independent cache (`build_cache`) |
| `mcmc_model_dkhz.py`, `mcmc_model_dkhp.py` | redshift-evolving M_BH normalization |
| `gw_sampler.py` | affine-invariant ensemble sampler (pure numpy) |
| `run_mcmc*.py` | inference drivers |
| `poisson_ppc.py`, `wandering_bh.py`, `ind_sources.py` | finite-source scatter, wandering-SMBH census, individual sources |
| `systematics.py`, `hmf_scan.py`, `hmf_overplot.py`, `mah_systematic.py`, `fmerge_scan.py`, `scan_nanograv.py` | systematics scans |
| `make_numbers.py`, `fig_paper.py` | the paper's numbers (`paper/*.tex`) and figures (`paper/figs/`) |
| `test_*.py` | validation: grid convergence, kernels vs N-body (FM10), stripping integrator |

## Reproducing the paper

```bash
./reproduce_paper.sh
```

This builds the caches, runs every chain with the settings stored in the published chains, and regenerates `paper/numbers.tex` and `paper/figs/`. The full run takes about a day on 8 cores. The MCMC chains used in the paper are available at Zenodo (DOI: to be added); place them in `output/` and run only `make_numbers.py` and `fig_paper.py`.

## Data

- `data/Planck2018_CAMB_extrap.dat`: linear matter power spectrum (Planck 2018, CAMB).
- `data_ng15/ceffyl_data_v2.0.0/30f_fs{hd}_ceffyl/`: NANOGrav 15 yr HD free-spectrum KDE densities, v2.0.0 (Lamb, Taylor & van Haasteren 2023; Zenodo 21844115), redistributed under CC-BY-4.0. Please cite the NANOGrav papers if you use them.

## Citation

If you use this code, please cite the paper above and the SASHIMI papers ([arXiv:1803.07691](https://arxiv.org/abs/1803.07691), [arXiv:1903.11427](https://arxiv.org/abs/1903.11427)).

## License

MIT (see `LICENSE`).
