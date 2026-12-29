# A synthetic shear survey

[synthetic.ipynb](synthetic.ipynb) makes up a small cosmic shear survey, draws its data at known parameters, and
recovers them in three ways:

- a **Fisher matrix**, from the exact derivatives of the prediction;
- **NUTS**, the gradient-based sampler of [numpyro](https://num.pyro.ai);
- **emcee**, an ensemble sampler that uses the values of the likelihood alone.

All three use the same data and the same Gaussian likelihood. It is a good place to start before
the real data of [KiDS-1000](../KiDS1000/README.md).

## Run it

From the root of the repository:

```bash
uv sync --inexact --extra examples        # numpyro, emcee and getdist
uv run --no-sync --with jupyterlab jupyter lab examples/synthetic/synthetic.ipynb
```

The samplers compute the likelihood about 46,000 times, so allow up to 25 minutes on a busy computer. For a quick look,
lower `N_WARMUP` and `N_SAMPLES` (NUTS) and `N_STEPS` and `N_BURN` (emcee) in the settings.

## The survey

| | |
|:---|:---|
| Data | shear $C_\ell$ of the 6 pairs of 3 redshift bins, 10 bands in $30 < \ell < 2000$ |
| Galaxies | 2 per $\mathrm{arcmin}^2$ in each bin, over 12% of the sky, roughly as the Dark Energy Survey |
| Noise | one draw from the Gaussian covariance, with a fixed seed |

| parameter | true value | flat prior |
|:---|---:|:---|
| $\omega_\mathrm{cdm}$ | 0.12 | 0.05 to 0.255 |
| $S_8 = \sigma_8 \sqrt{\Omega_m / 0.3}$ | 0.8 | 0.5 to 1.1 |
| $A_\mathrm{IA}$ | 0.5 | -3 to 4 |

The rest of the cosmology is fixed. The prior of $\omega_\mathrm{cdm}$ is wide, so the example uses boltzemu's
`wideprior` emulators.

## What it shows

- **The parameters**: a table and a triangle plot of the three results, with the true values marked. The noise moves the
  best fit away from the truth, by a random amount of order $\sigma$. The samplers agree; the Fisher matrix gives
  similar errors, but misses the tail towards high $\omega_\mathrm{cdm}$ and low $S_8$.
- **Convergence**: the Gelman–Rubin $\hat R$ and the number of independent samples of each parameter.
- **The cost**: every likelihood evaluation of each sampler, the warm-up included, and what the gradient buys. NUTS
  computes the likelihood once with each gradient, so its steps count as evaluations.

NUTS needs about 10 evaluations for each independent sample and emcee about 28, the warm-up included. An evaluation
costs more with its gradient, and on the clock emcee is the faster of the two here. The gradient matters more as
parameters are added.

## Change it

The survey, the true parameters, the priors and the lengths of the chains are all in the settings, the second code cell.
To free another parameter, add it to `NAMES`, `LABELS`, `TRUTH`, `LOWER` and `UPPER`, and read it in `spectra`. Keep the
priors inside the range of the emulators: outside it the prediction is NaN.
