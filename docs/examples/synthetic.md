# A synthetic survey

We make up a small cosmic shear survey and draw its data at parameters we choose. Since the true values are known, we
can check that an analysis recovers them. We do it in three ways: a Fisher matrix, and the samplers NUTS and emcee.

## The survey

<div class="bz-nowrap" markdown>

| Part | Choice |
|:---|:---|
| Sky | 12%, roughly the size of the Dark Energy Survey |
| Galaxies | 3 bins at $z = 0.4$, $0.8$ and $1.2$, with 2 galaxies per $\mathrm{arcmin}^2$ in each |
| Shapes | a random ellipticity of $\sigma_\epsilon = 0.26$ per component |
| Data | the shear $C_\ell$ of the 6 pairs of bins, in 10 bands of $30 < \ell < 2000$ |

</div>

Three parameters are free, and the rest of the cosmology is fixed:

<div class="bz-nowrap" markdown>

| Parameter | True value | Flat prior |
|:---|---:|:---|
| $\omega_\mathrm{cdm}$ | 0.12 | 0.05 to 0.255 |
| $S_8 = \sigma_8 \sqrt{\Omega_\mathrm{m} / 0.3}$ | 0.8 | 0.5 to 1.1 |
| $A_\mathrm{IA}$, the alignments of the galaxies | 0.5 | −3 to 4 |

</div>

## How the data are made

The data are the prediction $t$ at the true parameters, plus one draw of Gaussian noise:

$$
d = t(\theta_\mathrm{true}) + L\,x, \qquad x \sim \mathcal{N}(0, 1), \qquad C = L L^\mathsf{T},
$$

with $C$ the covariance of the survey. It takes three steps.

**1. The prediction.** A cosmology, one tracer for each redshift bin, and the angular spectra of every pair:

```python
import jax.numpy as jnp
import numpy as np

import boltzemu as bp
from boltzemu import covariances as cov

omega_cdm, S8, A_IA = 0.12, 0.8, 0.5  # the true values
omega_b, h = 0.0224, 0.67
omega_m = (omega_cdm + omega_b) / h**2

cosmo = bp.Cosmology(
    omega_cdm=omega_cdm, omega_b=omega_b, h=h, n_s=0.965,
    sigma8=S8 / np.sqrt(omega_m / 0.3),
    transfer_function=bp.emulator.load("wideprior/transfer"),
)

z = np.linspace(0, 3, 100)
tracers = []
for centre in (0.4, 0.8, 1.2):
    n_z = np.exp(-0.5 * ((z - centre) / (0.1 * (1 + centre))) ** 2)
    tracers.append(bp.WeakLensing(z, n_z, A_IA * np.ones_like(z)))

edges = np.geomspace(30, 2000, 11)  # of the ten bands
ell = np.sqrt(edges[1:] * edges[:-1])
cl = bp.angular_cl_matrix(cosmo, tracers, ell)
```

**2. The covariance.** It has two parts: the random shapes of the galaxies, and the limited number of patches of sky,
the cosmic variance:

```python
noise = cov.shape_noise(sigma_e=0.26, density_arcmin2=2.0)
C = cov.gaussian_covariance(
    cl, jnp.full(3, noise), ell, np.diff(edges), f_sky=0.12
)
```

**3. The noise.** One draw, with a fixed seed so that everyone has the same data:

```python
L = jnp.linalg.cholesky(C)
x = np.random.default_rng(1).standard_normal(len(L))
data = cov.data_vector(cl) + L @ x
```

A typical data point has an error of about 9%. A wider or deeper survey has smaller ones: change `f_sky` or
`density_arcmin2`.

<figure markdown>
![The shear spectra of the six pairs of redshift bins: the data with their errors, over the true curves](../assets/examples/synthetic_data.webp){ width="760" loading=lazy }
<figcaption markdown>The data, with their errors, and the prediction at the true parameters.</figcaption>
</figure>

## The three analyses

All three use the same data and the same Gaussian likelihood:

- the **Fisher matrix** comes from the exact derivatives of the prediction at the true parameters, and describes the
  posterior by a Gaussian;
- **NUTS**, from [numpyro](https://num.pyro.ai), is a sampler that follows the gradient of the likelihood;
- **emcee** is a sampler that uses the values of the likelihood alone.

<div class="bz-nowrap" markdown>

| Parameter | True value | Fisher | NUTS | emcee |
|:---|---:|:---|:---|:---|
| $\omega_\mathrm{cdm}$ | 0.12 | $0.137 \pm 0.012$ | $0.139 \pm 0.012$ | $0.139 \pm 0.013$ |
| $S_8$ | 0.8 | $0.797 \pm 0.004$ | $0.795 \pm 0.004$ | $0.795 \pm 0.005$ |
| $A_\mathrm{IA}$ | 0.5 | $0.66 \pm 0.10$ | $0.65 \pm 0.09$ | $0.65 \pm 0.09$ |

</div>

<figure markdown>
![Triangle plot of the three parameters: NUTS and emcee coincide, and the Fisher ellipses are close to them](../assets/examples/synthetic_triangle.webp){ width="640" loading=lazy }
<figcaption markdown>The 68% and 95% contours of each method. The grey lines mark the true parameters.</figcaption>
</figure>

The two samplers agree. The noise moves every result away from the truth, by up to 2 $\sigma$ in this draw. The Fisher
matrix gives similar errors from a single evaluation and its derivatives, but its contours are ellipses, while the
posterior stretches towards high $\omega_\mathrm{cdm}$ and low $S_8$.

## What each sampler costs

Successive samples of a chain resemble each other, so we count the **independent samples**: the number of unrelated
draws from the posterior that would tell as much.

<div class="bz-nowrap" markdown>

| Cost | NUTS | emcee |
|:---|---:|---:|
| Likelihood evaluations | 7,889, each with its gradient | 38,464 |
| Independent samples | 811 | 1,359 |
| Evaluations per independent sample | 10 | 28 |
| Largest Gelman–Rubin $\hat R$ | 1.003 | 1.009 |

</div>

NUTS needs about three times fewer evaluations for each independent sample, because the gradient tells it where to go.
Each of its evaluations costs more, so with three parameters either sampler is a good choice. The gradient matters more
as parameters are added: the [KiDS-1000](kids1000.md) analysis has twelve.

## Run it

The whole example is one notebook,
[synthetic.ipynb](https://github.com/amootoovaloo/boltzemu/blob/main/examples/synthetic/synthetic.ipynb), and needs no
data. From the root of the repository:

```bash
uv sync --inexact --extra examples
uv run --no-sync --with jupyterlab jupyter lab examples/synthetic/synthetic.ipynb
```

It takes about 20 minutes. The survey, the true parameters, the priors and the lengths of the chains are in the
settings, the second code cell.
