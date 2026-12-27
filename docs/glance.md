# Quick glance

**Differentiable cosmology in JAX.** boltzemu gives the linear matter power spectrum from neural networks trained on
CLASS, and on top of it what the Core Cosmology Library (CCL) is used for: distances, halofit, angular power
spectra, correlation functions, the halo model and covariances. Everything is written in JAX, so `jit`, `vmap` and
`grad` apply to every parameter.

```python
import boltzemu as bp

cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81,
                     transfer_function="emulator")
pk = cosmo.linear_matter_power(k, a)  # (1)!
cl = bp.angular_cl(cosmo, shear, shear, ell)  # (2)!
```

1. The linear $P(k, a)$ in $\mathrm{Mpc}^3$, for $k$ in $\mathrm{Mpc}^{-1}$ and the scale factor $a$, as in CCL.
2. CCL's names and signatures: code written for CCL runs with `bp` in place of `ccl`.

<div class="grid cards bz-cards bz-stats" markdown>

-   :material-bullseye-arrow:{ .lg .middle } __0.01% to 0.1% from CLASS__

    ---

    The linear power spectrum, across the emulators' priors and $0 \le z \le 10$.

-   :material-speedometer:{ .lg .middle } __100 to 300 times faster__

    ---

    than a CLASS run, once compiled; 1.5 to 50 times faster than CCL.

-   :material-function-variant:{ .lg .middle } __Differentiable__

    ---

    Exact derivatives of every observable in every parameter, for forecasts and samplers.

-   :material-check-decagram:{ .lg .middle } __CCL's code runs as written__

    ---

    CCL's own example notebooks run on boltzemu with only their imports changed, and agree with CCL.

</div>

<figure markdown>
![boltzemu's linear power spectrum at z = 0, 1, 2 and 5, dotted, over CLASS's, solid: the curves coincide](assets/glance_pk_light.svg#only-light){ width="640" }
![boltzemu's linear power spectrum at z = 0, 1, 2 and 5, dotted, over CLASS's, solid: the curves coincide](assets/glance_pk_dark.svg#only-dark){ width="640" }
<figcaption>The linear power spectrum at four redshifts: boltzemu, dotted, over a fresh CLASS run.</figcaption>
</figure>

## What is in it

<div class="grid cards bz-cards bz-links" markdown>

-   :material-chart-bell-curve-cumulative:{ .lg .middle } __Emulators of CLASS__

    ---

    ΛCDM, massive neutrinos and $w_0 w_a$ dark energy, at $0 \le z \le 10$, with corrections for neutrino
    hierarchies and $N_\mathrm{eff}$; curvature and $T_\mathrm{CMB}$ need no training.

    [:octicons-arrow-right-24: The cosmology](guide/cosmology.md)

-   :material-telescope:{ .lg .middle } __CCL in JAX__

    ---

    Distances, halofit and HMcode, angular spectra, correlations, the halo model, covariances: code written for
    CCL runs with `bp` in place of `ccl`.

    [:octicons-arrow-right-24: CCL's examples](tutorials/ccl_examples/01_distances.ipynb)

-   :material-hammer-wrench:{ .lg .middle } __Your own emulators__

    ---

    On your own box, from CLASS or any source of $P(k, z)$, built and checked as a whole.

    [:octicons-arrow-right-24: Emulators](guide/emulators.md)

-   :material-sigma:{ .lg .middle } __Derivatives__

    ---

    Of any observable with respect to any parameter, in one call, for Fisher forecasts and gradient-based
    samplers.

    [:octicons-arrow-right-24: Inference](tutorials/inference/01_derivatives.ipynb)

</div>

Every result is checked against CLASS, CCL or a brute-force calculation, and reported as a percentage error
([accuracy](guide/accuracy.md)). Two pages measure it afresh, with the speed of each code: the emulators
[against CLASS](tutorials/checks/01_against_class.ipynb), and the observables
[against CCL](tutorials/checks/02_against_ccl.ipynb), CCL's own tests and benchmarks included.
