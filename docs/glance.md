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

## What is in it

- **Emulators of CLASS** for ΛCDM, massive neutrinos and $w_0 w_a$ dark energy, for cold dark matter and baryons or
  all matter, at $0 \le z \le 10$, with the growth factor from the growth equation. Corrections extend them to a
  neutrino mass hierarchy, one massive species and $N_\mathrm{eff}$; curvature and $T_\mathrm{CMB}$ need no
  training ([the cosmology](guide/cosmology.md)).
- **The CCL port** (`boltzemu.jaxccl`, also at the top level as `bp.<name>`): code written for CCL runs with `bp`
  in place of `ccl` ([observables](guide/observables.md)).
- **Your own emulators**, on your own box, from any source of $P(k, z)$ ([emulators](guide/emulators.md)).
- **Derivatives** of any observable with respect to any parameter, for Fisher forecasts and gradient-based
  samplers ([tutorials](tutorials/README.md)).

Every result is checked against CLASS, CCL or a brute-force calculation, and reported as a percentage error
([accuracy](guide/accuracy.md)). Two pages measure it afresh, with the speed of each code: the emulators
[against CLASS](tutorials/checks/01_against_class.ipynb), and the observables
[against CCL](tutorials/checks/02_against_ccl.ipynb), CCL's own tests and benchmarks included.
