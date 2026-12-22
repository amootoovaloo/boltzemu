# Quick start

## A cosmology and its spectrum

```python
import numpy as np
import boltzemu as bp

cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81,
                     transfer_function="emulator")
k = np.geomspace(1e-4, 10, 200)  # (1)!
p_lin = cosmo.linear_matter_power(k, [1.0, 0.5])  # (2)!
p_nl = cosmo.nonlin_matter_power(k, 0.5)  # (3)!
```

1. Wavenumbers in $\mathrm{Mpc}^{-1}$.
2. The linear $P(k, a)$ in $\mathrm{Mpc}^3$ at $a = 1$ and $0.5$ ($z = 0$ and 1), of shape (2, 200): one row per
   scale factor, as in CCL.
3. The nonlinear $P(k, a)$ at $z = 1$, from halofit on the linear spectrum: shaped like `k`.

`transfer_function="emulator"` uses the shipped emulators of CLASS; the default, `transfer_function="eisenstein_hu"`, is the
analytic fit. The growth factor comes from the growth equation (`growth="ode"`, the default), for every cosmology;
`growth="pinn"` swaps in the growth networks, about three times faster per call, for flat ΛCDM, equal neutrino
masses and $w_0 w_a$ only (for a likelihood called many times). Densities are physical, $\omega = \Omega h^2$;
CCL's `Omega_c` and `Omega_b` are accepted too. Every unit, input and output, is listed in
[units and conventions](guide/units.md): there is no $h$ in any of them.

## Beyond ΛCDM

```python
cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81,
                     m_nu=0.12, mass_split="normal",  # (1)!
                     w0=-0.9, wa=-0.3, Omega_k=0.01, Neff=3.2, T_CMB=2.7255,
                     transfer_function="emulator", matter="total")
```

1. A sum of masses split as in the normal hierarchy; or the default, `mass_split="equal"`, for three equal masses,
   as in CCL.

See [the cosmology](guide/cosmology.md) for what each parameter needs.

## Observables, with CCL's names

```python
z = np.linspace(0, 3, 300)
n_z = np.exp(-0.5 * ((z - 1.0) / 0.2) ** 2)
shear = bp.WeakLensingTracer(cosmo, dndz=(z, n_z))
ell = np.geomspace(10, 3000, 30)
cl = bp.angular_cl(cosmo, shear, shear, ell)
xi = bp.correlation(cosmo, ell=ell, C_ell=cl, theta=np.geomspace(0.01, 3, 20), type="GG+")
```

## Derivatives

```python
import jax

def shear_spectrum(omega_cdm):
    c = bp.Cosmology(omega_cdm=omega_cdm, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81,
                     transfer_function="emulator")
    return bp.angular_cl(c, bp.WeakLensing(z, n_z), bp.WeakLensing(z, n_z), ell)

jacobian = jax.jacfwd(shear_spectrum)(0.12)  # (1)!
```

1. The exact derivative of every $C_\ell$, by automatic differentiation: no finite differences.
