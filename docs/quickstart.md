# Quick start

## A cosmology and its spectrum

```python
import numpy as np
import boltzemu as bp

cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81,
                     transfer="emulator", growth="pinn")
k = np.geomspace(1e-4, 10, 200)               # 1/Mpc
p_lin = cosmo.linear_power(k, z=[0.0, 1.0])   # shape (2, 200), Mpc^3
p_nl = cosmo.nonlinear_power(k, z=0.5)        # halofit
```

`transfer="emulator"` and `growth="pinn"` use the shipped networks; `transfer="eisenstein_hu"` and `growth="ode"` are
analytic and numerical alternatives. Densities are physical, $\omega = \Omega h^2$; CCL's `Omega_c` and `Omega_b`
are accepted too.

## Beyond ΛCDM

```python
cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81,
                     m_nu=0.12, mass_split="normal",       # or n_massive_nu=3 for three equal masses
                     w0=-0.9, wa=-0.3, Omega_k=0.01, N_eff=3.2, T_CMB=2.7255,
                     transfer="emulator", growth="ode", matter="total")
```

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
                     transfer="emulator", growth="pinn")
    return bp.angular_cl(c, bp.WeakLensing(z, n_z), bp.WeakLensing(z, n_z), ell)

jacobian = jax.jacfwd(shear_spectrum)(0.12)     # exact, not finite differences
```
