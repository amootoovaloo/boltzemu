"""Power-spectrum summaries (CCL's power module): linear and nonlinear P(k), sigma(R), sigma8(a),
the growth factor normalised today, the growth rate and f sigma8.

As in CCL, these functions take the scale factor a; the spectrum is that of cosmo.matter ("cb" or
"total"). Pure JAX, so jit and grad apply.
"""

import jax
import jax.numpy as jnp

from boltzemu.constants import SIGMA8_K_MAX, SIGMA8_K_MIN, SIGMA8_N_K, SIGMA8_R
from boltzemu.cosmology import top_hat
from boltzemu.observables.halofit import nonlinear_power as _halofit


def _z(a):
    return 1 / jnp.atleast_1d(jnp.asarray(a, dtype=float)) - 1


def linear_power(cosmo, k, a):
    """Linear P(k, a) in Mpc^3, k in 1/Mpc. Shape (n_a, *k.shape)."""
    return cosmo.linear_power(k, _z(a))


def nonlinear_power(cosmo, k, a):
    """Nonlinear P(k, a) in Mpc^3 (halofit), k in 1/Mpc. Shape (n_a, *k.shape)."""
    return _halofit(cosmo, k, _z(a))


def sigma_r(cosmo, radius, a=1.0):
    """sigma(R, a) of the linear spectrum, top-hat radius R in Mpc. Shape (n_a, *R.shape)."""
    k = jnp.logspace(jnp.log10(SIGMA8_K_MIN), jnp.log10(SIGMA8_K_MAX), SIGMA8_N_K)
    radius = jnp.asarray(radius, dtype=float)
    p = linear_power(cosmo, k, a)                                            # (n_a, n_k)
    window = top_hat(k * radius[..., None]) ** 2                             # (*R.shape, n_k)
    integrand = k**3 / (2 * jnp.pi**2) * p.reshape((p.shape[0],) + (1,) * radius.ndim + (-1,)) * window
    return jnp.sqrt(jnp.trapezoid(integrand, jnp.log(k), axis=-1))


def sigma8(cosmo, a=1.0):
    """sigma(8 Mpc/h, a) of the linear spectrum. Shape (n_a,)."""
    return sigma_r(cosmo, SIGMA8_R / cosmo.h, a)


def sigma_v(cosmo, radius, a=1.0):
    """rms of the linear displacement in a top-hat sphere of radius R (Mpc), in Mpc:
    sigma_V^2 = (1 / 6 pi^2) int dk P(k) W(kR)^2. Shape (n_a, *R.shape)."""
    k = jnp.logspace(jnp.log10(SIGMA8_K_MIN), jnp.log10(SIGMA8_K_MAX), SIGMA8_N_K)
    radius = jnp.asarray(radius, dtype=float)
    p = linear_power(cosmo, k, a)
    window = top_hat(k * radius[..., None]) ** 2
    integrand = k / (6 * jnp.pi**2) * p.reshape((p.shape[0],) + (1,) * radius.ndim + (-1,)) * window
    return jnp.sqrt(jnp.trapezoid(integrand, jnp.log(k), axis=-1))


def k_nl(cosmo, a):
    """Nonlinear scale of Lagrangian perturbation theory, the inverse rms displacement,
    k_NL = [(1 / 6 pi^2) int dk P_lin(k)]^(-1/2), in 1/Mpc. Shape (n_a,)."""
    k = jnp.logspace(jnp.log10(SIGMA8_K_MIN), jnp.log10(SIGMA8_K_MAX), SIGMA8_N_K)
    p = linear_power(cosmo, k, a)
    return jnp.trapezoid(k * p / (6 * jnp.pi**2), jnp.log(k), axis=-1) ** -0.5


def growth_factor_unnorm(cosmo, a):
    """D(a) as the growth backend gives it, normalised to D = a deep in matter domination."""
    return cosmo.growth_factor(_z(a))


def growth_factor(cosmo, a):
    """D(a) / D(1)."""
    z = _z(a)
    return cosmo.growth_factor(z) / cosmo.growth_factor(jnp.zeros(1))[0]


def growth_rate(cosmo, a):
    """f(a) = d ln D / d ln a, by automatic differentiation of the growth backend (ode or pinn)."""

    def log_d(ln_a):
        return jnp.log(cosmo.growth_factor(jnp.atleast_1d(jnp.exp(-ln_a) - 1))[0])

    return jax.vmap(jax.grad(log_d))(jnp.log(jnp.atleast_1d(jnp.asarray(a, dtype=float))))


def fsigma8(cosmo, a):
    """f(a) sigma8(a)."""
    return growth_rate(cosmo, a) * sigma8(cosmo, a)
