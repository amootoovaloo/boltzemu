"""Exact growth factor in flat LCDM without radiation, equation (4) of plan.md.

    D(a) = (5 Omega_m / 2) E(a) int_0^a da' / [a' E(a')]^3,   normalised to D -> a as a -> 0.

Without radiation this is the exact solution of the growth equation; it is kept to test the ODE
solver (boltzemu.backends.growth.ode) with Omega_r = 0. The growth backends include radiation.

The integrand behaves like a'^(3/2) near zero; the substitution a' = a u^2 makes it smooth,
so a fixed Gauss-Legendre rule is accurate to machine precision.
"""

import jax.numpy as jnp
import numpy as np

from boltzemu.background import hubble_ratio
from boltzemu.constants import GROWTH_QUADRATURE_NODES

_NODES, _WEIGHTS = (jnp.asarray(v) for v in np.polynomial.legendre.leggauss(GROWTH_QUADRATURE_NODES))
_U = 0.5 * (_NODES + 1.0)            # Gauss-Legendre nodes mapped to [0, 1]
_W = 0.5 * _WEIGHTS


def growth_of_a(a, omega_m):
    """D(a) for an array of scale factors a."""
    a = jnp.atleast_1d(jnp.asarray(a, dtype=float))[:, None]
    a_prime = a * _U**2                                    # a' = a u^2, da' = 2 a u du
    integrand = 2.0 * a * _U / (a_prime * hubble_ratio(a_prime, omega_m)) ** 3
    integral = jnp.sum(_W * integrand, axis=1)
    return 2.5 * omega_m * hubble_ratio(a[:, 0], omega_m) * integral


def growth(cosmo, z):
    """D(z) for a Cosmology, without radiation."""
    return growth_of_a(1.0 / (1.0 + jnp.asarray(z, dtype=float)), cosmo.omega_m)
