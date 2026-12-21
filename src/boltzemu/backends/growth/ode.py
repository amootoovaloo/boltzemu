"""Growth factor with radiation: the reference solution of the growth equation (3) of plan.md.

In x = ln a, with primes d/dx,

    D'' + (2 + d ln H / d ln a) D' - 3/2 Omega_cb(a) D = 0,

with the full expansion history of background.Expansion (radiation, massive neutrinos, dark
energy); in modified gravity the source is multiplied by 1 + mu(a) (boltzemu.modified_gravity).
Only cold dark matter and baryons cluster: for massive neutrinos this is the growth on
scales well below their free-streaming length (scale-independent). clustering="matter" lets the massive
neutrinos cluster too (source 3/2 Omega_m(a), their full density counted, as in CCL): the growth on scales
well above the free-streaming length, which the ISW effect probes. It starts at
GROWTH_ODE_A_INITIAL, deep in radiation domination, on the growing mode of the matter-radiation era
(Meszaros), D = a + 2 a_eq / 3, a_eq = Omega_rel / Omega_cb (all relativistic species at that time),
which tends to D = a in matter domination
(before Lambda). Integrated with a fixed-step RK4 in JAX, so jit and grad apply; D at any a is
interpolated (cubic Hermite) from the stored trajectory.
"""

import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.background import Expansion
from boltzemu.constants import GROWTH_ODE_A_INITIAL, GROWTH_ODE_STEPS

_X = jnp.linspace(np.log(GROWTH_ODE_A_INITIAL), 0.0, GROWTH_ODE_STEPS + 1)


CLUSTERING = ("cb", "matter")


def _rhs(x, y, expansion, clustering="cb"):
    a = jnp.exp(x)
    growth, growth_prime = y                                  # D and dD/dln a
    omega = expansion.omega_cb_of_a(a) if clustering == "cb" else expansion.omega_matter_of_a(a)
    source = 1.5 * omega * expansion.growth_source(a)
    return jnp.stack([growth_prime, -(2 + expansion.dlnh_dlna(a)) * growth_prime + source * growth])


def trajectory(omega_m, omega_r, expansion=None, clustering="cb"):
    """D and dD/dln a on the grid _X (flat LCDM from omega_m and omega_r, or a general expansion); clustering
    "cb" (cold dark matter and baryons) or "matter" (with the massive neutrinos)."""
    if clustering not in CLUSTERING:
        raise ValueError(f"clustering must be one of {CLUSTERING}")
    expansion = Expansion(omega_cb=omega_m, omega_r=omega_r) if expansion is None else expansion
    a0 = jnp.exp(_X[0])
    # at a0 massive neutrinos are still relativistic: they count as radiation for the initial growing mode
    relativistic = expansion.omega_r + expansion.omega_nu(a0) * a0**4
    a_eq = relativistic / expansion.omega_cb
    y0 = jnp.stack([a0 + 2 * a_eq / 3, a0])
    step = _X[1] - _X[0]

    def rk4(y, x):
        k1 = _rhs(x, y, expansion, clustering)
        k2 = _rhs(x + step / 2, y + step / 2 * k1, expansion, clustering)
        k3 = _rhs(x + step / 2, y + step / 2 * k2, expansion, clustering)
        k4 = _rhs(x + step, y + step * k3, expansion, clustering)
        y_next = y + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return y_next, y_next

    _, ys = jax.lax.scan(rk4, y0, _X[:-1])
    return jnp.concatenate([y0[None], ys])


def growth_of_a(a, omega_m, omega_r, expansion=None, clustering="cb"):
    """D(a) for an array of scale factors a (cubic Hermite interpolation in ln a); clustering as for trajectory."""
    ys = trajectory(omega_m, omega_r, expansion, clustering)
    x = jnp.log(jnp.atleast_1d(jnp.asarray(a, dtype=float)))
    step = _X[1] - _X[0]
    i = jnp.clip(((x - _X[0]) / step).astype(int), 0, GROWTH_ODE_STEPS - 1)
    t = (x - _X[i]) / step
    left, right = ys[i, 0], ys[i + 1, 0]                      # D at the grid points around x
    slope_left, slope_right = ys[i, 1] * step, ys[i + 1, 1] * step
    return ((2 * t**3 - 3 * t**2 + 1) * left + (t**3 - 2 * t**2 + t) * slope_left
            + (-2 * t**3 + 3 * t**2) * right + (t**3 - t**2) * slope_right)


def growth_rate(a, omega_m, omega_r, expansion=None):
    """f = d ln D / d ln a for an array of scale factors (derivative of the interpolated solution)."""

    def log_d(x):
        return jnp.log(growth_of_a(jnp.exp(x), omega_m, omega_r, expansion)[0])

    return jax.vmap(jax.grad(log_d))(jnp.log(jnp.atleast_1d(jnp.asarray(a, dtype=float))))


def rate_of_a(a, expansion, clustering="cb"):
    """f = d ln D / d ln a for an array of scale factors from one integration: D'/D of the trajectory,
    interpolated in ln a (cheaper than growth_rate for many a)."""
    ys = trajectory(None, None, expansion, clustering)
    x = jnp.log(jnp.atleast_1d(jnp.asarray(a, dtype=float)))
    return jnp.interp(x, _X, ys[:, 1] / ys[:, 0])


def growth(cosmo, z):
    """D(z) for a Cosmology, with its full expansion history."""
    return growth_of_a(1.0 / (1.0 + jnp.asarray(z, dtype=float)), None, None, cosmo.expansion)
