r"""Power-spectrum summaries (CCL's power module).

The linear and nonlinear $P(k)$, $\sigma(R)$, $\sigma_8(a)$, the growth factor normalised today, the growth rate and
$f\sigma_8$. As in CCL, these functions take the scale factor $a$; the spectrum is that of `cosmo.matter` ("cb" or
"total"). Pure JAX, so `jit` and `grad` apply.
"""

import jax
import jax.numpy as jnp

from boltzemu.constants import SIGMA8
from boltzemu.cosmology import top_hat


def _z(a):
    return 1 / jnp.atleast_1d(jnp.asarray(a, dtype=float)) - 1


def linear_power(cosmo, k, a):
    r"""The linear matter power spectrum.

    Args:
        cosmo: The cosmology.
        k: Wavenumbers, $\mathrm{Mpc}^{-1}$.
        a: Scale factors.

    Returns:
        $P_\mathrm{lin}(k, a)$ in $\mathrm{Mpc}^3$, shaped (n_a, *k.shape).
    """
    return cosmo.linear_power(k, _z(a))


def nonlinear_power(cosmo, k, a):
    r"""The nonlinear matter power spectrum: the cosmology's `matter_power_spectrum` (halofit or an emulator).

    Args:
        cosmo: The cosmology.
        k: Wavenumbers, $\mathrm{Mpc}^{-1}$.
        a: Scale factors.

    Returns:
        $P_\mathrm{nl}(k, a)$ in $\mathrm{Mpc}^3$, shaped (n_a, *k.shape).
    """
    return cosmo.nonlinear_power(k, _z(a))


def sigma_r(cosmo, radius, a=1.0):
    r"""The rms of the linear density field in a top-hat sphere.

    Args:
        cosmo: The cosmology.
        radius: Radius $R$ of the sphere, Mpc.
        a: Scale factors.

    Returns:
        $\sigma(R, a)$, shaped (n_a, *R.shape).

    Notes:
        $$
        \sigma^2(R) = \int \frac{k^3 P_\mathrm{lin}(k)}{2\pi^2}\, W^2(kR)\, d\ln k, \qquad
        W(x) = \frac{3 (\sin x - x \cos x)}{x^3}.
        $$
    """
    k = jnp.logspace(jnp.log10(SIGMA8.k_min), jnp.log10(SIGMA8.k_max), SIGMA8.n_k)
    radius = jnp.asarray(radius, dtype=float)
    p = linear_power(cosmo, k, a)                                            # (n_a, n_k)
    window = top_hat(k * radius[..., None]) ** 2                             # (*R.shape, n_k)
    integrand = k**3 / (2 * jnp.pi**2) * p.reshape((p.shape[0],) + (1,) * radius.ndim + (-1,)) * window
    return jnp.sqrt(jnp.trapezoid(integrand, jnp.log(k), axis=-1))


def sigma8(cosmo, a=1.0):
    r"""$\sigma_8(a) = \sigma(8\, h^{-1}\mathrm{Mpc}, a)$ of the linear spectrum, shaped (n_a,)."""
    return sigma_r(cosmo, SIGMA8.radius / cosmo.h, a)


def sigma_v(cosmo, radius, a=1.0):
    r"""The rms of the linear displacement in a top-hat sphere of radius $R$ (Mpc), in Mpc.

    Notes:
        $$
        \sigma_V^2(R) = \frac{1}{6\pi^2} \int P_\mathrm{lin}(k)\, W^2(kR)\, dk.
        $$
    """
    k = jnp.logspace(jnp.log10(SIGMA8.k_min), jnp.log10(SIGMA8.k_max), SIGMA8.n_k)
    radius = jnp.asarray(radius, dtype=float)
    p = linear_power(cosmo, k, a)
    window = top_hat(k * radius[..., None]) ** 2
    integrand = k / (6 * jnp.pi**2) * p.reshape((p.shape[0],) + (1,) * radius.ndim + (-1,)) * window
    return jnp.sqrt(jnp.trapezoid(integrand, jnp.log(k), axis=-1))


def k_nl(cosmo, a):
    r"""The nonlinear scale of Lagrangian perturbation theory, the inverse rms displacement, in $\mathrm{Mpc}^{-1}$.

    Notes:
        $$
        k_\mathrm{NL} = \left[\frac{1}{6\pi^2} \int P_\mathrm{lin}(k)\, dk\right]^{-1/2}.
        $$
    """
    k = jnp.logspace(jnp.log10(SIGMA8.k_min), jnp.log10(SIGMA8.k_max), SIGMA8.n_k)
    p = linear_power(cosmo, k, a)
    return jnp.trapezoid(k * p / (6 * jnp.pi**2), jnp.log(k), axis=-1) ** -0.5


def growth_factor_unnorm(cosmo, a):
    r"""The growth factor as the growth backend gives it, normalised to $D = a$ deep in matter domination."""
    return cosmo.growth_factor(_z(a))


def growth_factor(cosmo, a):
    r"""The growth factor normalised today, $D(a)/D(1)$."""
    z = _z(a)
    return cosmo.growth_factor(z) / cosmo.growth_factor(jnp.zeros(1))[0]


def growth_rate(cosmo, a):
    r"""The growth rate $f(a) = d\ln D/d\ln a$, by automatic differentiation of the growth backend."""

    def log_d(ln_a):
        return jnp.log(cosmo.growth_factor(jnp.atleast_1d(jnp.exp(-ln_a) - 1))[0])

    return jax.vmap(jax.grad(log_d))(jnp.log(jnp.atleast_1d(jnp.asarray(a, dtype=float))))


def fsigma8(cosmo, a):
    r"""$f(a)\, \sigma_8(a)$, the amplitude that redshift-space distortions measure."""
    return growth_rate(cosmo, a) * sigma8(cosmo, a)
