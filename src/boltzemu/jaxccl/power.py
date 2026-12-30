r"""Power-spectrum summaries (CCL's power module).

The linear and nonlinear $P(k)$, $\sigma(R)$, $\sigma_8(a)$, the growth factor normalised today, the growth rate and
$f\sigma_8$. As in CCL, these functions take the scale factor $a$; the spectrum is that of `cosmo.matter` (`"cb"` or
`"total"`). Pure JAX, so `jit` and `grad` apply.
"""

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from boltzemu.constants import SIGMA8
from boltzemu.cosmology import top_hat


def _z(a):
    return 1 / jnp.atleast_1d(jnp.asarray(a, dtype=float)) - 1


def linear_power(cosmo, k: ArrayLike, a: ArrayLike):
    r"""The linear matter power spectrum.

    Args:
        cosmo: The cosmology.
        k: Wavenumbers, $\mathrm{Mpc}^{-1}$.
        a: Scale factors.

    Returns:
        $P_\mathrm{lin}(k, a)$ in $\mathrm{Mpc}^3$, shaped (n_a, *k.shape).
    """
    return cosmo._linear_power(k, _z(a))


def nonlinear_power(cosmo, k: ArrayLike, a: ArrayLike):
    r"""The nonlinear matter power spectrum: the cosmology's `matter_power_spectrum` (halofit or an emulator).

    Args:
        cosmo: The cosmology.
        k: Wavenumbers, $\mathrm{Mpc}^{-1}$.
        a: Scale factors.

    Returns:
        $P_\mathrm{nl}(k, a)$ in $\mathrm{Mpc}^3$, shaped (n_a, *k.shape).
    """
    return cosmo._nonlinear_power(k, _z(a))


def _spectrum(cosmo, k, a, power):
    """The linear spectrum (power None) or a spectrum of one's own `(k, a, cosmo)` at (k, a): (n_a, n_k)."""
    if power is None:
        return linear_power(cosmo, k, a)
    from boltzemu.cosmology import of_scale_factors  # noqa: PLC0415

    return of_scale_factors(power, cosmo, k, a)


def _over_window(values, k, radius):
    """The integral of values(a, k) W^2(k R) over ln k, (n_a, *R.shape), for values (n_a, n_k): one matrix product, the
    windows being the same at every scale factor."""
    steps = jnp.diff(jnp.log(k))
    weights = 0.5 * (jnp.pad(steps, (0, 1)) + jnp.pad(steps, (1, 0)))
    window = top_hat(k * radius[..., None]) ** 2 * weights  # (*R.shape, n_k)
    return jnp.moveaxis(jnp.tensordot(window, values, axes=(-1, -1)), -1, 0)


def sigma_r(cosmo, radius, a: ArrayLike = 1.0, power=None, k=None):
    r"""The rms of the linear density field in a top-hat sphere.

    Args:
        cosmo: The cosmology.
        radius: Radius $R$ of the sphere, Mpc.
        a: Scale factors.
        power: A spectrum of one's own in place of the linear one.
        k: The wavenumbers of the integral, $\mathrm{Mpc}^{-1}$ (`SIGMA8.k_grid` by default).

    Returns:
        $\sigma(R, a)$, shaped (n_a, *R.shape).

    Notes:
        $$
        \begin{gathered}
        \sigma^2(R) = \int \frac{k^3 P_\mathrm{lin}(k)}{2\pi^2}\, W^2(kR)\, d\ln k, \\
        W(x) = \frac{3 (\sin x - x \cos x)}{x^3}.
        \end{gathered}
        $$
    """
    k = jnp.asarray(SIGMA8.k_grid if k is None else k)
    radius = jnp.asarray(radius, dtype=float)
    p = _spectrum(cosmo, k, a, power)  # (n_a, n_k)
    return jnp.sqrt(_over_window(k**3 / (2 * jnp.pi**2) * p, k, radius))


def sigma8(cosmo, a: ArrayLike = 1.0, power=None):
    r"""$\sigma_8$ of the linear spectrum (or `power`) at $a$, shaped (n_a,).

    It is $\sigma(R, a)$ at $R = 8\, h^{-1}\mathrm{Mpc}$.
    """
    return sigma_r(cosmo, SIGMA8.radius / cosmo.h, a, power)


def sigma_v(cosmo, radius, a: ArrayLike = 1.0, power=None):
    r"""The rms of the linear displacement in a top-hat sphere of radius $R$ (Mpc), in Mpc.

    Notes:
        $$
        \sigma_V^2(R) = \frac{1}{6\pi^2} \int P_\mathrm{lin}(k)\, W^2(kR)\, dk.
        $$
    """
    k = jnp.asarray(SIGMA8.k_grid)
    radius = jnp.asarray(radius, dtype=float)
    p = _spectrum(cosmo, k, a, power)
    return jnp.sqrt(_over_window(k / (6 * jnp.pi**2) * p, k, radius))


def k_nl(cosmo, a: ArrayLike, power=None):
    r"""The nonlinear scale of Lagrangian perturbation theory, the inverse rms displacement, in $\mathrm{Mpc}^{-1}$.

    Notes:
        $$
        k_\mathrm{NL} = \left[\frac{1}{6\pi^2} \int P_\mathrm{lin}(k)\, dk\right]^{-1/2}.
        $$
    """
    k = jnp.asarray(SIGMA8.k_grid)
    p = _spectrum(cosmo, k, a, power)
    return jnp.trapezoid(k * p / (6 * jnp.pi**2), jnp.log(k), axis=-1) ** -0.5


def growth_factor_unnorm(cosmo, a: ArrayLike):
    r"""The growth factor as CCL defines it (the massive neutrinos cluster), with CCL's normalisation
    (`Cosmology.growth_factor_unnorm`)."""
    return cosmo.growth_factor_unnorm(jnp.atleast_1d(jnp.asarray(a, dtype=float)))


def growth_factor(cosmo, a: ArrayLike):
    r"""The growth factor as CCL defines it, normalised today, $D(a)/D(1)$."""
    z = _z(a)
    return cosmo._growth(z) / cosmo._growth(jnp.zeros(1))[0]


def growth_rate(cosmo, a: ArrayLike):
    r"""The growth rate $f(a) = d\ln D/d\ln a$ as CCL defines it, by automatic differentiation of the growth
    equation (with a tabulated growth, the table's $f$, as CCL's)."""
    if getattr(cosmo, "growth_table", None) is not None:
        return cosmo.growth_rate(jnp.atleast_1d(jnp.asarray(a, dtype=float)))

    def log_d(ln_a):
        return jnp.log(cosmo._growth(jnp.atleast_1d(jnp.exp(-ln_a) - 1))[0])

    return jax.vmap(jax.grad(log_d))(jnp.log(jnp.atleast_1d(jnp.asarray(a, dtype=float))))


def fsigma8(cosmo, a: ArrayLike):
    r"""$f(a)\, \sigma_8(a)$, the amplitude that redshift-space distortions measure."""
    return growth_rate(cosmo, a) * sigma8(cosmo, a)
