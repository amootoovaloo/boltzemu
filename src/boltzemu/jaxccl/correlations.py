r"""Correlation functions (CCL's correlations module): angular, from $C_\ell$, and three-dimensional, from $P(k)$.

**Angular** (flat sky, as CCL's Bessel method), $\theta$ in degrees:

$$
\xi(\theta) = \sum_\ell \frac{\ell}{2\pi} C_\ell\, J_n(\ell\theta),
$$

with $n = 0$ for `"NN"` ($w(\theta)$) and `"GG+"` ($\xi_+$), $n = 2$ for `"NG"` ($\gamma_t$) and $n = 4$ for `"GG-"`
($\xi_-$). As in CCL, $C_\ell$ is interpolated by Akima's method through the multipoles given, held at its first
value below them and continued above them as the power law of its last two values, and the sum runs over every
integer $\ell$ up to CCL's `ELL_MAX_CORR` (60000, `spline_params`), or up to the largest multipole given if that is
beyond it (where CCL would ignore the rest): the integral of CCL's Bessel method, whose
integrand oscillates over at least 70 multipoles at the angles of interest ($\theta \le 5°$). For `"NN"` the full-sky
Legendre sum is available too. The weights do not depend
on cosmology: they are computed once with scipy, and the sum is a matrix product in JAX, so derivatives with respect
to $C_\ell$, and through it every parameter, are exact.

**Three-dimensional**, $r$ in Mpc:

$$
\begin{gathered}
\xi(r) = \int \frac{k^2\, dk}{2\pi^2} P(k)\, j_0(kr), \\
\xi_\ell(r) = (-1)^{\ell/2} \int \frac{k^2\, dk}{2\pi^2} P_\ell(k)\, j_\ell(kr),
\end{gathered}
$$

for $\ell = 0, 2, 4$ of the Kaiser spectrum $(1 + \beta\mu^2)^2 P(k)$:

$$
P_0 = \left(1 + \frac{2\beta}{3} + \frac{\beta^2}{5}\right) P, \qquad
P_2 = \left(\frac{4\beta}{3} + \frac{4\beta^2}{7}\right) P, \qquad
P_4 = \frac{8\beta^2}{35} P.
$$

The $k$ integrals use FFTLog (Hamilton 2000): $k^3 P(k)\, k^{-q}$ on `FFTLOG.n` log-spaced $k$, zero-padded on both
sides, is expanded in powers $k^{i\eta_m}$, each of which has the exact transform

$$
\begin{gathered}
\int_0^\infty t^{s-1} j_\ell(t)\, dt = 2^{s-2} \sqrt{\pi}\, \frac{\Gamma\left(\frac{\ell + s}{2}\right)}
{\Gamma\left(\frac{3 + \ell - s}{2}\right)}, \\
s = q + i\eta_m.
\end{gathered}
$$

It does not depend on cosmology and is computed once with scipy. The result, on the reciprocal $r$ grid, is
interpolated linearly in $\ln r$.
"""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from scipy import special

from boltzemu.constants import FFTLOG
from boltzemu.jaxccl.pk2d import of_scale_factors
from boltzemu.jaxccl.power import linear_power, nonlinear_power

ORDERS = {"NN": 0, "GG+": 0, "NG": 2, "GG-": 4}
# NumPy, as every fixed grid and cached table: a jnp array made inside jit is traced, and a cache would keep the tracer
FFTLOG_GRID = np.logspace(np.log10(FFTLOG.k_min), np.log10(FFTLOG.k_max), FFTLOG.n)
_K = FFTLOG_GRID


@lru_cache(maxsize=32)
def _weights(theta_deg, order, ell_max, method):
    theta = np.radians(np.asarray(theta_deg))
    ell = np.arange(ell_max + 1)
    if method == "legendre":
        weights = (2 * ell + 1) / (4 * np.pi) * special.eval_legendre(ell[None, :], np.cos(theta)[:, None])
    else:
        weights = ell / (2 * np.pi) * special.jv(order, ell[None, :] * theta[:, None])
    return weights


def angular_correlation(ell: ArrayLike, cl, theta: ArrayLike, kind="NN", method="bessel"):
    r"""The angular correlation function from an angular power spectrum (module docstring).

    Args:
        ell: Multipoles, increasing.
        cl: $C_\ell$ at those multipoles.
        theta: Angles, degrees.
        kind: `"NN"` (clustering), `"NG"` (galaxy-galaxy lensing, $\gamma_t$), `"GG+"` or `"GG-"` (cosmic shear).
        method: `"bessel"` (flat sky) or, for `"NN"`, `"legendre"` (full sky).

    Returns:
        $\xi(\theta)$, shaped like `theta`.
    """
    if method == "legendre" and kind != "NN":
        raise ValueError("the Legendre sum is implemented for 'NN' only")
    ell = np.asarray(ell, dtype=float)
    ell_max = max(int(_ell_max_corr()), int(ell.max()))  # CCL's, or the largest multipole given if beyond it
    values = _extended(ell, jnp.asarray(cl, dtype=float), np.arange(ell_max + 1, dtype=float))
    theta = tuple(np.atleast_1d(np.asarray(theta, dtype=float)).tolist())
    return jnp.asarray(_weights(theta, ORDERS[kind], ell_max, method)) @ values


def _ell_max_corr():
    """CCL's ELL_MAX_CORR, the largest multipole of the angular correlation functions (`spline_params`)."""
    from boltzemu.jaxccl.compat import spline_params  # noqa: PLC0415

    return spline_params.ELL_MAX_CORR


def _extended(ell, cl, at):
    """C_ell at the multipoles `at`, as CCL's spline of it: Akima's interpolation inside the multipoles given, the first
    value below them, the power law of the last two values above them."""
    from boltzemu.interpolation import akima  # noqa: PLC0415

    inside = akima(ell, cl, np.clip(at, ell[0], ell[-1]))
    slope = jnp.log(cl[-1] / cl[-2]) / np.log(ell[-1] / ell[-2])
    above = cl[-1] * (np.maximum(at, ell[-1]) / ell[-1]) ** slope
    return jnp.where(at <= ell[0], cl[0], jnp.where(at > ell[-1], above, inside))


@lru_cache(maxsize=8)
def _fftlog_kernel(order, q, n, step):
    """U_m = int t^(s_m - 1) j_order(t) dt, s_m = q + i eta_m, eta_m = 2 pi m / (n step), in FFT order."""
    m = np.fft.fftfreq(n) * n
    s = q + 2j * np.pi * m / (n * step)
    log_gamma_ratio = special.loggamma((order + s) / 2) - special.loggamma((3 + order - s) / 2)
    u = 2 ** (s - 2) * np.sqrt(np.pi) * np.exp(log_gamma_ratio)
    u[n // 2] = u[n // 2].real  # Nyquist term: keep the result real
    return u


def hankel(p, r: ArrayLike, order):
    r"""The Hankel transform by FFTLog, for $p$ on the FFTLog grid, (n_a, n_k): (n_a, n_r).

    $$
    \int \frac{k^2\, dk}{2\pi^2}\, p(k)\, j_n(kr).
    $$
    """
    n, pad = FFTLOG.n, FFTLOG.n // 2
    step = float(np.log(_K[1] / _K[0]))
    a = (_K**3 / (2 * jnp.pi**2))[None, :] * p * _K[None, :] ** -FFTLOG.bias
    a = jnp.pad(a, ((0, 0), (pad, pad)))
    size = n + 2 * pad
    k0 = float(_K[0]) * np.exp(-pad * step)
    r0 = 1 / (k0 * np.exp((size - 1) * step))  # r grid: reciprocal of the (padded) k grid
    m = np.fft.fftfreq(size) * size
    phase = jnp.asarray(np.exp(-1j * 2 * np.pi * m / (size * step) * np.log(k0 * r0)))
    kernel = jnp.asarray(_fftlog_kernel(order, FFTLOG.bias, size, step))
    coefficients = jnp.fft.fft(a, axis=-1) / size * phase[None, :] * kernel[None, :]
    r_grid = r0 * np.exp(np.arange(size) * step)
    g = jnp.real(jnp.fft.fft(coefficients, axis=-1)) * jnp.asarray(r_grid) ** -FFTLOG.bias
    ln_r = jnp.log(jnp.asarray(r, dtype=float))
    return jax.vmap(lambda row: jnp.interp(ln_r, jnp.log(jnp.asarray(r_grid)), row))(g)


def _power(cosmo, k, a, nonlinear, power=None):
    if power is not None:
        return of_scale_factors(power, cosmo, k, a)
    return nonlinear_power(cosmo, k, a) if nonlinear else linear_power(cosmo, k, a)


def correlation_3d(cosmo, r: ArrayLike, a: ArrayLike, nonlinear=True, power=None):
    r"""The three-dimensional correlation function of the spectrum of `cosmo.matter`.

    Args:
        cosmo: The cosmology.
        r: Separations, Mpc.
        a: Scale factors.
        nonlinear: Halofit (True) or the linear spectrum (False).
        power: A spectrum of one's own in place of either, a `Pk2D` or a function `(k, a, cosmo)`, as for
            `angular_cl`.

    Returns:
        $\xi(r, a)$, shaped (n_a, n_r).

    Notes:
        $$
        \xi(r, a) = \int \frac{k^2\, dk}{2\pi^2}\, P(k, a)\, j_0(kr).
        $$
    """
    r = jnp.atleast_1d(jnp.asarray(r, dtype=float))
    return hankel(_power(cosmo, _K, a, nonlinear, power), r, 0)


def correlation_multipole(cosmo, r: ArrayLike, a: ArrayLike, beta, ell: ArrayLike, nonlinear=True, power=None):
    r"""A multipole of the Kaiser redshift-space correlation function (module docstring).

    Args:
        cosmo: The cosmology.
        r: Separations, Mpc.
        a: Scale factors.
        beta: $\beta = f/b$; the result is of $P$ itself, without $b^2$, as in CCL.
        ell: 0, 2 or 4.
        nonlinear: As for `correlation_3d`.
        power: As for `correlation_3d`.

    Returns:
        $\xi_\ell(r)$, shaped (n_a, n_r).
    """
    if ell not in (0, 2, 4):
        raise ValueError("ell must be 0, 2 or 4")
    r = jnp.atleast_1d(jnp.asarray(r, dtype=float))
    return _multipole(_power(cosmo, _K, a, nonlinear, power), r, beta, ell)


def _multipole(p, r, beta, ell):
    """`correlation_multipole` for the spectrum p on the FFTLog grid, (n_a, n_k)."""
    factors = {0: 1 + 2 * beta / 3 + beta**2 / 5, 2: 4 * beta / 3 + 4 * beta**2 / 7, 4: 8 * beta**2 / 35}
    return (-1) ** (ell // 2) * factors[ell] * hankel(p, r, ell)


def correlation_3d_rsd(cosmo, r: ArrayLike, a: ArrayLike, mu, beta, nonlinear=True, power=None):
    r"""The redshift-space correlation function $\xi(r, \mu)$ of the Kaiser model:

    $$
    \xi(r, \mu) = \sum_{\ell = 0, 2, 4} \xi_\ell(r)\, \mathcal{P}_\ell(\mu).
    $$


    `mu` is a number or an array broadcast with `r`; the result has shape (n_a, *r.shape).
    """
    r = jnp.asarray(r, dtype=float)
    mu = jnp.broadcast_to(jnp.asarray(mu, dtype=float), r.shape)
    legendre = {0: jnp.ones_like(mu), 2: (3 * mu**2 - 1) / 2, 4: (35 * mu**4 - 30 * mu**2 + 3) / 8}
    p = _power(cosmo, _K, a, nonlinear, power)  # one spectrum for the three multipoles
    total = 0.0
    for ell, p_ell in legendre.items():
        xi = _multipole(p, r.ravel(), beta, ell)  # (n_a, n_r)
        total = total + xi.reshape((-1,) + r.shape) * p_ell
    return total


def correlation_3d_rsd_avgmu(cosmo, r: ArrayLike, a: ArrayLike, beta, nonlinear=True, power=None):
    r"""$\xi(r)$ of the Kaiser model averaged over $\mu$, the monopole; shape (n_a, n_r)."""
    return correlation_multipole(cosmo, r, a, beta, 0, nonlinear, power)


def correlation_pi_sigma(cosmo, pi, sigma, a: ArrayLike, beta, nonlinear=True, power=None):
    r"""$\xi(\pi, \sigma)$ of the Kaiser model, along and across the line of sight:

    $$
    \xi(\pi, \sigma) = \xi\left(r = \sqrt{\pi^2 + \sigma^2},\ \mu = \pi/r\right).
    $$


    `pi` and `sigma` broadcast; the result has shape (n_a, *broadcast shape).
    """
    pi, sigma = jnp.broadcast_arrays(jnp.asarray(pi, dtype=float), jnp.asarray(sigma, dtype=float))
    r = jnp.sqrt(pi**2 + sigma**2)
    return correlation_3d_rsd(cosmo, r, a, pi / r, beta, nonlinear, power)
