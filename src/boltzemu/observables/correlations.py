"""Correlation functions (CCL's correlations module): angular, from C_ell, and three-dimensional, from P(k).

Angular (flat sky, as CCL's Bessel method), theta in degrees:

    xi(theta) = sum_ell ell / (2 pi) C_ell J_n(ell theta),   n = 0 for "NN" (w(theta)) and "GG+" (xi_+),
                                                             n = 2 for "NG" (gamma_t), n = 4 for "GG-" (xi_-),

summed over every integer ell up to the largest ell given, with C_ell interpolated linearly in ln ell
(zero below the smallest ell given). For "NN" the full-sky Legendre sum is available too. The Bessel
(or Legendre) weights do not depend on cosmology: they are computed once with scipy, and the sum is a
matrix product in JAX, so derivatives with respect to C_ell (and through it, every parameter) are
exact.

Three-dimensional, r in Mpc:

    xi(r) = int dk k^2 / (2 pi^2) P(k) j_0(kr),
    xi_l(r) = (-1)^(l/2) int dk k^2 / (2 pi^2) P_l(k) j_l(kr),  l = 0, 2, 4, for the Kaiser spectrum
    (1 + beta mu^2)^2 P(k): P_0 = (1 + 2 beta / 3 + beta^2 / 5) P, P_2 = (4 beta / 3 + 4 beta^2 / 7) P,
    P_4 = 8 beta^2 / 35 P.

The k integrals use FFTLog (Hamilton 2000): k^3 P(k) k^-q on FFTLOG_N log-spaced k from FFTLOG_K_MIN to
FFTLOG_K_MAX, zero-padded on both sides, is expanded in powers k^(i eta_m); each power has the exact
transform int t^(s-1) j_l(t) dt = 2^(s-2) sqrt(pi) Gamma((l+s)/2) / Gamma((3+l-s)/2), s = q + i eta_m,
which does not depend on cosmology and is computed once with scipy. The result, on the reciprocal r
grid, is interpolated linearly in ln r.
"""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from scipy import special

from boltzemu.constants import FFTLOG_BIAS, FFTLOG_K_MAX, FFTLOG_K_MIN, FFTLOG_N
from boltzemu.observables.power import linear_power, nonlinear_power

ORDERS = {"NN": 0, "GG+": 0, "NG": 2, "GG-": 4}
FFTLOG_GRID = jnp.logspace(np.log10(FFTLOG_K_MIN), np.log10(FFTLOG_K_MAX), FFTLOG_N)
_K = FFTLOG_GRID


@lru_cache(maxsize=32)
def _weights(theta_deg, order, ell_max, method):
    theta = np.radians(np.asarray(theta_deg))
    ell = np.arange(ell_max + 1)
    if method == "legendre":
        weights = (2 * ell + 1) / (4 * np.pi) * special.eval_legendre(ell[None, :], np.cos(theta)[:, None])
    else:
        weights = ell / (2 * np.pi) * special.jv(order, ell[None, :] * theta[:, None])
    return jnp.asarray(weights)


def angular_correlation(ell, cl, theta, kind="NN", method="bessel"):
    """Angular correlation function at theta (degrees) from C_ell given at ell (increasing).

    kind: "NN" (clustering), "NG" (galaxy-galaxy lensing, gamma_t), "GG+" or "GG-" (cosmic shear).
    method: "bessel" (flat sky) or, for "NN", "legendre" (full sky)."""
    if method == "legendre" and kind != "NN":
        raise ValueError("the Legendre sum is implemented for 'NN' only")
    ell = np.asarray(ell, dtype=float)
    ell_max = int(ell.max())
    integers = jnp.arange(ell_max + 1, dtype=float)
    ln_ell = np.log(ell)
    values = jnp.interp(jnp.log(jnp.maximum(integers, 1e-30)), ln_ell, jnp.asarray(cl, dtype=float))
    values = jnp.where(integers >= ell.min(), values, 0.0)
    theta = tuple(np.atleast_1d(np.asarray(theta, dtype=float)).tolist())
    return _weights(theta, ORDERS[kind], ell_max, method) @ values


@lru_cache(maxsize=8)
def _fftlog_kernel(order, q, n, step):
    """U_m = int t^(s_m - 1) j_order(t) dt, s_m = q + i eta_m, eta_m = 2 pi m / (n step), in FFT order."""
    m = np.fft.fftfreq(n) * n
    s = q + 2j * np.pi * m / (n * step)
    log_gamma_ratio = special.loggamma((order + s) / 2) - special.loggamma((3 + order - s) / 2)
    u = 2 ** (s - 2) * np.sqrt(np.pi) * np.exp(log_gamma_ratio)
    u[n // 2] = u[n // 2].real                                         # Nyquist term: keep the result real
    return jnp.asarray(u)


def hankel(p, r, order):
    """int dk k^2 / (2 pi^2) p(k) j_order(kr) by FFTLog, for p on _K (shape (n_a, n_k)): shape (n_a, n_r)."""
    n, pad = FFTLOG_N, FFTLOG_N // 2
    step = float(np.log(_K[1] / _K[0]))
    a = (_K**3 / (2 * jnp.pi**2))[None, :] * p * _K[None, :] ** -FFTLOG_BIAS
    a = jnp.pad(a, ((0, 0), (pad, pad)))
    size = n + 2 * pad
    k0 = float(_K[0]) * np.exp(-pad * step)
    r0 = 1 / (k0 * np.exp((size - 1) * step))                         # r grid: reciprocal of the (padded) k grid
    m = np.fft.fftfreq(size) * size
    phase = jnp.asarray(np.exp(-1j * 2 * np.pi * m / (size * step) * np.log(k0 * r0)))
    kernel = _fftlog_kernel(order, FFTLOG_BIAS, size, step)
    coefficients = jnp.fft.fft(a, axis=-1) / size * phase[None, :] * kernel[None, :]
    r_grid = r0 * np.exp(np.arange(size) * step)
    g = jnp.real(jnp.fft.fft(coefficients, axis=-1)) * jnp.asarray(r_grid) ** -FFTLOG_BIAS
    ln_r = jnp.log(jnp.asarray(r, dtype=float))
    return jax.vmap(lambda row: jnp.interp(ln_r, jnp.log(jnp.asarray(r_grid)), row))(g)


def _power(cosmo, k, a, nonlinear, power=None):
    if power is not None:
        return power(cosmo, k, 1 / jnp.atleast_1d(jnp.asarray(a, dtype=float)) - 1)
    return nonlinear_power(cosmo, k, a) if nonlinear else linear_power(cosmo, k, a)


def correlation_3d(cosmo, r, a, nonlinear=True, power=None):
    """xi(r, a) of the spectrum of cosmo.matter, r in Mpc. Shape (n_a, n_r). power: a function
    (cosmo, k, z) -> P(k, z) in place of halofit or the linear spectrum (as for cells.angular_cl)."""
    r = jnp.atleast_1d(jnp.asarray(r, dtype=float))
    return hankel(_power(cosmo, _K, a, nonlinear, power), r, 0)


def correlation_multipole(cosmo, r, a, beta, ell, nonlinear=True, power=None):
    """Multipole ell (0, 2 or 4) of the Kaiser redshift-space correlation function, beta = f / b
    (of P itself, without b^2, as in CCL). Shape (n_a, n_r). power: as for correlation_3d."""
    factors = {0: 1 + 2 * beta / 3 + beta**2 / 5, 2: 4 * beta / 3 + 4 * beta**2 / 7, 4: 8 * beta**2 / 35}
    if ell not in factors:
        raise ValueError("ell must be 0, 2 or 4")
    r = jnp.atleast_1d(jnp.asarray(r, dtype=float))
    return (-1) ** (ell // 2) * factors[ell] * hankel(_power(cosmo, _K, a, nonlinear, power), r, ell)


def correlation_3d_rsd(cosmo, r, a, mu, beta, nonlinear=True, power=None):
    """xi(r, mu) of the Kaiser model, sum over ell = 0, 2, 4 of xi_ell(r) P_ell(mu); mu a number or an array
    broadcast with r. Shape (n_a, *r.shape)."""
    r = jnp.asarray(r, dtype=float)
    mu = jnp.broadcast_to(jnp.asarray(mu, dtype=float), r.shape)
    legendre = {0: jnp.ones_like(mu), 2: (3 * mu**2 - 1) / 2, 4: (35 * mu**4 - 30 * mu**2 + 3) / 8}
    total = 0.0
    for ell, p_ell in legendre.items():
        xi = correlation_multipole(cosmo, r.ravel(), a, beta, ell, nonlinear, power)        # (n_a, n_r)
        total = total + xi.reshape((-1,) + r.shape) * p_ell
    return total


def correlation_3d_rsd_avgmu(cosmo, r, a, beta, nonlinear=True, power=None):
    """xi(r) of the Kaiser model averaged over mu: the monopole. Shape (n_a, n_r)."""
    return correlation_multipole(cosmo, r, a, beta, 0, nonlinear, power)


def correlation_pi_sigma(cosmo, pi, sigma, a, beta, nonlinear=True, power=None):
    """xi(pi, sigma) = xi(r = sqrt(pi^2 + sigma^2), mu = pi / r) of the Kaiser model; pi and sigma broadcast.
    Shape (n_a, *broadcast shape)."""
    pi, sigma = jnp.broadcast_arrays(jnp.asarray(pi, dtype=float), jnp.asarray(sigma, dtype=float))
    r = jnp.sqrt(pi**2 + sigma**2)
    return correlation_3d_rsd(cosmo, r, a, pi / r, beta, nonlinear, power)
