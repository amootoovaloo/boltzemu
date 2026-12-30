r"""Nonlinear matter power spectrum: halofit (Takahashi et al. 2012) with the massive-neutrino corrections of Bird
et al. (2012), as CCL (`src/ccl_halofit.c`) and CAMB write it. CLASS (`external/Halofit/halofit.c`) differs only in
the halo term of the neutrinos (below).

Everything starts from the linear spectrum at each redshift, in its dimensionless form

$$
\Delta^2_\mathrm{L}(k) = \frac{k^3 P_\mathrm{L}(k)}{2\pi^2}.
$$

- **The nonlinear scale** $k_\sigma = 1/R$ is where

    $$
    \sigma^2(R) = \int \Delta^2_\mathrm{L}(k)\, e^{-k^2 R^2}\, d\ln k = 1.
    $$

    A fixed set of radii brackets it and a few Newton steps in $\ln R$ reach it; its derivatives follow from the
    implicit function theorem. The effective index and the curvature of $\ln \sigma^2$ are

    $$
    n_\mathrm{eff} = -3 + \frac{s_2}{s_1}, \qquad C = \frac{s_2^2}{s_1^2} + \frac{s_3}{s_1},
    $$

    with $s_1 = \sigma^2(R)$, and $s_2$, $s_3$ the same integral with the extra factors $2x^2$ and
    $4x^2(1 - x^2)$, $x = kR$.

- **The nonlinear spectrum** $\Delta^2_\mathrm{NL} = \Delta^2_\mathrm{Q} + \Delta^2_\mathrm{H}$ is the sum of the
    quasi-linear and halo terms of Takahashi's fit. They take $\Omega_m(z)$ and $\Omega_\mathrm{de}(z)$ of the
    background, with the matter-like part $\rho - 3p$ of the massive neutrinos in $\Omega_m$, and $w = w_0$ at
    every redshift, as CCL does. CLASS takes

    $$
    w(z) = w_0 + w_a \frac{z}{1 + z};
    $$

    with $w_a \neq 0$ the two differ by about 1% near $z = 1$, and they agree for a constant $w$.

- **Massive neutrinos.** For the spectrum of all matter, $f_\nu = \Omega_\nu / \Omega_m$ today enters $\beta$, the
    quasi-linear term (through $k$ in $h\,\mathrm{Mpc}^{-1}$) and the halo term, multiplied by

    $$
    1 + f_\nu\,[0.977 - 18.015\,(\Omega_m - 0.3)],
    $$

    with $\Omega_m$ today, neutrinos included, as CCL and CAMB have it. CLASS keeps $1 + 0.977 f_\nu$, 0.26%
    higher at high $k$ for $\sum m_\nu = 0.1$ eV. For cold dark matter and baryons, $f_\nu = 0$.

Below $k$ = `HALOFIT.min_k_nonlinear`, $P_\mathrm{NL} = P_\mathrm{L}$, as in CLASS. At high redshift the nonlinear scale
lies beyond the grid of $k$: as CCL, the integrals then continue with the spectrum extrapolated as CCL extrapolates its
tables ($\ln P$ linear in $\ln k$, with the end slope of a natural spline), for `HALOFIT.extension_decades` more
decades, so that the scale is found at every redshift CCL finds it. For many redshifts (an angular spectrum asks for
hundreds), the nonlinear scale, $n_\mathrm{eff}$ and $C$ are found at `HALOFIT.redshift_nodes` of them and interpolated,
the fit then evaluated at every redshift: within $10^{-3}$% of finding them at each. Everything is JAX, so `jit` and
`grad` apply.
"""

import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import HALOFIT
from boltzemu.interpolation import cubic, natural_end_slopes, trapezoid_weights

K_GRID = jnp.logspace(np.log10(HALOFIT.k_min), np.log10(HALOFIT.k_max), HALOFIT.n_k)  # 1/Mpc
_LN_K = jnp.log(K_GRID)
# the sigma(R) integrals continue beyond K_GRID, the spectrum extrapolated (`_extended`)
_LN_K_EXT = (
    np.log(HALOFIT.k_max) + np.linspace(0, HALOFIT.extension_decades * np.log(10), HALOFIT.extension_n_k + 1)[1:]
)
_LN_K_ALL = jnp.concatenate([_LN_K, jnp.asarray(_LN_K_EXT)])
# the radii that bracket the nonlinear scale, and the weights of sigma^2 at each: one matrix for every cosmology
_LN_R = np.linspace(
    np.log(np.sqrt(-np.log(HALOFIT.sigma_precision))) - _LN_K_EXT[-1],
    np.log(1 / HALOFIT.min_k_nonlinear),
    HALOFIT.n_r,
)
_SIGMA2_WEIGHTS = np.exp(-np.exp(2 * (np.asarray(_LN_K_ALL) + _LN_R[:, None]))) * trapezoid_weights(_LN_K_ALL)
_TAIL = 40  # the last nodes of K_GRID that fix the spline's end slope (an earlier node changes it by < 1e-20)


def _extended(delta2):
    r"""$\Delta^2$ on `K_GRID` continued beyond it as CCL continues its tables of $P(k)$ (`K_MAX` = `HALOFIT.k_max`):
    $\ln P$ linear in $\ln k$ with the end slope of the natural cubic spline through the table, whose curvature
    vanishes at its end (CCL's second-order extrapolation is then first order). A spectrum that ends at zero (a table
    that stops short of `k_max`) stays zero."""
    tail = delta2[-_TAIL:]
    positive = jnp.all(tail > 0)
    ln_tail = jnp.log(jnp.where(positive, tail, 1.0))
    slope = natural_end_slopes(_LN_K[-_TAIL:], ln_tail[None, :])[1, 0]
    x = jnp.asarray(_LN_K_EXT) - _LN_K[-1]
    beyond = jnp.where(positive, jnp.exp(ln_tail[-1] + slope * x), 0.0)
    return jnp.concatenate([delta2, beyond])


def _integrals(delta2, ln_r):
    r"""$s_1 = \sigma^2(R)$, $s_2$ and $s_3$ (module docstring) for $\Delta^2$ on `K_GRID` and beyond (`_extended`)."""
    x2 = (jnp.exp(_LN_K_ALL + ln_r)) ** 2
    base = _extended(delta2) * jnp.exp(-x2)

    def integrate(f):
        return jnp.trapezoid(f, _LN_K_ALL)

    return integrate(base), integrate(base * 2 * x2), integrate(base * 4 * x2 * (1 - x2))


@jax.jit
def nonlinear_scale(delta2):
    r"""$\ln R$ where $\sigma(R) = 1$, and whether it lies inside the range the grid of $k$ resolves.

    $\sigma^2$ at the radii `_LN_R` is one matrix product; $\sigma$ decreases with $R$, so two neighbours bracket the
    root. Newton's method on $\ln \sigma^2$, nearly linear in $\ln R$, starts from the straight line between them and
    stays inside the bracket.
    """
    fixed = jax.lax.stop_gradient(delta2)
    ln_sigma2 = jnp.log(jnp.asarray(_SIGMA2_WEIGHTS) @ _extended(fixed))
    computable = ln_sigma2[0] >= 0.0
    i = jnp.clip(jnp.sum(ln_sigma2 > 0) - 1, 0, HALOFIT.n_r - 2)
    low, high = jnp.asarray(_LN_R)[i], jnp.asarray(_LN_R)[i + 1]
    ln_r = low + (high - low) * jnp.clip(ln_sigma2[i] / (ln_sigma2[i] - ln_sigma2[i + 1]), 0.0, 1.0)
    for _ in range(HALOFIT.newton_steps):
        s1, s2, _ = _integrals(fixed, ln_r)
        ln_r = jnp.clip(ln_r + jnp.log(s1) * s1 / s2, low, high)
    # one more step, this time with the derivatives of the spectrum: the implicit derivative of the root
    s1, s2, _ = _integrals(delta2, ln_r)
    return ln_r + jnp.log(s1) * s1 / s2, computable


def scales(delta2_grid):
    r"""What halofit takes from the linear spectrum of one redshift ($\Delta^2_\mathrm{L}$ on `K_GRID`): $\ln R$ of the
    nonlinear scale, the effective index $n_\mathrm{eff}$, the curvature $C$, and whether the scale was found."""
    ln_r, computable = nonlinear_scale(delta2_grid)
    s1, s2, s3 = _integrals(delta2_grid, ln_r)
    return ln_r, -3 + s2 / s1, s2**2 / s1**2 + s3 / s1, computable


def halofit_delta2(delta2_grid, delta2, k, h, omega_m, omega_de, w, f_nu, omega_m_today=0.3):
    r"""$\Delta^2_\mathrm{NL}$ at the wavenumbers `k` ($\mathrm{Mpc}^{-1}$) of one redshift, from $\Delta^2_\mathrm{L}$
    on `K_GRID` and at `k`. `omega_m_today`, $\Omega_m$ with the neutrinos, enters only the neutrinos' halo term.
    """
    return fit(delta2, k, h, omega_m, omega_de, w, f_nu, omega_m_today, *scales(delta2_grid))


def fit(delta2, k, h, omega_m, omega_de, w, f_nu, omega_m_today, ln_r, n, c, computable):
    r"""Takahashi's fit at the wavenumbers `k` of one redshift, given its nonlinear scale (`scales`).

    $\Delta^2_\mathrm{NL}$ from $\Delta^2_\mathrm{L}$ at `k`.
    """
    gam = 0.1971 - 0.0843 * n + 0.8460 * c
    a = 10 ** (
        1.5222 + 2.8553 * n + 2.3706 * n**2 + 0.9903 * n**3 + 0.2250 * n**4 - 0.6038 * c + 0.1749 * omega_de * (1 + w)
    )
    b = 10 ** (-0.5642 + 0.5864 * n + 0.5716 * n**2 - 1.5474 * c + 0.2279 * omega_de * (1 + w))
    cc = 10 ** (0.3698 + 2.0404 * n + 0.8161 * n**2 + 0.5869 * c)
    nu = 10 ** (5.2105 + 3.6902 * n)
    alpha = jnp.abs(6.0835 + 1.3373 * n - 0.1959 * n**2 - 5.5274 * c)
    beta = (
        2.0379 - 0.7354 * n + 0.3157 * n**2 + 1.2490 * n**3 + 0.3980 * n**4 - 0.1682 * c + f_nu * (1.081 + 0.395 * n**2)
    )
    frac = omega_de / (1 - omega_m)
    evolving = jnp.abs(1 - omega_m) > 0.01
    f1 = jnp.where(evolving, frac * omega_m**-0.0307 + (1 - frac) * omega_m**-0.0732, 1.0)
    f2 = jnp.where(evolving, frac * omega_m**-0.0585 + (1 - frac) * omega_m**-0.1423, 1.0)
    f3 = jnp.where(evolving, frac * omega_m**0.0743 + (1 - frac) * omega_m**0.0725, 1.0)
    y = k * jnp.exp(ln_r)  # k / k_sigma
    halo = a * y ** (3 * f1) / (1 + b * y**f2 + (f3 * cc * y) ** (3 - gam))
    halo = halo / (1 + nu / y**2) * (1 + f_nu * (0.977 - 18.015 * (omega_m_today - 0.3)))  # CCL's, CAMB's
    kh2 = (k / h) ** 2
    boosted = delta2 * (1 + f_nu * 47.48 * kh2 / (1 + 1.5 * kh2))
    quasi = delta2 * (1 + boosted) ** beta / (1 + alpha * boosted) * jnp.exp(-y / 4 - y**2 / 8)
    nonlinear = jnp.where(k > HALOFIT.min_k_nonlinear, quasi + halo, delta2)
    return jnp.where(computable, nonlinear, delta2)


def background_at(cosmo, z):
    r"""$\Omega_m(z)$, with the matter-like part of the massive neutrinos, $\Omega_\mathrm{de}(z)$ and $w$.

    $w = w_0$ at every redshift, as CCL's halofit takes it: Takahashi's fit is for a constant $w$. In a curved
    universe $\Omega_\mathrm{de} = 1 - \Omega_m$, as in CLASS, since the fit is that of flat cosmologies.
    """
    expansion = cosmo.expansion
    a = 1 / (1 + jnp.asarray(z, dtype=float))
    e2 = expansion.hubble_ratio(a) ** 2
    omega_m = (expansion.omega_cb * a**-3 + expansion.omega_nu_matter(a)) / e2
    omega_de = expansion.omega_de(a) / e2 if cosmo.is_flat() else 1 - omega_m
    return omega_m, omega_de, jnp.full_like(omega_m, cosmo.w0)  # CCL's: w0, not w(a)


def neutrino_fraction(cosmo):
    r"""$f_\nu = \Omega_\nu / \Omega_m$ today for the spectrum of all matter; 0 for cold dark matter and baryons."""
    if cosmo.matter == "cb" or cosmo.n_massive_nu == 0:
        return 0.0
    omega_nu = cosmo.expansion.omega_nu(1.0)
    return omega_nu / (cosmo.omega_m + omega_nu)


def matter_today(cosmo):
    r"""$\Omega_m$ today, massive neutrinos included (CCL's $\Omega_m$)."""
    return cosmo.omega_m + (cosmo.expansion.omega_nu(1.0) if cosmo.n_massive_nu else 0.0)


def nonlinear_power(cosmo, k, z):
    r"""$P_\mathrm{NL}(k, z)$ in $\mathrm{Mpc}^3$ for the spectrum of `cosmo.matter`, `k` in $\mathrm{Mpc}^{-1}$.

    Shape (n_z, *k.shape).
    """
    z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
    k = jnp.asarray(k, dtype=float)
    amplitude = cosmo.amplitude()

    def to_delta2(kk, p):
        return kk**3 * p / (2 * jnp.pi**2)

    at_k = to_delta2(k, cosmo._power(k, z, amplitude))  # (n_z, *k.shape)
    omega_m, omega_de, w = background_at(cosmo, z)
    f_nu = neutrino_fraction(cosmo)
    omega_m_today = matter_today(cosmo)
    if len(z) <= HALOFIT.direct_redshifts:
        at = jax.vmap(scales)(to_delta2(K_GRID, cosmo._power(K_GRID, z, amplitude)))
    else:  # the nonlinear scale at a few redshifts, interpolated: smooth in ln(1 + z)
        x = jnp.log1p(z)
        nodes = jnp.linspace(jnp.min(x), jnp.max(x), HALOFIT.redshift_nodes)
        z_nodes = jnp.clip(jnp.expm1(nodes), jnp.min(z), jnp.max(z))  # the ends exactly those asked for
        ln_r, n, c, found = jax.vmap(scales)(to_delta2(K_GRID, cosmo._power(K_GRID, z_nodes, amplitude)))
        smooth = cubic(x, nodes, jnp.stack([ln_r, n, c], axis=1))  # (n_z, 3)
        found = jnp.interp(x, nodes, found.astype(float)) > 1 - 1e-12  # found at both neighbouring nodes
        at = (smooth[:, 0], smooth[:, 1], smooth[:, 2], found)

    def one(d, om, ode, ww, ln_r, n, c, found):
        return fit(d, k, cosmo.h, om, ode, ww, f_nu, omega_m_today, ln_r, n, c, found)

    delta2_nl = jax.vmap(one)(at_k, omega_m, omega_de, w, *at)
    return delta2_nl * 2 * jnp.pi**2 / k**3
