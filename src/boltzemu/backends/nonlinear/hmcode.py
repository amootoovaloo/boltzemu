r"""HMcode-2020 (Mead et al. 2021, arXiv:2009.01858) in JAX: the nonlinear matter power spectrum of a halo model with
the fitted changes of HMcode-2020, and its baryonic feedback (`"mead2020_feedback"`, one parameter,
$\log_{10} T_\mathrm{AGN}$).

CCL takes HMcode-2020 from CAMB (`matter_power_spectrum="camb"`, `extra_parameters={"camb": {"halofit_version":
"mead2020_feedback", "HMCode_logT_AGN": 7.8}}`). boltzemu runs no CAMB: `Cosmology` takes
`matter_power_spectrum="hmcode2020"`, with CCL's keys under `"hmcode2020"` (`extra_parameters={"hmcode2020":
{"halofit_version": "mead2020_feedback", "HMCode_logT_AGN": 7.8}}`), and computes it here, on boltzemu's own linear
spectra, so that every parameter, $T_\mathrm{AGN}$ included, can be differentiated.

The calculation follows Alexander Mead's reference Python implementation (HMcode-python and pyhalomodel, MIT licence,
copyright (c) 2023 Alexander Mead and Marika Asgari), step by step, in its units ($k$ in $h\,\mathrm{Mpc}^{-1}$,
masses in $h^{-1} M_\odot$, radii in $h^{-1}\mathrm{Mpc}$):

- the cold-matter variance $\sigma(R)$ (cold dark matter and baryons) gives the peak heights $\nu = \delta_c / \sigma$,
  the nonlinear radius ($\sigma(R_\mathrm{nl}) = \delta_c$), the effective index $n_\mathrm{eff}$ there and
  $\sigma_8$; the displacement variance $\sigma_v$ comes from the linear spectrum of all matter;
- $\delta_c$ and $\Delta_v$ are the fits of Mead (2017) in the growth $g(a)$ and the accumulated growth $G(a)$ of a
  growth equation without radiation (massive neutrinos counted as matter), with their neutrino corrections;
- the haloes: a Sheth & Tormen (1999) mass function, NFW profiles with the concentration of Bullock et al. (2001)
  ($B = 5.196$), corrected as Dolag et al. (2004) suggest, bloated by $\nu^\eta$; 256 masses from 1 to $10^{18}$
  $h^{-1}M_\odot$, the integrals over $\nu$ by the trapezoid rule;
- the spectrum combines the two terms,

    $$
    P = \left[P_\mathrm{2h}^\alpha + P_\mathrm{1h}^\alpha\right]^{1/\alpha},
    $$

    with the two-halo term the linear spectrum with its wiggle damped by $\sigma_v$ and suppressed by $f$, $k_d$,
    $n_d$, and the one-halo term damped below $k_*$;

- feedback multiplies this by the ratio of two vanilla halo models, with and without the gas and stars of
  $T_\mathrm{AGN}$.

Against CCL with CAMB (CCL's HMcode-2020), the boost $P_\mathrm{NL}/P_\mathrm{L}$ agrees to 0.06-0.13% in ΛCDM,
feedback included, for $10^{-3} \le k \le 10\ \mathrm{Mpc}^{-1}$ and $0 \le z \le 2$, and to 0.14-0.21% with
massive neutrinos (the reference implementation treats them more simply than CAMB's Fortran). Against CLASS's own
HMcode-2020: 0.05% without feedback; with feedback CLASS's suppression departs from one on the largest scales (0.3%
at $k = 10^{-3}$) and evolves differently at $z = 2$ (0.7% at $k = 10\ \mathrm{Mpc}^{-1}$), where boltzemu agrees with
CAMB.

Departures, all below the accuracy of the fits: the growth equation is integrated with a fixed-step RK4 in $\ln a$
(the reference uses `solve_ivp` at its default tolerance); $\sigma(R)$, $\sigma_v$ and $d\ln\sigma/d\ln R$ are
integrals on a fixed grid of $k$ (the reference uses CAMB's and adaptive quadrature), the effective index is the exact
derivative (the reference fits a parabola to three samples); the wiggle is isolated on a fixed logarithmic grid of
$k$, not on the wavenumbers asked for.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln, sici

from boltzemu import linear_ode
from boltzemu.constants import HMCODE
from boltzemu.interpolation import cubic, trapezoid_weights

# the grids and derived numbers of HMCODE, as JAX arrays
MASSES = jnp.logspace(HMCODE.log10_mass_min, HMCODE.log10_mass_max, HMCODE.n_mass)  # Msun/h
K_GRID = jnp.logspace(np.log10(HMCODE.k_min), np.log10(HMCODE.k_max), HMCODE.n_k)  # h/Mpc
# Delta^2 dln k = P(k) times these, for the integrals over K_GRID
_DELTA2_WEIGHTS = np.asarray(K_GRID) ** 3 / (2 * np.pi**2) * trapezoid_weights(np.log(np.asarray(K_GRID)))
WIGGLE_GRID = jnp.logspace(np.log10(HMCODE.wiggle_k_min), np.log10(HMCODE.wiggle_k_max), HMCODE.wiggle_n_k)
# the wiggle grid's step in ln k, a Python number (taken from the JAX array it would be traced under jit)
_WIGGLE_DLNK = float(np.log(HMCODE.wiggle_k_max / HMCODE.wiggle_k_min) / (HMCODE.wiggle_n_k - 1))
_P, _Q = HMCODE.sheth_tormen_p, HMCODE.sheth_tormen_q
_A_ST = float(np.sqrt(2 * _Q) / (np.sqrt(np.pi) + np.exp(gammaln(0.5 - _P)) / 2**_P))  # g(nu) integrates to one
VERSIONS = ("mead2020", "mead2020_feedback")


# ---------------------------------------------------------------------------------------------------------------------
# the growth of HMcode: no radiation, massive neutrinos as matter


def _growth_table(om_m, om_w, om_k, w0, wa):
    """g(a) and G(a) on a grid in ln a from HMCODE.a_initial to 1: (ln a, ln g, G)."""
    x = jnp.linspace(np.log(HMCODE.a_initial), 0.0, HMCODE.growth_steps + 1)

    def x_w(a):
        return a ** (-3 * (1 + w0 + wa)) * jnp.exp(-3 * wa * (1 - a))

    def hubble2(a):
        return om_m * a**-3 + om_w * x_w(a) + om_k * a**-2

    def rhs(xx, y):
        a = jnp.exp(xx)
        d, v = y  # v = dd/da
        h2 = hubble2(a)
        ah = -0.5 * (om_m * a**-3 + (1 + 3 * (w0 + wa * (1 - a))) * om_w * x_w(a))
        omega_m = om_m * a**-3 / h2
        return jnp.stack([a * v, -(2 + ah / h2) * v + 1.5 * omega_m * d / a])

    f = 1 - om_m * HMCODE.a_initial**-3 / hubble2(HMCODE.a_initial)
    y0 = jnp.stack([HMCODE.a_initial ** (1 - 3 * f / 5), (1 - 3 * f / 5) * HMCODE.a_initial ** (-3 * f / 5)])
    step = x[1] - x[0]
    g = linear_ode.trajectory(rhs, y0, x)[:, 0]
    # G(a) = g(a_init) + int_{a_init}^a g(a')/a' da' = g(a_init) + int g dln a
    cumulative = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (g[1:] + g[:-1]) * step)])
    return x, jnp.log(g), g[0] + cumulative


def _at(table, a):
    x, ln_g, big_g = table
    ln_a = jnp.log(a)
    return jnp.exp(jnp.interp(ln_a, x, ln_g)), jnp.interp(ln_a, x, big_g)


def _scale_factor_of_growth(table, g):
    """a with g(a) = g, the growth being monotonic."""
    x, ln_g, _ = table
    return jnp.exp(jnp.interp(jnp.log(g), ln_g, x))


def _mead(x, y, p0, p1, p2, p3):
    return p0 + p1 * (1 - x) + p2 * (1 - x) ** 2 + p3 * (1 - y)


def delta_c(a, om_mz, f_nu, g, big_g):
    """The linear collapse threshold of Mead (2017), with its neutrino correction."""
    log_om = jnp.log10(om_mz)
    value = 1 + _mead(g / a, big_g / a, -0.0069, -0.0208, 0.0312, 0.0021) * log_om
    value = value + _mead(g / a, big_g / a, 0.0001, -0.0647, -0.0417, 0.0646)
    return value * HMCODE.delta_c_eds * (1 - 0.041 * f_nu)


def delta_v(a, om_mz, f_nu, g, big_g):
    """The virial overdensity of Mead (2017), with its neutrino correction."""
    log_om = jnp.log10(om_mz)
    value = 1 + _mead(g / a, big_g / a, -0.79, -10.17, 2.51, 6.51) * log_om
    value = value + _mead(g / a, big_g / a, -1.89, 0.38, 18.8, -15.87) * log_om**2
    return value * HMCODE.delta_v_eds * (1 + 0.763 * f_nu)


# ---------------------------------------------------------------------------------------------------------------------
# linear quantities


def _top_hat(x):
    small = jnp.abs(x) < 1e-5
    safe = jnp.where(small, 1.0, x)
    return jnp.where(small, 1 - x**2 / 10, 3 * (jnp.sin(safe) - safe * jnp.cos(safe)) / safe**3)


@jax.checkpoint  # a derivative computes the table of windows again instead of storing it
def sigma_r(radius, power_grid):
    r"""$\sigma(R)$ of a spectrum on `K_GRID` ($k$ in $h\,\mathrm{Mpc}^{-1}$, $P$ in $h^{-3}\mathrm{Mpc}^3$), for radii
    in $h^{-1}\mathrm{Mpc}$ (any shape). One matrix product: the windows of the radii, which every redshift shares,
    times the spectrum.
    """
    windows = _top_hat(K_GRID * jnp.asarray(radius)[..., None]) ** 2 * _DELTA2_WEIGHTS
    return jnp.sqrt(windows @ power_grid)


def sigma_v(power_grid):
    r"""The rms one-dimensional linear displacement, $h^{-1}\mathrm{Mpc}$."""
    return jnp.sqrt(jnp.trapezoid(power_grid * K_GRID, jnp.log(K_GRID)) / (2 * jnp.pi**2) / 3)


def _nonlinear_radius(target, power_grid, radii, sigmas):
    """R with sigma(R) = target, given sigma at increasing radii: Newton's method in ln R from the two radii that
    bracket it (the nearest end if none do), then a step for the derivatives."""

    def excess(ln_r, spectrum, value):
        return jnp.log(sigma_r(jnp.exp(ln_r), spectrum)) - jnp.log(value)

    def excess_and_slope(ln_r, spectrum, value):
        return jax.jvp(lambda x: excess(x, spectrum, value), (ln_r,), (jnp.ones_like(ln_r),))

    fixed = jax.lax.stop_gradient((power_grid, target))
    ln_radii, ln_ratio = jax.lax.stop_gradient((jnp.log(radii), jnp.log(sigmas) - jnp.log(target)))
    i = jnp.clip(jnp.sum(ln_ratio > 0) - 1, 0, len(radii) - 2)  # sigma decreases with R
    low, high = ln_radii[i], ln_radii[i + 1]
    ln_r = low + (high - low) * jnp.clip(ln_ratio[i] / (ln_ratio[i] - ln_ratio[i + 1]), 0.0, 1.0)
    for _ in range(HMCODE.newton_steps):
        value, slope = excess_and_slope(ln_r, *fixed)
        ln_r = jnp.clip(ln_r - value / slope, low, high)
    ln_r = jax.lax.stop_gradient(ln_r)
    value, slope = excess_and_slope(ln_r, power_grid, target)
    return jnp.exp(ln_r - value / jax.lax.stop_gradient(slope) + jax.lax.stop_gradient(value / slope))


def no_wiggle(k, h, omega_m, omega_b, t_cmb, n_s):
    r"""$k^{n_s}\, T_\mathrm{EH,nw}^2(k)$: Eisenstein & Hu (1998) without wiggles, as the reference has it ($k$ in
    $h\,\mathrm{Mpc}^{-1}$).
    """
    rb = omega_b / omega_m
    s = 44.5 * jnp.log(9.83 / omega_m) / jnp.sqrt(1 + 10 * omega_b**0.75)
    alpha = 1 - 0.328 * jnp.log(431 * omega_m) * rb + 0.38 * jnp.log(22.3 * omega_m) * rb**2
    gamma = (omega_m / h) * (alpha + (1 - alpha) / (1 + (0.43 * k * s * h) ** 4))
    q = k * (t_cmb / 2.7) ** 2 / gamma
    big_l = jnp.log(2 * np.e + 1.8 * q)
    big_c = 14.2 + 731 / (1 + 62.5 * q)
    return k**n_s * (big_l / (big_l + big_c * q**2)) ** 2


def _gaussian_smooth(values, sigma_samples):
    """scipy.ndimage.gaussian_filter1d (mode "reflect", truncate 4) in JAX, for a fixed width in samples."""
    radius = int(HMCODE.wiggle_truncate * sigma_samples + 0.5)
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma_samples) ** 2)
    kernel = jnp.asarray(kernel / kernel.sum())
    padded = jnp.concatenate([values[:radius][::-1], values, values[-radius:][::-1]])
    return jnp.convolve(padded, kernel, mode="valid")


def wiggle(k, power_at_k, power_wiggle_grid, h, omega_m, omega_b, t_cmb, n_s):
    """The linear spectrum's wiggle at k: P minus its ratio to the no-wiggle spectrum smoothed in ln k."""
    ratio = power_wiggle_grid / no_wiggle(WIGGLE_GRID, h, omega_m, omega_b, t_cmb, n_s)
    smooth = _gaussian_smooth(ratio, HMCODE.wiggle_sigma / _WIGGLE_DLNK)
    smooth_at_k = jnp.interp(jnp.log(k), jnp.log(WIGGLE_GRID), smooth)
    return power_at_k - smooth_at_k * no_wiggle(k, h, omega_m, omega_b, t_cmb, n_s)


# ---------------------------------------------------------------------------------------------------------------------
# haloes


@jax.checkpoint  # as sigma_r
def nfw_window(k, rv, c):
    """The normalised Fourier transform of an NFW profile truncated at rv: (n_k, n_M)."""
    rs = rv / c
    kv = k[:, None] * rv[None, :]
    ks = k[:, None] * rs[None, :]
    si_sv, ci_sv = sici(ks + kv)
    si_s, ci_s = sici(ks)
    f1 = jnp.cos(ks) * (ci_sv - ci_s)
    f2 = jnp.sin(ks) * (si_sv - si_s)
    f3 = jnp.sin(kv) / (ks + kv)
    f4 = jnp.log(1 + c) - c / (1 + c)
    return (f1 + f2 - f3) / f4[None, :]


def _multiplicity(nu):
    """Sheth & Tormen (1999): g(nu), integrating to one."""
    return _A_ST * (1 + (_Q * nu**2) ** (-_P)) * jnp.exp(-_Q * nu**2 / 2)


def _one_halo(window2, nu, rhom):
    """(1/rhom) int M W^2 g(nu) dnu, by the trapezoid rule over the masses: (n_k,)."""
    return jnp.trapezoid(window2 * MASSES[None, :] * _multiplicity(nu)[None, :], nu, axis=1) / rhom


def _one_halo_wavenumbers(k):
    """The wavenumbers the one-halo terms are computed at, and the function that takes a term from them to every k:
    k itself up to `HMCODE.direct_wavenumbers`, and `HMCODE.one_halo_n_k` of them, interpolated, beyond."""
    if len(k) <= HMCODE.direct_wavenumbers:
        return k, lambda term: term
    ln_k = jnp.log(jnp.where(k > 0, k, jnp.max(k)))  # a wavenumber of zero leaves the others as they are
    low, high = jnp.min(ln_k), jnp.max(ln_k)
    nodes = jnp.linspace(low, jnp.maximum(high, low + 1e-3), HMCODE.one_halo_n_k)  # apart even if all k are equal
    return jnp.exp(nodes), lambda term: jnp.exp(cubic(ln_k, nodes, jnp.log(term)))


def feedback_parameters(log10_t_agn):
    r"""Table 5 of Mead et al. (2021): the six baryonic parameters at one $\log_{10} T_\mathrm{AGN}$."""
    theta = log10_t_agn - 7.8
    return dict(
        B0=3.44 - 0.496 * theta,
        Bz=-0.0671 - 0.0371 * theta,
        Mb0=10 ** (13.87 + 1.81 * theta),
        Mbz=-0.108 + 0.195 * theta,
        f0=(2.01 - 0.3 * theta) * 1e-2,
        fz=0.409 + 0.0224 * theta,
    )


# ---------------------------------------------------------------------------------------------------------------------
# the spectrum


def _background(cosmo):
    """Density parameters today (CAMB's: the massive neutrinos' full density), and the growth tables of the cosmology
    and of its flat LCDM counterpart (for the Dolag correction)."""
    h = cosmo.h
    expansion = cosmo.expansion
    om_c, om_b = cosmo.omega_cdm / h**2, cosmo.omega_b / h**2
    om_nu = expansion.omega_nu(1.0) if cosmo.n_massive_nu else 0.0 * om_c
    om_m = om_c + om_b + om_nu
    om_de = expansion.omega_de(1.0)
    growth = _growth_table(om_m, om_de, cosmo.Omega_k, cosmo.w0, cosmo.wa)
    growth_lcdm = _growth_table(om_m, 1 - om_m, 0.0, -1.0, 0.0)
    return dict(om_c=om_c, om_b=om_b, om_nu=om_nu, om_m=om_m, f_nu=om_nu / om_m, growth=growth, growth_lcdm=growth_lcdm)


def _spectra(cosmo, k_h, z):
    """The linear spectra the calculation needs, in h units: all matter and cold matter on K_GRID, all matter on
    WIGGLE_GRID and at k_h, (n_z, n) each. Those of all matter are one calculation: one set of derivatives."""
    h = cosmo.h

    def in_h(matter, k):
        return cosmo.with_matter(matter)._linear_power(k * h, z) * h**3

    total = in_h("total", jnp.concatenate([K_GRID, WIGGLE_GRID, k_h]))
    on_grid, on_wiggle_grid, at_k = jnp.split(total, np.cumsum([len(K_GRID), len(WIGGLE_GRID)]), axis=1)
    cold = in_h("cb", K_GRID) if cosmo.n_massive_nu else on_grid
    return on_grid, cold, on_wiggle_grid, at_k


def _concentration(b_value, z, a, dc, sigma_c, back):
    """Bullock et al. (2001) with gamma = 0.01, times the Dolag correction: (n_M,)."""
    g_a, _ = _at(back["growth"], a)
    fac = g_a * dc / sigma_c
    af = jnp.where(fac >= g_a, a, jnp.clip(_scale_factor_of_growth(back["growth"], fac), 1e-3, 1.0))
    zf = 1 / af - 1
    c = b_value * (1 + zf) / (1 + z)
    ac = 1 / (1 + HMCODE.dolag_z)
    g_c, _ = _at(back["growth"], ac)
    gl_c, _ = _at(back["growth_lcdm"], ac)
    gl_a, _ = _at(back["growth_lcdm"], a)
    return c * (g_c / gl_c) * (gl_a / g_a)


def _one_redshift(
    k, z, p_total, p_cold, p_total_wiggle, at_k, back, h, omega_m, omega_b, t_cmb, n_s, log10_t_agn, feedback
):
    a = 1 / (1 + z)
    om_mz = back["om_mz"]
    g, big_g = _at(back["growth"], a)
    dc = delta_c(a, om_mz, back["f_nu"], g, big_g)
    dv = delta_v(a, om_mz, back["f_nu"], g, big_g)
    rhom = HMCODE.rho_critical * back["om_m"]
    radius = jnp.cbrt(3 * MASSES / (4 * jnp.pi * rhom))
    sigma_m = sigma_r(radius, p_cold)
    nu = dc / sigma_m
    r_nl = _nonlinear_radius(dc, p_cold, radius, sigma_m)
    dlnsigma = jax.grad(lambda ln_r: jnp.log(sigma_r(jnp.exp(ln_r), p_cold)))(jnp.log(r_nl))
    neff = -3 - 2 * dlnsigma
    sigma8 = sigma_r(8.0, p_cold)
    sv = sigma_v(p_total)
    rv = radius / jnp.cbrt(dv)
    sigma_c = sigma_r(jnp.cbrt(3 * HMCODE.bullock_gamma * MASSES / (4 * jnp.pi * rhom)), p_cold)  # Bullock
    ks = 0.05618 * sigma8**-1.013
    damping = (k / ks) ** 4 / (1 + (k / ks) ** 4)
    # HMcode-2020
    kd, f, nd = 0.05699 * sigma8**-1.089, 0.2696 * sigma8**0.9403, 2.853
    eta, b_value, alpha = 0.1281 * sigma8**-0.3644, 5.196, 1.875 * 1.603**neff
    c = _concentration(b_value, z, a, dc, sigma_c, back)
    k_halo, at_every_k = _one_halo_wavenumbers(k)
    u = jax.vmap(
        lambda nn, r, cc: nfw_window(k_halo * nn**eta, r[None], cc[None])[:, 0],  # bloated: k nu^eta
        in_axes=(0, 0, 0),
        out_axes=1,
    )(nu, rv, c)
    p_1h = damping * (1 - back["f_nu"]) ** 2 * at_every_k(_one_halo(u**2, nu, rhom))
    p_wig = wiggle(k, at_k, p_total_wiggle, h, omega_m, omega_b, t_cmb, n_s)
    p_dwl = at_k - (1 - jnp.exp(-((k * sv) ** 2))) * p_wig
    p_2h = p_dwl * (1 - f * (k / kd) ** nd / (1 + (k / kd) ** nd))
    power = (p_2h**alpha + p_1h**alpha) ** (1 / alpha)
    if not feedback:
        return power
    # baryonic feedback: the ratio of two vanilla halo models (eta = 0, no dewiggling, P_lin + P_1h)
    params = feedback_parameters(log10_t_agn)
    c_grav = _concentration(4.0, z, a, dc, sigma_c, back)
    u_grav = nfw_window(k_halo, rv, c_grav)
    p_grav = at_k + damping * (1 - back["f_nu"]) ** 2 * at_every_k(_one_halo(u_grav**2, nu, rhom))
    b_fb = params["B0"] * 10 ** (z * params["Bz"])
    m_b = params["Mb0"] * 10 ** (z * params["Mbz"])
    f_star = params["f0"] * 10 ** (z * params["fz"])
    c_fb = _concentration(b_fb, z, a, dc, sigma_c, back)
    gas = (back["om_b"] / back["om_m"] - f_star) * (MASSES / m_b) ** 2 / (1 + (MASSES / m_b) ** 2)
    w_fb = (back["om_c"] / back["om_m"] + gas)[None, :] * nfw_window(k_halo, rv, c_fb) + f_star
    p_fb = at_k + damping * at_every_k(_one_halo(w_fb**2, nu, rhom))
    return power * p_fb / p_grav


def nonlinear_power(cosmo, k, z, version="mead2020", log10_t_agn=HMCODE.log10_t_agn, n_nodes=None):
    r"""HMcode-2020's $P(k, z)$ of all matter in $\mathrm{Mpc}^3$, for $k$ in $\mathrm{Mpc}^{-1}$.

    Shape (n_z, *k.shape).

    `version` is `"mead2020"`, or `"mead2020_feedback"` with `log10_t_agn`. For many redshifts (more than
    `HMCODE.direct_redshifts`), the boost $P_\mathrm{NL} / P_\mathrm{L}$ is computed at `HMCODE.redshift_nodes` of them
    and interpolated, with the linear spectrum exact. `n_nodes` is that number, for redshifts known only to the caller
    (`redshift_nodes` counts them).
    """
    if version not in VERSIONS:
        raise ValueError(f"halofit_version must be one of {VERSIONS} for HMcode-2020")
    k = jnp.asarray(k, dtype=float)
    z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
    if len(z) <= HMCODE.direct_redshifts:
        return _at_each_redshift(cosmo, k, z, version, log10_t_agn)
    linear = cosmo.with_matter("total")._linear_power
    x = jnp.log1p(z)
    nodes = jnp.linspace(jnp.min(x), jnp.max(x), redshift_nodes(z) if n_nodes is None else n_nodes)
    z_nodes = jnp.clip(jnp.expm1(nodes), jnp.min(z), jnp.max(z))  # the ends exactly those asked for
    boost = _at_each_redshift(cosmo, k, z_nodes, version, log10_t_agn) / linear(k, z_nodes)
    ln_boost = cubic(x, nodes, jnp.log(boost.reshape(len(nodes), -1))).reshape((len(z),) + k.shape)
    return jnp.exp(ln_boost) * linear(k, z)


def redshift_nodes(z):
    """The redshift nodes of the interpolated boost: as many as the range of z needs, at the spacing of
    `HMCODE.redshift_nodes` over 0 <= z <= 10; that many when z is not known when compiling."""
    try:
        span = float(np.log1p(np.max(np.asarray(z)))) - float(np.log1p(np.min(np.asarray(z))))
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        return HMCODE.redshift_nodes
    needed = int(np.ceil(span * HMCODE.nodes_per_unit)) + 1
    return int(min(HMCODE.redshift_nodes, max(HMCODE.direct_redshifts, needed)))


def _at_each_redshift(cosmo, k, z, version, log10_t_agn):
    """The halo model at each redshift: (n_z, *k.shape), Mpc^3."""
    h = cosmo.h
    back = _background(cosmo)
    a = 1 / (1 + z)
    k_h = k.ravel() / h
    p_total, p_cold, p_wiggle, at_k = _spectra(cosmo, k_h, z)
    expansion = cosmo.expansion
    e2 = expansion.hubble_ratio(a) ** 2
    om_mz = (expansion.omega_cb * a**-3 + (expansion.omega_nu(a) if cosmo.n_massive_nu else 0.0)) / e2
    omega_m = cosmo.omega_cdm + cosmo.omega_b + back["om_nu"] * h**2
    feedback = version == "mead2020_feedback"

    def one(zz, omz, pt, pc, pw, ak):
        return _one_redshift(
            k_h,
            zz,
            pt,
            pc,
            pw,
            ak,
            {**back, "om_mz": omz},
            h,
            omega_m,
            cosmo.omega_b,
            cosmo.T_CMB,
            cosmo.n_s,
            log10_t_agn,
            feedback,
        )

    power = jax.vmap(one)(z, om_mz, p_total, p_cold, p_wiggle, at_k)  # (n_z, n_k), (Mpc/h)^3
    return (power / h**3).reshape((len(z),) + k.shape)


# ------------------------------------------------------------------------------------------------------------
# what boltzemu reads of extra_parameters: CCL's keys for HMcode-2020, under boltzemu's name for it (CCL's "camb"
# would say that CAMB runs, which it does not)
EXTRA_PARAMETERS = {"hmcode2020": ("halofit_version", "HMCode_logT_AGN")}
NOT_CAMB = (
    'boltzemu does not run CAMB: HMcode-2020 is computed in JAX, matter_power_spectrum="hmcode2020", with '
    'CCL\'s keys under "hmcode2020": extra_parameters={"hmcode2020": {"halofit_version": '
    '"mead2020_feedback", "HMCode_logT_AGN": 7.8}}'
)


def frozen_extra_parameters(extra):
    """CCL's extra_parameters as a hashable record (a static field), refusing what boltzemu does not read."""
    if not extra:
        return None
    if "camb" in extra:
        raise ValueError(f"extra_parameters: {NOT_CAMB}")
    unknown = [key for key in extra if key not in EXTRA_PARAMETERS]
    unknown += [
        f"{key}.{inner}"
        for key, values in extra.items()
        if key in EXTRA_PARAMETERS
        for inner in values
        if inner not in EXTRA_PARAMETERS[key]
    ]
    if unknown:
        raise ValueError(
            f"extra_parameters: boltzemu does not read {unknown}; it reads "
            f"{ {key: list(v) for key, v in EXTRA_PARAMETERS.items()} }"
        )
    kept = {
        key: {name: value for name, value in values.items() if name != "HMCode_logT_AGN"}  # a number: a field
        for key, values in extra.items()
    }
    return tuple((key, tuple(sorted(values.items()))) for key, values in sorted(kept.items()))
