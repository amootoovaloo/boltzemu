r"""Background observables: distances, volumes and times (CCL's background module).

All follow from $E(a) = H(a)/H_0$ of `Cosmology.expansion`. The comoving radial distance is

$$
\chi(a) = \frac{c}{H_0} \int_a^1 \frac{da'}{a'^2 E(a')}.
$$

It is tabulated once per call on `BACKGROUND.distance_n_a` scale factors, log-spaced from
`BACKGROUND.distance_a_min` to one (trapezoid rule in $\ln a$), and interpolated with cubic Hermite polynomials that
use the exact derivatives $d\chi/d\ln a = c/aH$ and $dt/d\ln a = 1/H$. The age and the lookback time come from the
same table.

With curvature $K = -\Omega_k H_0^2$, the transverse comoving distance is

$$
r(\chi) = \frac{\sin\left(\sqrt{K} \chi\right)}{\sqrt{K}},
$$

$\sinh$ for $K < 0$ (open) and $\chi$ itself for $K = 0$. The angular, luminosity and volume distances use it, as
CCL's do. Distances are in Mpc, times in Gyr, and the scale factor is $a = 1/(1 + z)$. Everything is JAX, so `jit`
and `grad` apply.
"""

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from boltzemu.background import photon_density, tabulated
from boltzemu.constants import BACKGROUND, PHYSICS

_LN_A = jnp.linspace(np.log(BACKGROUND.distance_a_min), 0.0, BACKGROUND.distance_n_a)


def _cumulative_from_today(integrand):
    """int_{ln a}^{0} integrand d ln a' on the table _LN_A (trapezoid rule)."""
    steps = 0.5 * (integrand[1:] + integrand[:-1]) * jnp.diff(_LN_A)
    to_today = jnp.concatenate([jnp.cumsum(steps[::-1])[::-1], jnp.zeros(1)])
    return to_today


def _tables(cosmo):
    """chi and the lookback time on _LN_A, each with its derivative in ln a (both decrease towards a = 1:
    the derivatives are those of the integrals from ln a to 0, i.e. minus the integrands)."""
    a = jnp.exp(_LN_A)
    e = cosmo.expansion.hubble_ratio(a)
    hubble_radius = 1 / cosmo.H0  # c / H0, Mpc
    chi_rate = hubble_radius / (a * e)  # d chi = c da / (a^2 H) = c dlna / (a H)
    time_rate = PHYSICS.hubble_time_gyr / cosmo.h / e  # dt = da / (a H) = dlna / H
    chi = _cumulative_from_today(chi_rate)
    table = getattr(cosmo, "background_table", None)
    if table is not None:  # CCL's: the table's chi; before it, the integral, joined
        inside = tabulated(table.a, table.chi, a)
        start = jnp.interp(jnp.log(table.a[0]), _LN_A, chi)
        chi = jnp.where(a < table.a[0], chi - start + table.chi[0], inside)
    return (chi, -chi_rate), (_cumulative_from_today(time_rate), -time_rate)


def _interp(table, a):
    """Cubic Hermite interpolation in ln a of (values, derivatives) on _LN_A."""
    values, slopes = table
    x = jnp.log(jnp.asarray(a, dtype=float))
    i = jnp.clip(((x - _LN_A[0]) / (_LN_A[1] - _LN_A[0])).astype(int), 0, len(_LN_A) - 2)
    step = _LN_A[i + 1] - _LN_A[i]  # the cell's own width: t is exactly 1 at its right node (a = 1)
    t = (x - _LN_A[i]) / step
    return (
        (2 * t**3 - 3 * t**2 + 1) * values[i]
        + (t**3 - 2 * t**2 + t) * step * slopes[i]
        + (-2 * t**3 + 3 * t**2) * values[i + 1]
        + (t**3 - t**2) * step * slopes[i + 1]
    )


def h_over_h0(cosmo, a: ArrayLike):
    r"""The expansion rate relative to today's.

    Args:
        cosmo: The cosmology.
        a: Scale factor (a number or an array).

    Returns:
        $E(a) = H(a)/H_0$, shaped like `a`.
    """
    return cosmo.expansion.hubble_ratio(jnp.asarray(a, dtype=float))


def _hubble_radius(cosmo):
    r"""$c/H_0$, in Mpc."""
    return 1 / cosmo.H0


def hubble_distance(cosmo, a: ArrayLike):
    r"""CCL's Hubble distance, $D_H = cz/H_0$ (the distance of Hubble's law), in Mpc."""
    return (1 / jnp.asarray(a, dtype=float) - 1) * _hubble_radius(cosmo)


def comoving_radial_distance(cosmo, a: ArrayLike):
    r"""The comoving radial distance $\chi(a)$, in Mpc (module docstring).

    Args:
        cosmo: The cosmology.
        a: Scale factor (a number or an array).

    Returns:
        $\chi(a)$, shaped like `a`.

    Examples:
        >>> import boltzemu as bp
        >>> import numpy as np
        >>> cosmo = bp.Cosmology(
        ...     omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81
        ... )
        >>> bp.comoving_radial_distance(cosmo, np.array([1.0, 0.5])).round(1)  # Mpc
        Array([   0. , 3416.9], dtype=float64)
    """
    chi = _interp(_tables(cosmo)[0], a)
    table = getattr(cosmo, "background_table", None)
    if table is None:
        return chi
    a = jnp.asarray(a, dtype=float)
    return jnp.where(a < table.a[0], chi, tabulated(table.a, table.chi, a))  # CCL's: the table itself


def _series(x, terms):
    """sum_n terms[n] x^n."""
    total = 0.0
    for coefficient in terms[::-1]:
        total = total * x + coefficient
    return total


_SMALL = BACKGROUND.curvature_series_max  # below |K chi^2|, power series


def _sin_ratio(x):
    """sin(sqrt(x)) / sqrt(x), continued to x < 0 as sinh(sqrt(-x)) / sqrt(-x)."""
    small = jnp.abs(x) < _SMALL
    safe = jnp.where(small, 1.0, x)
    root = jnp.sqrt(jnp.abs(safe))
    exact = jnp.where(safe > 0, jnp.sin(root), jnp.sinh(root)) / root
    return jnp.where(small, _series(x, [1, -1 / 6, 1 / 120, -1 / 5040, 1 / 362880]), exact)


def transverse_distance(cosmo, chi: ArrayLike):
    r"""The transverse comoving distance $r(\chi)$ at a radial comoving distance $\chi$, in Mpc.

    Args:
        cosmo: The cosmology.
        chi: Radial comoving distance, Mpc.

    Returns:
        $r(\chi)$, equal to $\chi$ in a flat universe.

    Notes:
        $$
        \begin{gathered}
        r(\chi) = \chi\, \frac{\sin\left(\sqrt{K \chi^2}\right)}{\sqrt{K \chi^2}}, \\
        K = -\Omega_k H_0^2,
        \end{gathered}
        $$

        continued to $K < 0$ by $\sinh$, and evaluated by its power series for $|K\chi^2| < 10^{-2}$, so that it is
        exact and differentiable at $K = 0$.
    """
    chi = jnp.asarray(chi, dtype=float)
    if cosmo.is_flat():
        return chi
    return chi * _sin_ratio(cosmo.curvature * chi**2)


def comoving_angular_distance(cosmo, a: ArrayLike):
    r"""The transverse comoving distance $r(\chi(a))$, in Mpc; $\chi(a)$ in a flat universe."""
    return transverse_distance(cosmo, comoving_radial_distance(cosmo, a))


def angular_diameter_distance(cosmo, a1, a2=None):
    r"""The angular diameter distance, in Mpc (CCL's arguments).

    Args:
        cosmo: The cosmology.
        a1: Scale factor.
        a2: Optional scale factor behind `a1` ($a_2 \le a_1$).

    Returns:
        $D_A = a\, r(\chi(a))$; with `a2`, the distance from `a` to `a2`, $a_2\, r(\chi(a_2) - \chi(a))$.
    """
    a = a1
    if a2 is None:
        return jnp.asarray(a, dtype=float) * comoving_angular_distance(cosmo, a)
    a2 = jnp.asarray(a2, dtype=float)
    return a2 * transverse_distance(cosmo, comoving_radial_distance(cosmo, a2) - comoving_radial_distance(cosmo, a))


def luminosity_distance(cosmo, a: ArrayLike):
    r"""The luminosity distance $D_L = r(\chi(a))/a$, in Mpc."""
    return comoving_angular_distance(cosmo, a) / jnp.asarray(a, dtype=float)


def distance_modulus(cosmo, a: ArrayLike):
    r"""The distance modulus, $5 \log_{10}(D_L / 10\,\mathrm{pc})$."""
    return 5 * jnp.log10(luminosity_distance(cosmo, a)) + 25


def comoving_volume_element(cosmo, a: ArrayLike):
    r"""The comoving volume element per unit scale factor and solid angle, in $\mathrm{Mpc}^3\,\mathrm{sr}^{-1}$.

    Notes:
        $$
        \frac{dV}{da\, d\Omega} = \frac{r^2(\chi)}{a^2} \frac{c}{H(a)}.
        $$
    """
    a = jnp.asarray(a, dtype=float)
    chi = comoving_angular_distance(cosmo, a)
    return chi**2 * _hubble_radius(cosmo) / (h_over_h0(cosmo, a) * a**2)


def comoving_volume(cosmo, a: ArrayLike, solid_angle=4 * np.pi):
    r"""The comoving volume out to $a$, in $\mathrm{Mpc}^3$.

    Args:
        cosmo: The cosmology.
        a: Scale factor.
        solid_angle: Solid angle in steradians (the whole sky by default).

    Returns:
        The volume,

        $$
        V = \Omega \int_0^\chi r^2(\chi')\, d\chi'.
        $$

    Notes:
        In closed form,

        $$
        \begin{gathered}
        V = \Omega\, \chi^3\, \frac{1 - S(4K\chi^2)}{2K\chi^2}, \\
        S(x) = \frac{\sin\sqrt{x}}{\sqrt{x}},
        \end{gathered}
        $$

        and $\Omega \chi^3/3$ when flat. CCL's curved volume (v3.3) integrates with $H(a)$ in place of $H_0$ and is
        2-6% off; this one matches the direct integral to 0.0002%.
    """
    chi = comoving_radial_distance(cosmo, a)
    if cosmo.is_flat():
        return solid_angle * chi**3 / 3
    x = cosmo.curvature * chi**2  # int_0^chi r^2 = chi^3 (1 - S(4 x)) / (2 x)
    small = jnp.abs(x) < _SMALL
    safe = jnp.where(small, 1.0, x)
    exact = (1 - _sin_ratio(4 * safe)) / (2 * safe)
    series = _series(x, [1 / 3, -1 / 15, 2 / 315, -1 / 2835, 512 / 39916800])
    return solid_angle * chi**3 * jnp.where(small, series, exact)


def lookback_time(cosmo, a: ArrayLike):
    r"""The lookback time to $a$, in Gyr: $\int_a^1 da' / a' H(a')$."""
    return _interp(_tables(cosmo)[1], a)


def age_of_universe(cosmo, a: ArrayLike = 1.0):
    r"""The age of the universe at $a$, in Gyr, counted from $a$ = `BACKGROUND.distance_a_min` (about
    $10^{-10}$ Gyr)."""
    time = _tables(cosmo)[1]
    return time[0][0] - _interp(time, a)


def scale_factor_of_chi(cosmo, chi: ArrayLike):
    r"""The scale factor at a comoving radial distance $\chi$ (Mpc), by inverting $\chi(a)$."""
    values = _tables(cosmo)[0][0]
    ln_a = jnp.interp(jnp.asarray(chi, dtype=float), values[::-1], _LN_A[::-1])
    a = jnp.exp(ln_a)
    # one Newton step on the Hermite interpolant: exact to its accuracy, and differentiable
    dchi_dln_a = -_hubble_radius(cosmo) / (a * h_over_h0(cosmo, a))
    a = a * jnp.exp(-(comoving_radial_distance(cosmo, a) - chi) / dchi_dln_a)
    table = getattr(cosmo, "background_table", None)
    if table is None:
        return a
    chi = jnp.asarray(chi, dtype=float)  # CCL's: the reversed table, (chi, a), interpolated
    return jnp.where(chi > table.chi[0], a, tabulated(table.chi[::-1], table.a[::-1], chi))


# ------------------------------------------------------------------------------------------------------------
# densities of each species (CCL's omega_x and rho_x)

SPECIES = ("matter", "dark_energy", "radiation", "neutrinos_rel", "neutrinos_massive", "curvature", "critical")


def _density(cosmo, a, species):
    """rho_x(a) / rho_crit,0 for one species."""
    a = jnp.asarray(a, dtype=float)
    expansion = cosmo.expansion
    photons = photon_density(cosmo.T_CMB) / cosmo.h**2 * a**-4
    values = {
        "matter": expansion.omega_cb * a**-3 + expansion.omega_nu(a),
        "dark_energy": expansion.omega_de(a),
        "radiation": photons,
        "neutrinos_rel": expansion.omega_r * a**-4 - photons,
        "neutrinos_massive": expansion.omega_nu(a),
        "curvature": cosmo.Omega_k * a**-2,
        "critical": expansion.hubble_ratio(a) ** 2,
    }
    if species not in values:
        raise ValueError(f"species must be one of {SPECIES}")
    return values[species]


def omega_x(cosmo, a: ArrayLike, species):
    r"""The density parameter of one species at $a$, $\Omega_x(a) = \rho_x(a) / \rho_\mathrm{crit}(a)$, as CCL's.

    Args:
        cosmo: The cosmology.
        a: Scale factor.
        species: `"matter"` (cold dark matter, baryons and massive neutrinos), `"dark_energy"`, `"radiation"` (photons),
            `"neutrinos_rel"` (massless neutrinos), `"neutrinos_massive"`, `"curvature"` or `"critical"` (one).

    Returns:
        $\Omega_x(a)$, shaped like `a`.
    """
    return _density(cosmo, a, species) / cosmo.expansion.hubble_ratio(jnp.asarray(a, dtype=float)) ** 2


def rho_x(cosmo, a: ArrayLike, species, is_comoving=False):
    r"""The density of one species at $a$, in $M_\odot\,\mathrm{Mpc}^{-3}$.

    Args:
        cosmo: The cosmology.
        a: Scale factor.
        species: As in `omega_x`.
        is_comoving: If True, the comoving density, $a^3 \rho_x$.

    Returns:
        $\rho_x(a)$, physical or comoving.
    """
    a = jnp.asarray(a, dtype=float)
    rho = PHYSICS.rho_critical_h2 * cosmo.h**2 * _density(cosmo, a, species)
    return rho * a**3 if is_comoving else rho


def sigma_critical(cosmo, a_lens: ArrayLike, a_source: ArrayLike):
    r"""The critical surface density of lensing, in $M_\odot\,\mathrm{Mpc}^{-2}$.

    Args:
        cosmo: The cosmology.
        a_lens: Scale factor of the lens.
        a_source: Scale factor of the source.

    Returns:
        $\Sigma_\mathrm{crit}$.

    Notes:
        $$
        \Sigma_\mathrm{crit} = \frac{c^2}{4\pi G} \frac{D_s}{D_l\, D_{ls}},
        $$

        with angular diameter distances to the lens, to the source and from one to the other.
    """
    d_l = angular_diameter_distance(cosmo, a_lens)
    d_s = angular_diameter_distance(cosmo, a_source)
    d_ls = angular_diameter_distance(cosmo, a_lens, a_source)
    return PHYSICS.sigma_crit_prefactor * d_s / (d_l * d_ls)
