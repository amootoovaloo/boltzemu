"""Background observables: distances, volumes and times (CCL's background module).

All follow from E(a) = H(a)/H0 of Cosmology.expansion (radiation, massive neutrinos, w0-wa dark
energy). With c = 1, the comoving radial distance is

    chi(a) = (c / H0) int_a^1 da' / (a'^2 E(a')),

tabulated once per call on BACKGROUND.distance_n_a log-spaced scale factors from BACKGROUND.distance_a_min to 1
(trapezoid rule in ln a) and interpolated with cubic Hermite polynomials, using the exact
derivatives d chi / d ln a = c / (a H) and dt / d ln a = 1 / H; the age and lookback time come from
the same table with 1 / E(a) in place of 1 / (a E(a)). With curvature K = -Omega_k H0^2 the transverse comoving
distance is r(chi) = sin(sqrt(K) chi) / sqrt(K) (sinh for K < 0, chi for K = 0), which the angular, luminosity and
volume distances use, as CCL's. Distances in Mpc, times in Gyr, scale factor a = 1 / (1 + z).
Everything is JAX, so jit and grad apply.
"""

import jax.numpy as jnp
import numpy as np

from boltzemu.background import photon_density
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
    hubble_distance = 1 / cosmo.H0                         # c / H0, Mpc
    chi_rate = hubble_distance / (a * e)                               # d chi = c da / (a^2 H) = c dlna / (a H)
    time_rate = PHYSICS.hubble_time_gyr / cosmo.h / e                          # dt = da / (a H) = dlna / H
    return (_cumulative_from_today(chi_rate), -chi_rate), (_cumulative_from_today(time_rate), -time_rate)


def _interp(table, a):
    """Cubic Hermite interpolation in ln a of (values, derivatives) on _LN_A."""
    values, slopes = table
    x = jnp.log(jnp.asarray(a, dtype=float))
    step = _LN_A[1] - _LN_A[0]
    i = jnp.clip(((x - _LN_A[0]) / step).astype(int), 0, len(_LN_A) - 2)
    t = (x - _LN_A[i]) / step
    return ((2 * t**3 - 3 * t**2 + 1) * values[i] + (t**3 - 2 * t**2 + t) * step * slopes[i]
            + (-2 * t**3 + 3 * t**2) * values[i + 1] + (t**3 - t**2) * step * slopes[i + 1])


def h_over_h0(cosmo, a):
    """E(a) = H(a) / H0."""
    return cosmo.expansion.hubble_ratio(jnp.asarray(a, dtype=float))


def hubble_distance(cosmo):
    """c / H0 in Mpc."""
    return 1 / cosmo.H0


def comoving_radial_distance(cosmo, a):
    """chi(a) in Mpc."""
    return _interp(_tables(cosmo)[0], a)


def _series(x, terms):
    """sum_n terms[n] x^n."""
    total = 0.0
    for coefficient in terms[::-1]:
        total = total * x + coefficient
    return total


_SMALL = 1e-2              # below |K chi^2|, power series (exact to 1e-15), also at K = 0 and under grad


def _sin_ratio(x):
    """sin(sqrt(x)) / sqrt(x), continued to x < 0 as sinh(sqrt(-x)) / sqrt(-x)."""
    small = jnp.abs(x) < _SMALL
    safe = jnp.where(small, 1.0, x)
    root = jnp.sqrt(jnp.abs(safe))
    exact = jnp.where(safe > 0, jnp.sin(root), jnp.sinh(root)) / root
    return jnp.where(small, _series(x, [1, -1 / 6, 1 / 120, -1 / 5040, 1 / 362880]), exact)


def transverse_distance(cosmo, chi):
    """r(chi) in Mpc: the transverse comoving distance at radial comoving distance chi (module docstring)."""
    chi = jnp.asarray(chi, dtype=float)
    if cosmo.is_flat():
        return chi
    return chi * _sin_ratio(cosmo.curvature * chi**2)


def comoving_angular_distance(cosmo, a):
    """Transverse comoving distance r(chi(a)) in Mpc (equal to chi in a flat universe)."""
    return transverse_distance(cosmo, comoving_radial_distance(cosmo, a))


def angular_diameter_distance(cosmo, a, a2=None):
    """a r(a) in Mpc; with a2 (behind a, a2 <= a), the distance from a to a2: a2 r(chi(a2) - chi(a))."""
    if a2 is None:
        return jnp.asarray(a, dtype=float) * comoving_angular_distance(cosmo, a)
    a2 = jnp.asarray(a2, dtype=float)
    return a2 * transverse_distance(cosmo, comoving_radial_distance(cosmo, a2) - comoving_radial_distance(cosmo, a))


def luminosity_distance(cosmo, a):
    """r(a) / a, Mpc."""
    return comoving_angular_distance(cosmo, a) / jnp.asarray(a, dtype=float)


def distance_modulus(cosmo, a):
    """5 log10(d_L / 10 pc)."""
    return 5 * jnp.log10(luminosity_distance(cosmo, a)) + 25


def comoving_volume_element(cosmo, a):
    """dV / da / dOmega in Mpc^3 per steradian per unit scale factor: r^2 (c / H) / a^2."""
    a = jnp.asarray(a, dtype=float)
    chi = comoving_angular_distance(cosmo, a)
    return chi**2 * hubble_distance(cosmo) / (h_over_h0(cosmo, a) * a**2)


def comoving_volume(cosmo, a, solid_angle=4 * np.pi):
    """Comoving volume out to a, in Mpc^3, over a solid angle in steradians: int r^2 dchi."""
    chi = comoving_radial_distance(cosmo, a)
    if cosmo.is_flat():
        return solid_angle * chi**3 / 3
    x = cosmo.curvature * chi**2                                   # int_0^chi r^2 = chi^3 (1 - S(4 x)) / (2 x)
    small = jnp.abs(x) < _SMALL
    safe = jnp.where(small, 1.0, x)
    exact = (1 - _sin_ratio(4 * safe)) / (2 * safe)
    series = _series(x, [1 / 3, -1 / 15, 2 / 315, -1 / 2835, 512 / 39916800])
    return solid_angle * chi**3 * jnp.where(small, series, exact)


def lookback_time(cosmo, a):
    """Time since a, in Gyr."""
    return _interp(_tables(cosmo)[1], a)


def age_of_universe(cosmo, a=1.0):
    """Age at a, in Gyr (from a = BACKGROUND.distance_a_min, where the universe is ~1e-10 Gyr old)."""
    time = _tables(cosmo)[1]
    return time[0][0] - _interp(time, a)


def scale_factor_of_chi(cosmo, chi):
    """The scale factor at comoving distance chi (Mpc), inverting the table."""
    values = _tables(cosmo)[0][0]
    ln_a = jnp.interp(jnp.asarray(chi, dtype=float), values[::-1], _LN_A[::-1])
    a = jnp.exp(ln_a)
    # one Newton step on the Hermite interpolant: exact to its accuracy, and differentiable
    dchi_dln_a = -hubble_distance(cosmo) / (a * h_over_h0(cosmo, a))
    return a * jnp.exp(-(comoving_radial_distance(cosmo, a) - chi) / dchi_dln_a)


# ------------------------------------------------------------------------------------------------------------
# densities of each species (CCL's omega_x and rho_x)

SPECIES = ("matter", "dark_energy", "radiation", "neutrinos_rel", "neutrinos_massive", "curvature", "critical")


def _density(cosmo, a, species):
    """rho_x(a) / rho_crit,0 for one species."""
    a = jnp.asarray(a, dtype=float)
    expansion = cosmo.expansion
    photons = photon_density(cosmo.T_CMB) / cosmo.h**2 * a**-4
    values = {"matter": expansion.omega_cb * a**-3 + expansion.omega_nu(a),
              "dark_energy": expansion.omega_de(a),
              "radiation": photons,
              "neutrinos_rel": expansion.omega_r * a**-4 - photons,
              "neutrinos_massive": expansion.omega_nu(a),
              "curvature": cosmo.Omega_k * a**-2,
              "critical": expansion.hubble_ratio(a) ** 2}
    if species not in values:
        raise ValueError(f"species must be one of {SPECIES}")
    return values[species]


def omega_x(cosmo, a, species):
    """Density fraction of a species at a: 'matter' (cold dark matter, baryons, massive neutrinos),
    'dark_energy', 'radiation' (photons), 'neutrinos_rel' (massless neutrinos), 'neutrinos_massive',
    'curvature' or 'critical' (1)."""
    return _density(cosmo, a, species) / cosmo.expansion.hubble_ratio(jnp.asarray(a, dtype=float)) ** 2


def rho_x(cosmo, a, species, is_comoving=False):
    """Density of a species at a in M_sun / Mpc^3, physical or comoving (times a^3)."""
    a = jnp.asarray(a, dtype=float)
    rho = PHYSICS.rho_critical_h2 * cosmo.h**2 * _density(cosmo, a, species)
    return rho * a**3 if is_comoving else rho


def sigma_critical(cosmo, a_lens, a_source):
    """Critical surface density of lensing, c^2 / (4 pi G) D_s / (D_l D_ls), in M_sun / Mpc^2."""
    d_l = angular_diameter_distance(cosmo, a_lens)
    d_s = angular_diameter_distance(cosmo, a_source)
    d_ls = angular_diameter_distance(cosmo, a_lens, a_source)
    return PHYSICS.sigma_crit_prefactor * d_s / (d_l * d_ls)
