"""Background observables of a flat universe: distances, volumes and times (CCL's background module).

All follow from E(a) = H(a)/H0 of Cosmology.expansion (radiation, massive neutrinos, w0-wa dark
energy). With c = 1, the comoving radial distance is

    chi(a) = (c / H0) int_a^1 da' / (a'^2 E(a')),

tabulated once per call on DISTANCE_N_A log-spaced scale factors from DISTANCE_A_MIN to 1
(trapezoid rule in ln a) and interpolated with cubic Hermite polynomials, using the exact
derivatives d chi / d ln a = c / (a H) and dt / d ln a = 1 / H; the age and lookback time come from
the same table with 1 / E(a) in place of 1 / (a E(a)). Distances in Mpc, times in Gyr, scale factor a = 1 / (1 + z).
Everything is JAX, so jit and grad apply.
"""

import jax.numpy as jnp
import numpy as np

from boltzemu.constants import (
    DISTANCE_A_MIN,
    DISTANCE_N_A,
    HUBBLE_TIME_GYR,
    OMEGA_GAMMA_H2,
    RHO_CRITICAL_H2,
    SIGMA_CRIT_PREFACTOR,
)

_LN_A = jnp.linspace(np.log(DISTANCE_A_MIN), 0.0, DISTANCE_N_A)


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
    time_rate = HUBBLE_TIME_GYR / cosmo.h / e                          # dt = da / (a H) = dlna / H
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


def comoving_angular_distance(cosmo, a):
    """Transverse comoving distance in Mpc (equal to chi in a flat universe)."""
    return comoving_radial_distance(cosmo, a)


def angular_diameter_distance(cosmo, a, a2=None):
    """a chi(a) in Mpc; with a2 (behind a, a2 <= a), the distance from a to a2: a2 [chi(a2) - chi(a)] (flat)."""
    if a2 is None:
        return jnp.asarray(a, dtype=float) * comoving_radial_distance(cosmo, a)
    a2 = jnp.asarray(a2, dtype=float)
    return a2 * (comoving_radial_distance(cosmo, a2) - comoving_radial_distance(cosmo, a))


def luminosity_distance(cosmo, a):
    """chi(a) / a, Mpc."""
    return comoving_radial_distance(cosmo, a) / jnp.asarray(a, dtype=float)


def distance_modulus(cosmo, a):
    """5 log10(d_L / 10 pc)."""
    return 5 * jnp.log10(luminosity_distance(cosmo, a)) + 25


def comoving_volume_element(cosmo, a):
    """dV / da / dOmega in Mpc^3 per steradian per unit scale factor: chi^2 (c / H) / a^2."""
    a = jnp.asarray(a, dtype=float)
    chi = comoving_radial_distance(cosmo, a)
    return chi**2 * hubble_distance(cosmo) / (h_over_h0(cosmo, a) * a**2)


def comoving_volume(cosmo, a, solid_angle=4 * np.pi):
    """Comoving volume out to a, in Mpc^3, over a solid angle in steradians."""
    return solid_angle * comoving_radial_distance(cosmo, a) ** 3 / 3


def lookback_time(cosmo, a):
    """Time since a, in Gyr."""
    return _interp(_tables(cosmo)[1], a)


def age_of_universe(cosmo, a=1.0):
    """Age at a, in Gyr (from a = DISTANCE_A_MIN, where the universe is ~1e-10 Gyr old)."""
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
    photons = OMEGA_GAMMA_H2 / cosmo.h**2 * a**-4
    values = {"matter": expansion.omega_cb * a**-3 + expansion.omega_nu(a),
              "dark_energy": expansion.omega_de(a),
              "radiation": photons,
              "neutrinos_rel": expansion.omega_r * a**-4 - photons,
              "neutrinos_massive": expansion.omega_nu(a),
              "curvature": 0.0 * a,
              "critical": expansion.hubble_ratio(a) ** 2}
    if species not in values:
        raise ValueError(f"species must be one of {SPECIES}")
    return values[species]


def omega_x(cosmo, a, species):
    """Density fraction of a species at a: 'matter' (cold dark matter, baryons, massive neutrinos),
    'dark_energy', 'radiation' (photons), 'neutrinos_rel' (massless neutrinos), 'neutrinos_massive',
    'curvature' (0: flat) or 'critical' (1)."""
    return _density(cosmo, a, species) / cosmo.expansion.hubble_ratio(jnp.asarray(a, dtype=float)) ** 2


def rho_x(cosmo, a, species, is_comoving=False):
    """Density of a species at a in M_sun / Mpc^3, physical or comoving (times a^3)."""
    a = jnp.asarray(a, dtype=float)
    rho = RHO_CRITICAL_H2 * cosmo.h**2 * _density(cosmo, a, species)
    return rho * a**3 if is_comoving else rho


def sigma_critical(cosmo, a_lens, a_source):
    """Critical surface density of lensing, c^2 / (4 pi G) D_s / (D_l D_ls), in M_sun / Mpc^2."""
    d_l = angular_diameter_distance(cosmo, a_lens)
    d_s = angular_diameter_distance(cosmo, a_source)
    d_ls = angular_diameter_distance(cosmo, a_lens, a_source)
    return SIGMA_CRIT_PREFACTOR * d_s / (d_l * d_ls)
