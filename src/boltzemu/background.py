"""Background expansion of the universe: matter, radiation, massive neutrinos, curvature and dark energy.

    E^2(a) = Omega_cb a^-3 + Omega_r a^-4 + Omega_nu(a) + Omega_k a^-2 + Omega_de(a),

* Omega_cb: cold dark matter and baryons (the matter that clusters).
* Omega_r: photons and the massless neutrino species.
* Omega_nu(a): n_massive massive species, of equal masses m_nu / n_massive or of the masses given, from the
  full Fermi-Dirac integral: radiation-like early, matter-like late. Together with the massless
  species they make N_EFF; each species has temperature (4/11)^(1/3) (N_EFF / 3)^(1/4) T_CMB, so
  that every species, massive or not, carries N_EFF / 3 of the relativistic density.
* Omega_k: curvature, positive for an open universe (zero by default).
* Omega_de(a): dark energy with w(a) = w0 + wa (1 - a) (CPL); the densities add up to 1 today.

d ln H / d ln a comes from automatic differentiation, so it is right for any combination. With
m_nu = 0 (n_massive = 0), w0 = -1 and wa = 0 everything reduces to flat LCDM with radiation.
All functions are JAX, so jit and grad apply.
"""

from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import BACKGROUND, PHYSICS

_X, _W = (jnp.asarray(v) for v in np.polynomial.laguerre.laggauss(BACKGROUND.neutrino_quadrature_nodes))
_F0 = 7 * np.pi**4 / 120                                  # Fermi-Dirac integral for a massless species


def photon_density(t_cmb=PHYSICS.t_cmb):
    """omega_gamma = Omega_gamma h^2 today, for a CMB temperature in K."""
    return PHYSICS.omega_gamma_h2 * (t_cmb / PHYSICS.t_cmb) ** 4


def neutrino_temperature_ratio(n_eff=PHYSICS.n_eff):
    """T_nu / T_CMB of every neutrino species: (4/11)^(1/3) (N_eff / 3)^(1/4)."""
    return (4 / 11) ** (1 / 3) * (n_eff / 3) ** 0.25


def radiation_density(h, n_massive=0, n_eff=PHYSICS.n_eff, t_cmb=PHYSICS.t_cmb):
    """Omega_r today: photons and the N_eff (1 - n_massive / 3) massless neutrino species."""
    return photon_density(t_cmb) * (1 + PHYSICS.neutrino_ratio * n_eff * (1 - n_massive / 3)) / h**2


def fermi_dirac_ratio(y):
    """F(y) / F(0), F(y) = int_0^inf x^2 sqrt(x^2 + y^2) / (e^x + 1) dx, y = m a / (k_B T_nu0).

    1 for a massless (relativistic) species, y 3 zeta(3) / 2 / F(0) for a non-relativistic one."""
    integrand = _X**2 * jnp.sqrt(_X**2 + y**2) / (1 + jnp.exp(-_X))       # Gauss-Laguerre: weight e^-x
    return jnp.sum(_W * integrand) / _F0


def fermi_dirac_pressure_ratio(y):
    """3 p(y) / rho(0) for one species: 3 x [int_0^inf x^4 / sqrt(x^2 + y^2) / (e^x + 1) dx / 3] / F(0).

    1 for a relativistic species (p = rho / 3), 0 for a non-relativistic one."""
    integrand = _X**4 / jnp.sqrt(_X**2 + y**2) / (1 + jnp.exp(-_X))
    return jnp.sum(_W * integrand) / _F0


class Expansion(eqx.Module):
    """The expansion history; build it with Cosmology.expansion, or directly for flat LCDM."""

    omega_cb: float                     # Omega_cdm + Omega_b today
    omega_r: float                      # photons + massless neutrinos today
    h: float = 1.0                      # needed only for massive neutrinos
    m_nu: float = 0.0                   # sum of the neutrino masses, eV
    w0: float = -1.0
    wa: float = 0.0
    n_massive: int = eqx.field(static=True, default=0)
    mu_0: float = 0.0                   # modified gravity: strength of the growth source (modified_gravity)
    omega_k: float = 0.0                # curvature today
    n_eff: float = PHYSICS.n_eff                # effective number of neutrino species, massive ones included
    t_cmb: float = PHYSICS.t_cmb                # CMB temperature today, K
    masses: Optional[jax.Array] = None  # the n_massive masses in eV, if they are not equal

    def dark_energy_ratio(self, a):
        """Omega_de(a) / Omega_de(1), density parameters: the time dependence of mu and Sigma."""
        return self.omega_de(a) / self.hubble_ratio(a) ** 2 / self.omega_de(1.0)

    def growth_source(self, a):
        """1 + mu(a): how much stronger gravity pulls on matter than in general relativity."""
        if isinstance(self.mu_0, (int, float)) and self.mu_0 == 0:
            return 1.0
        return 1.0 + self.mu_0 * self.dark_energy_ratio(a)

    def omega_nu(self, a):
        """Massive-neutrino density at a, in units of today's critical density."""
        return self._over_species(fermi_dirac_ratio, a)

    def _over_species(self, ratio, a):
        """The sum of ratio(m a / (k_B T_nu)) over the massive species, times their relativistic density."""
        if self.n_massive == 0:
            return 0.0 * a
        per_species = photon_density(self.t_cmb) / self.h**2 * PHYSICS.neutrino_ratio * self.n_eff / 3
        temperature = PHYSICS.boltzmann_ev * self.t_cmb * neutrino_temperature_ratio(self.n_eff)
        a = jnp.asarray(a)
        if self.masses is None:
            total = self.n_massive * jnp.vectorize(ratio)(a * (self.m_nu / self.n_massive) / temperature)
        else:
            total = sum(jnp.vectorize(ratio)(a * self.masses[i] / temperature) for i in range(self.n_massive))
        return per_species * a**-4 * total

    def omega_nu_matter(self, a):
        """The matter-like part of the massive-neutrino density, rho - 3 p, in units of today's critical
        density (the part CLASS counts in Omega_m; 3 p counts as radiation)."""
        return self._over_species(lambda y: fermi_dirac_ratio(y) - fermi_dirac_pressure_ratio(y), a)

    def w(self, a):
        """Dark-energy equation of state w(a) = w0 + wa (1 - a)."""
        return self.w0 + self.wa * (1 - a)

    def omega_de(self, a):
        """Dark-energy density at a (CPL), in units of today's critical density; today's is what the rest leaves."""
        today = 1.0 - self.omega_cb - self.omega_r - self.omega_nu(1.0) - self.omega_k
        return today * a ** (-3 * (1 + self.w0 + self.wa)) * jnp.exp(-3 * self.wa * (1 - a))

    def hubble_ratio(self, a):
        """E(a) = H(a) / H0."""
        return jnp.sqrt(self.omega_cb * a**-3 + self.omega_r * a**-4 + self.omega_nu(a) + self.omega_k * a**-2
                        + self.omega_de(a))

    def dlnh_dlna(self, a):
        """d ln H / d ln a, by automatic differentiation."""
        a = jnp.asarray(a, dtype=float)
        dlog = jax.grad(lambda x: jnp.log(self.hubble_ratio(jnp.exp(x))))
        return jnp.vectorize(dlog)(jnp.log(a))

    def omega_cb_of_a(self, a):
        """Fraction of the critical density in clustering matter (CDM and baryons) at a."""
        return self.omega_cb * a**-3 / self.hubble_ratio(a) ** 2

    def omega_matter_of_a(self, a):
        """Fraction of the critical density in all matter at a: CDM, baryons and the massive neutrinos (their
        full density, as CCL counts them)."""
        return (self.omega_cb * a**-3 + self.omega_nu(a)) / self.hubble_ratio(a) ** 2


# flat LCDM with radiation, in the form the growth network and the exact integral use
def hubble_ratio(a, omega_m, omega_r=0.0):
    """E(a) = sqrt(Omega_r a^-4 + Omega_m a^-3 + Omega_Lambda)."""
    return jnp.sqrt(omega_r * a**-4 + omega_m * a**-3 + 1.0 - omega_m - omega_r)


def omega_m_of_a(a, omega_m, omega_r=0.0):
    """Omega_m(a) = Omega_m a^-3 / E(a)^2."""
    return omega_m * a**-3 / hubble_ratio(a, omega_m, omega_r) ** 2


def dlnh_dlna(a, omega_m, omega_r=0.0):
    """d ln H / d ln a = -(4 Omega_r a^-4 + 3 Omega_m a^-3) / (2 E^2), for flat LCDM with radiation."""
    return -(4 * omega_r * a**-4 + 3 * omega_m * a**-3) / (2 * hubble_ratio(a, omega_m, omega_r) ** 2)
