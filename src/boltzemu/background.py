r"""Background expansion of the universe: matter, radiation, massive neutrinos, curvature and dark energy.

The expansion rate $E(a) = H(a)/H_0$ is

$$
E^2(a) = \Omega_{cb}\, a^{-3} + \Omega_r\, a^{-4} + \Omega_\nu(a) + \Omega_k\, a^{-2} + \Omega_{de}(a),
$$

where

- $\Omega_{cb}$ is cold dark matter and baryons, the matter that clusters;
- $\Omega_r$ is photons and the massless neutrino species;
- $\Omega_\nu(a)$ is the massive neutrinos, of equal masses $\sum m_\nu / n$ or of the masses of a hierarchy, from
  the full Fermi-Dirac integral: radiation-like early, matter-like late;
- $\Omega_k$ is curvature, positive for an open universe (zero by default);
- $\Omega_{de}(a)$ is dark energy, whose density today is what the others leave, so that the densities add up to
    one; its equation of state is CPL's,

    $$
    w(a) = w_0 + w_a (1 - a).
    $$

Massive and massless neutrinos together make $N_\mathrm{eff}$, as in CCL. The massive species have the temperature
$T_\mathrm{ncdm}\, T_\mathrm{CMB}$ (`T_ncdm`, 0.71637 by default: the value of three species sharing
$N_\mathrm{eff} = 3.044$); each counts for $(T_\mathrm{ncdm} / T_0)^4$ in $N_\mathrm{eff}$, with
$T_0 = (4/11)^{1/3}$, and the massless species make up the rest,

$$
N_\mathrm{rel} = N_\mathrm{eff} - n_\mathrm{massive} \left(\frac{T_\mathrm{ncdm}}{T_0}\right)^4 \ge 0.
$$

With $m_\nu = 0$, $w_0 = -1$ and $w_a = 0$
everything reduces to flat ΛCDM with radiation. $d\ln H / d\ln a$ comes from automatic differentiation, so it is
right for any combination. All functions are JAX functions, so `jit` and `grad` apply.
"""

from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import BACKGROUND, PHYSICS

_X, _W = (jnp.asarray(v) for v in np.polynomial.laguerre.laggauss(BACKGROUND.neutrino_quadrature_nodes))
_F0 = 7 * np.pi**4 / 120  # Fermi-Dirac integral for a massless species


def photon_density(t_cmb=PHYSICS.t_cmb):
    r"""The physical photon density today, $\omega_\gamma = \Omega_\gamma h^2$.

    Args:
        t_cmb: CMB temperature today, K.

    Returns:
        $\omega_\gamma$, which scales as $T_\mathrm{CMB}^4$.
    """
    return PHYSICS.omega_gamma_h2 * (t_cmb / PHYSICS.t_cmb) ** 4


def neutrino_temperature_ratio(n_eff=PHYSICS.n_eff):
    r"""The temperature of every neutrino species relative to the photons', $T_\nu / T_\mathrm{CMB}$.

    Args:
        n_eff: Effective number of neutrino species, massive ones included.

    Returns:
        The ratio of temperatures.

    Notes:
        $$
        \frac{T_\nu}{T_\mathrm{CMB}} = \left(\frac{4}{11}\right)^{1/3} \left(\frac{N_\mathrm{eff}}{3}\right)^{1/4},
        $$

        so that each of the three species carries $N_\mathrm{eff}/3$ of the relativistic density. At
        $N_\mathrm{eff} = 3.044$ it is 0.71637, the default `T_ncdm` (CCL's default, 0.71611, is CLASS's and differs
        by 0.04%).
    """
    return (4 / 11) ** (1 / 3) * (n_eff / 3) ** 0.25


def massive_weight(t_ncdm=PHYSICS.neutrino_temperature_ratio):
    r"""What one massive species counts for in $N_\mathrm{eff}$, $(T_\mathrm{ncdm}/T_0)^4$ with $T_0 = (4/11)^{1/3}$
    (CCL's rule)."""
    return (t_ncdm / (4 / 11) ** (1 / 3)) ** 4


def massless_species(n_eff=PHYSICS.n_eff, n_massive=0, t_ncdm=PHYSICS.neutrino_temperature_ratio):
    r"""The massless species,

    $$
    N_\mathrm{rel} = N_\mathrm{eff} - n_\mathrm{massive} \left(\frac{T_\mathrm{ncdm}}{T_0}\right)^4.
    $$
    """
    return n_eff - n_massive * massive_weight(t_ncdm)


def radiation_density(
    h, n_massive=0, n_eff=PHYSICS.n_eff, t_cmb=PHYSICS.t_cmb, t_ncdm=PHYSICS.neutrino_temperature_ratio
):
    r"""The radiation density parameter today, $\Omega_r$: photons and the massless neutrinos.

    Args:
        h: Dimensionless Hubble constant.
        n_massive: Number of massive species (not counted here).
        n_eff: Effective number of neutrino species, the massive ones included.
        t_cmb: CMB temperature today, K.
        t_ncdm: Temperature of the massive species, in units of $T_\mathrm{CMB}$.

    Returns:
        $\Omega_r$.

    Notes:
        $$
        \Omega_r = \frac{\omega_\gamma}{h^2} \left[1 + \frac{7}{8} \left(\frac{4}{11}\right)^{4/3}
        N_\mathrm{rel}\right], \qquad
        N_\mathrm{rel} = N_\mathrm{eff} - n_\mathrm{massive} \left(\frac{T_\mathrm{ncdm}}{T_0}\right)^4.
        $$
    """
    relativistic = massless_species(n_eff, n_massive, t_ncdm)
    return photon_density(t_cmb) * (1 + PHYSICS.neutrino_ratio * relativistic) / h**2


def fermi_dirac_ratio(y):
    r"""The energy density of one massive species relative to a massless one, $F(y)/F(0)$.

    Args:
        y: $m a / (k_B T_{\nu,0})$, the mass over the temperature of the species.

    Returns:
        $F(y)/F(0)$: one for a relativistic species, $3 \zeta(3) y / 2 F(0)$ for a non-relativistic one.

    Notes:
        $$
        F(y) = \int_0^\infty \frac{x^2 \sqrt{x^2 + y^2}}{e^x + 1}\, dx,
        $$

        computed by Gauss-Laguerre quadrature.
    """
    integrand = _X**2 * jnp.sqrt(_X**2 + y**2) / (1 + jnp.exp(-_X))  # Gauss-Laguerre: weight e^-x
    return jnp.sum(_W * integrand) / _F0


def fermi_dirac_pressure_ratio(y):
    r"""Three times the pressure of one massive species relative to the density of a massless one, $3p(y)/\rho(0)$.

    Args:
        y: $m a / (k_B T_{\nu,0})$.

    Returns:
        One for a relativistic species ($p = \rho/3$), zero for a non-relativistic one.

    Notes:
        $$
        \frac{3p(y)}{\rho(0)} = \frac{1}{F(0)} \int_0^\infty \frac{x^4}{\sqrt{x^2 + y^2}\,(e^x + 1)}\, dx.
        $$
    """
    integrand = _X**4 / jnp.sqrt(_X**2 + y**2) / (1 + jnp.exp(-_X))
    return jnp.sum(_W * integrand) / _F0


class Expansion(eqx.Module):
    r"""The expansion history of a cosmology.

    Build it with `Cosmology.expansion`, or directly for flat ΛCDM.

    Attributes:
        omega_cb: Density parameter of cold dark matter and baryons today, $\Omega_{cb}$.
        omega_r: Density parameter of the photons and massless neutrinos today, $\Omega_r$.
        h: Dimensionless Hubble constant (needed only for massive neutrinos).
        m_nu: Sum of the neutrino masses, eV.
        w0: Dark-energy equation of state today.
        wa: Its rate of change, $w_a$, in $w(a) = w_0 + w_a (1 - a)$.
        n_massive: Number of massive neutrino species.
        mu_0: Modified gravity: strength of the extra source of the growth (see `modified_gravity`).
        omega_k: Curvature density parameter today, $\Omega_k$.
        n_eff: Effective number of neutrino species, massive ones included.
        t_cmb: CMB temperature today, K.
        masses: The masses of the massive species in eV, if they are not equal (a hierarchy).
        t_ncdm: Temperature of the massive species, in units of $T_\mathrm{CMB}$.
    """

    omega_cb: float
    omega_r: float
    h: float = 1.0
    m_nu: float = 0.0
    w0: float = -1.0
    wa: float = 0.0
    n_massive: int = eqx.field(static=True, default=0)
    mu_0: float = 0.0
    omega_k: float = 0.0
    n_eff: float = PHYSICS.n_eff
    t_cmb: float = PHYSICS.t_cmb
    masses: Optional[jax.Array] = None
    t_ncdm: float = PHYSICS.neutrino_temperature_ratio

    def dark_energy_ratio(self, a):
        r"""$\Omega_{de}(a)/\Omega_{de}(1)$, of the density parameters: the time dependence of $\mu$ and $\Sigma$."""
        return self.omega_de(a) / self.hubble_ratio(a) ** 2 / self.omega_de(1.0)

    def growth_source(self, a):
        r"""$1 + \mu(a)$: how much more strongly gravity pulls on matter than in general relativity."""
        if isinstance(self.mu_0, (int, float)) and self.mu_0 == 0:
            return 1.0
        return 1.0 + self.mu_0 * self.dark_energy_ratio(a)

    def omega_nu(self, a):
        r"""Density of the massive neutrinos at $a$, in units of today's critical density.

        Notes:
            $$
            \begin{gathered}
            \Omega_\nu(a) = \frac{\omega_\gamma}{h^2} \frac{7}{8} \left(\frac{4}{11}\right)^{4/3}
            \left(\frac{T_\mathrm{ncdm}}{T_0}\right)^4 a^{-4} \sum_i \frac{F(y_i)}{F(0)}, \\
            y_i = \frac{m_i a}{k_B T_\mathrm{ncdm} T_\mathrm{CMB}}.
            \end{gathered}
            $$
        """
        return self._over_species(fermi_dirac_ratio, a)

    def _over_species(self, ratio, a):
        """The sum of ratio(m a / (k_B T_nu)) over the massive species, times their relativistic density."""
        if self.n_massive == 0:
            return 0.0 * a
        per_species = photon_density(self.t_cmb) / self.h**2 * PHYSICS.neutrino_ratio * massive_weight(self.t_ncdm)
        temperature = PHYSICS.boltzmann_ev * self.t_cmb * self.t_ncdm
        a = jnp.asarray(a)
        if self.masses is None:
            total = self.n_massive * jnp.vectorize(ratio)(a * (self.m_nu / self.n_massive) / temperature)
        else:
            total = jnp.sum(jnp.vectorize(ratio)(a[..., None] * jnp.asarray(self.masses) / temperature), axis=-1)
        return per_species * a**-4 * total

    def omega_nu_matter(self, a):
        r"""The matter-like part of the massive-neutrino density, $\rho - 3p$, in units of today's critical density.

        This is the part CLASS counts in $\Omega_m$; $3p$ counts as radiation.
        """
        return self._over_species(lambda y: fermi_dirac_ratio(y) - fermi_dirac_pressure_ratio(y), a)

    def w(self, a):
        r"""Dark-energy equation of state,

        $$
        w(a) = w_0 + w_a (1 - a).
        $$
        """
        return self.w0 + self.wa * (1 - a)

    def omega_de(self, a):
        r"""Dark-energy density at $a$, in units of today's critical density.

        Notes:
            For the CPL equation of state,

            $$
            \Omega_{de}(a) = \Omega_{de}\, a^{-3(1 + w_0 + w_a)}\, e^{-3 w_a (1 - a)},
            $$

            with today's density what the others leave,

            $$
            \Omega_{de} = 1 - \Omega_{cb} - \Omega_r - \Omega_\nu(1) - \Omega_k.
            $$
        """
        today = 1.0 - self.omega_cb - self.omega_r - self.omega_nu(1.0) - self.omega_k
        return today * a ** (-3 * (1 + self.w0 + self.wa)) * jnp.exp(-3 * self.wa * (1 - a))

    def hubble_ratio(self, a):
        r"""The expansion rate relative to today's, $E(a) = H(a)/H_0$ (module docstring)."""
        return jnp.sqrt(
            self.omega_cb * a**-3 + self.omega_r * a**-4 + self.omega_nu(a) + self.omega_k * a**-2 + self.omega_de(a)
        )

    def dlnh_dlna(self, a):
        r"""$d\ln H / d\ln a$, by automatic differentiation."""
        a = jnp.asarray(a, dtype=float)
        dlog = jax.grad(lambda x: jnp.log(self.hubble_ratio(jnp.exp(x))))
        return jnp.vectorize(dlog)(jnp.log(a))

    def omega_cb_of_a(self, a):
        r"""Fraction of the critical density in clustering matter at $a$, $\Omega_{cb}\, a^{-3} / E^2(a)$."""
        return self.omega_cb * a**-3 / self.hubble_ratio(a) ** 2

    def omega_matter_of_a(self, a):
        r"""Fraction of the critical density in all matter at $a$.

        Cold dark matter, baryons and the full density of the massive neutrinos, as CCL counts them:

        $$
        \Omega_m(a) = \frac{\Omega_{cb}\, a^{-3} + \Omega_\nu(a)}{E^2(a)}.
        $$
        """
        return (self.omega_cb * a**-3 + self.omega_nu(a)) / self.hubble_ratio(a) ** 2


# flat LCDM with radiation, in the form the exact integral of the growth uses
def hubble_ratio(a, omega_m, omega_r=0.0):
    r"""$E(a)$ of flat ΛCDM with radiation:

    $$
    E(a) = \sqrt{\Omega_r a^{-4} + \Omega_m a^{-3} + \Omega_\Lambda}.
    $$
    """
    return jnp.sqrt(omega_r * a**-4 + omega_m * a**-3 + 1.0 - omega_m - omega_r)


def omega_m_of_a(a, omega_m, omega_r=0.0):
    r"""The matter density parameter at $a$, flat ΛCDM with radiation:

    $$
    \Omega_m(a) = \frac{\Omega_m a^{-3}}{E^2(a)}.
    $$
    """
    return omega_m * a**-3 / hubble_ratio(a, omega_m, omega_r) ** 2


def dlnh_dlna(a, omega_m, omega_r=0.0):
    r"""$d\ln H / d\ln a$ of flat ΛCDM with radiation:

    $$
    \frac{d\ln H}{d\ln a} = -\frac{4\Omega_r a^{-4} + 3\Omega_m a^{-3}}{2E^2(a)}.
    $$
    """
    return -(4 * omega_r * a**-4 + 3 * omega_m * a**-3) / (2 * hubble_ratio(a, omega_m, omega_r) ** 2)


class BackgroundTable(eqx.Module):
    r"""CCL's tabulated background (`CosmologyCalculator(background=...)`): the scale factors, increasing to 1, the
    comoving radial distance $\chi(a)$ (Mpc) and $E(a) = H(a)/H_0$ there."""

    a: jax.Array
    chi: jax.Array
    h_over_h0: jax.Array


class GrowthTable(eqx.Module):
    r"""CCL's tabulated growth (`CosmologyCalculator(growth=...)`): the scale factors, increasing to 1, the growth
    factor $D(a)$ and the growth rate $f(a) = d\ln D / d\ln a$ there."""

    a: jax.Array
    growth_factor: jax.Array
    growth_rate: jax.Array


def tabulated(x, y, x_new):
    """A table (x, y) at x_new, by Akima's interpolation as CCL (GSL's akima) interpolates tabulated backgrounds and
    growth; x_new is held to the table's range (with a unit derivative inside it)."""
    from boltzemu.interpolation import akima  # noqa: PLC0415

    x_new = jnp.asarray(x_new, dtype=float)
    held = jnp.where(x_new < x[0], x[0], jnp.where(x_new > x[-1], x[-1], x_new))
    return akima(x, y, held.ravel()).reshape(x_new.shape)


def joined(a, table_a, table_values, own):
    """The table at a inside its scale factors; before them, `own(a)` (a function) scaled to join the table at its
    first scale factor."""
    a = jnp.asarray(a, dtype=float)
    first = table_a[0]
    return jnp.where(a < first, own(a) * table_values[0] / own(first), tabulated(table_a, table_values, a))


class TabulatedExpansion(Expansion):
    r"""An expansion history whose $E(a)$ is a `BackgroundTable`'s, interpolated as CCL's, and before the table that
    of the parameters, scaled to join it. The densities of the species stay those of the parameters, as in CCL."""

    table: BackgroundTable = None

    def hubble_ratio(self, a):
        return joined(a, self.table.a, self.table.h_over_h0, super().hubble_ratio)
