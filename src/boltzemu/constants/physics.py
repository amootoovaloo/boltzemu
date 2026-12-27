"""Physical constants, the background and the growth: what every calculation shares."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Physics:
    r"""Physical constants and conventions.

    Attributes:
        c_km_s: Speed of light, km/s.
        t_cmb: CMB temperature today, K (the default of `Cosmology`).
        n_eff: Effective number of neutrino species (the default of `Cosmology`).
        k_pivot: Pivot scale of the primordial spectrum, $\mathrm{Mpc}^{-1}$.
        delta_m21_sq: Neutrino mass splitting $\Delta m^2_{21}$, $\mathrm{eV}^2$ (CCL's value).
        delta_m31_sq_normal: $\Delta m^2_{31}$ of the normal hierarchy, $\mathrm{eV}^2$.
        delta_m31_sq_inverted: $\Delta m^2_{31}$ of the inverted hierarchy, $\mathrm{eV}^2$.
        neutrino_ev_per_omega_h2: Sum of the neutrino masses (eV) per $\Omega_\nu h^2$ (CCL's conversion).
        sigma_t_over_me_c2: Thomson cross-section over the electron's rest energy, $\sigma_T / m_e c^2$, in
            $\mathrm{Mpc\,cm^3\,eV^{-1}}$: the tSZ kernel
            (CCL's value).
        boltzmann_ev: Boltzmann's constant, $\mathrm{eV\,K^{-1}}$.
        solar_mass_kg: The solar mass, kg.
        h_ghz_over_k_b: Planck's constant times 1 GHz over Boltzmann's constant, K: the CIB's dust spectrum.
        delta_c_eds: Linear collapse threshold in an Einstein-de Sitter universe, $\frac{3}{20} (12\pi)^{2/3}$.
        ia_c1_rho_crit: $C_1 \rho_\mathrm{crit}$ of intrinsic alignments, with
            $C_1 = 5 \times 10^{-14}\, h^{-2} M_\odot^{-1} \mathrm{Mpc}^3$ (CCL's value).
        k_b_si: Boltzmann's constant, $\mathrm{J\,K^{-1}}$ (CODATA 2018).
        hbar_si: Reduced Planck constant, J s.
        c_si: Speed of light, $\mathrm{m\,s^{-1}}$.
        g_si: Newton's constant, $\mathrm{m^3\,kg^{-1}\,s^{-2}}$.
        mpc_m: One megaparsec, m.
    """

    c_km_s: float = 299792.458
    t_cmb: float = 2.7255
    n_eff: float = 3.044
    k_pivot: float = 0.05
    delta_m21_sq: float = 7.62e-5
    delta_m31_sq_normal: float = 2.55e-3
    delta_m31_sq_inverted: float = -2.43e-3
    neutrino_ev_per_omega_h2: float = 93.14
    sigma_t_over_me_c2: float = 4.01710079e-06
    boltzmann_ev: float = 8.617333262e-5
    solar_mass_kg: float = 1.988409871e30
    h_ghz_over_k_b: float = 0.0479924466
    delta_c_eds: float = 1.68647019984
    ia_c1_rho_crit: float = 5e-14 * 2.7753662724e11
    k_b_si: float = 1.380649e-23
    hbar_si: float = 1.054571817e-34
    c_si: float = 2.99792458e8
    g_si: float = 6.67430e-11
    mpc_m: float = 3.0856775814913673e22

    @property
    def hubble_time_gyr(self):
        r"""$1 / (100\ \mathrm{km\,s^{-1}\,Mpc^{-1}})$ in Gyr (Julian years)."""
        return self.mpc_m / 1e5 / 3.15576e16

    @property
    def neutrino_ratio(self):
        r"""$\rho_\nu / \rho_\gamma$ per massless neutrino species, $\frac{7}{8} \left(\frac{4}{11}\right)^{4/3}$."""
        return 7 / 8 * (4 / 11) ** (4 / 3)

    @property
    def omega_gamma_h2(self):
        r"""$\Omega_\gamma h^2$ at `t_cmb`:

        $$
        \Omega_\gamma h^2 = \frac{\pi^2}{15} \frac{(k_B T)^4}{(\hbar c)^3} \Big/ \frac{\rho_\mathrm{crit}}{h^2}.
        $$
        """
        rho_gamma = math.pi**2 / 15 * (self.k_b_si * self.t_cmb) ** 4 / (self.hbar_si * self.c_si) ** 3
        return rho_gamma / (3 * (1e5 / self.mpc_m) ** 2 * self.c_si**2 / (8 * math.pi * self.g_si))

    @property
    def rho_critical_h2(self):
        r"""The critical density today for $h = 1$, in $M_\odot\,\mathrm{Mpc}^{-3}$:

        $$
        \frac{\rho_\mathrm{crit}}{h^2} = \frac{3\, (100\ \mathrm{km\,s^{-1}\,Mpc^{-1}})^2}{8\pi G}.
        $$
        """
        return 3 * (1e5 / self.mpc_m) ** 2 / (8 * math.pi * self.g_si) * self.mpc_m**3 / self.solar_mass_kg

    @property
    def sigma_crit_prefactor(self):
        r"""$c^2 / 4\pi G$ in $M_\odot\,\mathrm{Mpc}^{-1}$: the prefactor of the critical surface density of lensing."""
        return self.c_si**2 / (4 * math.pi * self.g_si) * self.mpc_m / self.solar_mass_kg

    @property
    def neutrino_temperature_ratio(self):
        r"""$T_\nu / T_\mathrm{CMB}$ of every species at `n_eff`, $(4/11)^{1/3} (N_\mathrm{eff}/3)^{1/4}$ (CLASS\'s
        `T_ncdm`)."""
        return (4 / 11) ** (1 / 3) * (self.n_eff / 3) ** 0.25


@dataclass(frozen=True)
class Sigma8Integral:
    r"""The integral of $\sigma(R)$: the one that turns $\sigma_8$ into $A_s$, and $\sigma(M)$ of the halo model.

    Attributes:
        k_min: Smallest wavenumber, $\mathrm{Mpc}^{-1}$.
        k_max: Largest wavenumber, $\mathrm{Mpc}^{-1}$: CCL's `K_MAX`, which the small radii of light halos need
            ($\sigma$ of $10^6\,M_\odot$ is 13% short at 50).
        n_k: Log-spaced wavenumbers (600 per decade).
        radius: Top-hat radius of $\sigma_8$, $h^{-1}\mathrm{Mpc}$.
    """

    k_min: float = 1e-5
    k_max: float = 1000.0
    n_k: int = 4800
    radius: float = 8.0

    @property
    def k_grid(self):
        r"""The log-spaced wavenumbers of the integral, $\mathrm{Mpc}^{-1}$."""
        return np.logspace(np.log10(self.k_min), np.log10(self.k_max), self.n_k)


@dataclass(frozen=True)
class Background:
    r"""The expansion history and the distance tables.

    Attributes:
        neutrino_quadrature_nodes: Gauss-Laguerre nodes of the Fermi-Dirac integrals of massive neutrinos.
        distance_a_min: The distance and age integrals start at this scale factor (radiation domination).
        distance_n_a: Log-spaced scale factors of the distance tables.
        curvature_series_max: Below this $|K \chi^2|$, the curvature functions are their power series (exact to
            $10^{-15}$), also at $K = 0$ and under `grad`.
        neutrino_newton_steps: Newton steps that find the lightest neutrino mass of a hierarchy from the sum.
        mass_list_rtol: Relative tolerance within which a list of neutrino masses is taken for a named split.
        mass_list_atol: Absolute tolerance of the same comparison, eV.
    """

    neutrino_quadrature_nodes: int = 80
    distance_a_min: float = 1e-9
    distance_n_a: int = 4096
    curvature_series_max: float = 1e-2
    neutrino_newton_steps: int = 50
    mass_list_rtol: float = 1e-6
    mass_list_atol: float = 1e-9


@dataclass(frozen=True)
class Growth:
    r"""The growth factor: the growth equation.

    Attributes:
        quadrature_nodes: Gauss-Legendre nodes of the exact integral without radiation (a test of the ODE).
        ode_a_initial: Start of the ODE, deep in radiation domination, on the Meszaros growing mode.
        ode_steps: Fixed RK4 steps in $\ln a$ from `ode_a_initial` to $a = 1$.
        superhorizon_steps: RK4 steps of the growth outside the horizon, which normalises $P(k)$ by $A_s$.
    """

    quadrature_nodes: int = 64
    ode_a_initial: float = 1e-6
    ode_steps: int = 4000
    superhorizon_steps: int = 1000


PHYSICS = Physics()
SIGMA8 = Sigma8Integral()
BACKGROUND = Background()
GROWTH = Growth()
