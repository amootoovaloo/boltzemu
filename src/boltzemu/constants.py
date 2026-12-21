"""Every fixed number of boltzemu, grouped by what uses it.

Each group is a frozen dataclass with one instance, named in capitals:

    from boltzemu.constants import PHYSICS, LIMBER
    PHYSICS.c_km_s           # 299792.458
    LIMBER.n_z               # redshifts of the Limber integral

Physical constants and conventions are in `PHYSICS`; the others are numerical settings (grids, quadrature nodes,
ranges) chosen so that the results are converged to well below the accuracy of the emulators. Units: Mpc, km/s, K,
eV and M_sun unless stated.

The emulators depend on some of these values (`PHYSICS.t_cmb`, `PHYSICS.n_eff`, `CLASS.k_norm`,
`EMULATORS.n_massive_nu`): each trained emulator records them, and is refused if they change
(`boltzemu.emulator.core.description`).
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Physics:
    """Physical constants and conventions.

    Attributes:
        c_km_s: Speed of light, km/s.
        t_cmb: CMB temperature today, K (the default of `Cosmology`).
        n_eff: Effective number of neutrino species (the default of `Cosmology`).
        k_pivot: Pivot scale of the primordial spectrum, 1/Mpc.
        delta_m21_sq: Neutrino mass splitting Delta m^2_21, eV^2 (CCL's value).
        delta_m31_sq_normal: Delta m^2_31 of the normal hierarchy, eV^2.
        delta_m31_sq_inverted: Delta m^2_31 of the inverted hierarchy, eV^2.
        neutrino_ev_per_omega_h2: Sum of the neutrino masses (eV) per Omega_nu h^2 (CCL's conversion).
        sigma_t_over_me_c2: Thomson cross-section over the electron's rest energy, Mpc cm^3 / eV: the tSZ kernel
            (CCL's value).
        boltzmann_ev: Boltzmann's constant, eV / K.
        solar_mass_kg: The solar mass, kg.
        h_ghz_over_k_b: Planck's constant times 1 GHz over Boltzmann's constant, K: the CIB's dust spectrum.
        delta_c_eds: Linear collapse threshold in an Einstein-de Sitter universe, (3/20) (12 pi)^(2/3).
        ia_c1_rho_crit: C1 rho_crit of intrinsic alignments, with C1 = 5e-14 Mpc^3 / (h^2 M_sun) (CCL's value).
        k_b_si: Boltzmann's constant, J / K (CODATA 2018).
        hbar_si: Reduced Planck constant, J s.
        c_si: Speed of light, m / s.
        g_si: Newton's constant, m^3 / (kg s^2).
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
        """1 / (100 km/s/Mpc) in Gyr (Julian years)."""
        return self.mpc_m / 1e5 / 3.15576e16

    @property
    def neutrino_ratio(self):
        """rho_nu / rho_gamma per massless neutrino species, (7/8) (4/11)^(4/3)."""
        return 7 / 8 * (4 / 11) ** (4 / 3)

    @property
    def omega_gamma_h2(self):
        """Omega_gamma h^2 at t_cmb: (pi^2 / 15) (k_B T)^4 / (hbar c)^3 over rho_crit / h^2."""
        rho_gamma = math.pi**2 / 15 * (self.k_b_si * self.t_cmb) ** 4 / (self.hbar_si * self.c_si) ** 3
        return rho_gamma / (3 * (1e5 / self.mpc_m) ** 2 * self.c_si**2 / (8 * math.pi * self.g_si))

    @property
    def rho_critical_h2(self):
        """The critical density today for h = 1, M_sun / Mpc^3: 3 (100 km/s/Mpc)^2 / (8 pi G)."""
        return 3 * (1e5 / self.mpc_m) ** 2 / (8 * math.pi * self.g_si) * self.mpc_m**3 / self.solar_mass_kg

    @property
    def sigma_crit_prefactor(self):
        """c^2 / (4 pi G) in M_sun / Mpc: the prefactor of the critical surface density of lensing."""
        return self.c_si**2 / (4 * math.pi * self.g_si) * self.mpc_m / self.solar_mass_kg

    @property
    def neutrino_temperature_ratio(self):
        """T_nu / T_CMB of every species at n_eff: (4/11)^(1/3) (N_eff / 3)^(1/4) (CLASS's T_ncdm)."""
        return (4 / 11) ** (1 / 3) * (self.n_eff / 3) ** 0.25

    @property
    def neutrino_temperature_ev(self):
        """k_B T_nu today in eV, at t_cmb and n_eff."""
        return self.boltzmann_ev * self.t_cmb * self.neutrino_temperature_ratio


@dataclass(frozen=True)
class Sigma8Integral:
    """The integral of sigma(R) that turns sigma8 into A_s.

    Attributes:
        k_min: Smallest wavenumber, 1/Mpc.
        k_max: Largest wavenumber, 1/Mpc.
        n_k: Log-spaced wavenumbers.
        radius: Top-hat radius of sigma8, Mpc/h.
    """

    k_min: float = 1e-5
    k_max: float = 50.0
    n_k: int = 4000
    radius: float = 8.0


@dataclass(frozen=True)
class Background:
    """The expansion history and the distance tables.

    Attributes:
        neutrino_quadrature_nodes: Gauss-Laguerre nodes of the Fermi-Dirac integrals of massive neutrinos.
        distance_a_min: The distance and age integrals start at this scale factor (radiation domination).
        distance_n_a: Log-spaced scale factors of the distance tables.
    """

    neutrino_quadrature_nodes: int = 80
    distance_a_min: float = 1e-9
    distance_n_a: int = 4096


@dataclass(frozen=True)
class Growth:
    """The growth factor: the reference ODE and the growth networks.

    Attributes:
        quadrature_nodes: Gauss-Legendre nodes of the exact integral without radiation (a test of the ODE).
        ode_a_initial: Start of the ODE, deep in radiation domination, on the Meszaros growing mode.
        ode_steps: Fixed RK4 steps in ln a from ode_a_initial to a = 1.
        network_a_initial: Start of the domain of the LCDM growth network (deep in matter domination).
    """

    quadrature_nodes: int = 64
    ode_a_initial: float = 1e-6
    ode_steps: int = 4000
    network_a_initial: float = 1e-3

    @property
    def network_x_initial(self):
        """network_a_initial as x = ln a."""
        return math.log(self.network_a_initial)


@dataclass(frozen=True)
class ClassRuns:
    """CLASS, the reference: what it is asked for.

    Attributes:
        k_max: Largest wavenumber computed, 1/Mpc (beyond `SIGMA8.k_max`).
        z_max: Largest redshift computed.
        a_s: The amplitude of its runs (`Cosmology` normalises P(k) itself).
        k_norm: Wavenumber where the transfer function is normalised to 1, 1/Mpc.
    """

    k_max: float = 60.0
    z_max: float = 10.0
    a_s: float = 2.1e-9
    k_norm: float = 1e-5


@dataclass(frozen=True)
class Emulators:
    """What the emulators of CLASS assume, and the memory bounds of making their training data.

    Attributes:
        n_massive_nu: Degenerate massive neutrino species of the "nu", "nu_w" and "nu_w0wa" emulators.
        runs_per_chunk: CLASS runs between two growth integrations, to bound the memory.
        baseline_batch: Cosmologies per vectorised growth integration.
    """

    n_massive_nu: int = 3
    runs_per_chunk: int = 1024
    baseline_batch: int = 256


@dataclass(frozen=True)
class Halofit:
    """Halofit (Takahashi et al. 2012).

    Attributes:
        k_min: Smallest wavenumber of the sigma(R) integrals, 1/Mpc.
        k_max: Largest wavenumber, 1/Mpc.
        n_k: Log-spaced wavenumbers (200 per decade).
        sigma_precision: The smallest R has exp(-(k_max R)^2) equal to this (as in CLASS).
        min_k_nonlinear: Below this wavenumber (1/Mpc), P_NL = P_lin; it sets the largest R of the bisection.
        bisection_steps: Bisection steps in ln R for sigma(R) = 1, followed by one Newton step.
    """

    k_min: float = 1e-5
    k_max: float = 1e3
    n_k: int = 1600
    sigma_precision: float = 0.05
    min_k_nonlinear: float = 1e-4
    bisection_steps: int = 60


@dataclass(frozen=True)
class HaloModel:
    """The halo model: mass integrals, profiles and cluster counts.

    Attributes:
        log10_m_min: Smallest log10 mass (M_sun) of the integrals over mass.
        log10_m_max: Largest log10 mass.
        n_m: Masses (Simpson's rule in log10 M).
        cib_gauss_nodes: Gauss-Legendre nodes of the CIB's integral over subhalo luminosities.
        satellite_shear_gauss_nodes: Radial nodes of the satellite-shear transform (k R up to several hundred).
        satellite_shear_x_max: Largest x = k r of its tabulated angular kernel.
        satellite_shear_n_x: Points of that table.
        projection_gauss_nodes: Gauss-Legendre nodes of the projected profiles.
        projection_reach: Untruncated profiles are projected out to this many halo radii.
        counts_a_min: Cluster counts start at this scale factor by default (z = 9), as in CCL.
        einasto_gauss_nodes: Gauss-Legendre nodes of the truncated Einasto transform.
        einasto_q_min: Smallest k r_s of the table of the untruncated Einasto transform.
        einasto_q_max: Largest k r_s of that table.
        einasto_n_q: Points of that table.
    """

    log10_m_min: float = 8.0
    log10_m_max: float = 16.0
    n_m: int = 128
    cib_gauss_nodes: int = 96
    satellite_shear_gauss_nodes: int = 512
    satellite_shear_x_max: float = 2000.0
    satellite_shear_n_x: int = 100001
    projection_gauss_nodes: int = 128
    projection_reach: float = 1e4
    counts_a_min: float = 0.1
    einasto_gauss_nodes: int = 512
    einasto_q_min: float = 1e-4
    einasto_q_max: float = 1e6
    einasto_n_q: int = 4000


@dataclass(frozen=True)
class Trispectrum:
    """The trispectrum of two to four halos: its average over the angle between k1 and k2.

    Attributes:
        angle_min: Smallest angle between k1 and -k2 of the nodes; below it, one node.
        angle_split: Below this angle the nodes are in ln(angle), above it linear.
        n_small: Gauss-Legendre nodes below angle_split.
        n_large: Gauss-Legendre nodes above it.
        n_k: Points of the table of ln P(k) the averages interpolate.
        squeezed: Ratio of wavenumbers above which the cancellations of the 4-halo term are taken analytically.
    """

    angle_min: float = 1e-6
    angle_split: float = 0.3
    n_small: int = 96
    n_large: int = 48
    n_k: int = 2000
    squeezed: float = 3.0


@dataclass(frozen=True)
class Covariances:
    """The default tables of the non-Gaussian covariances, and the window of sigma_B^2.

    Attributes:
        tk3d_a_min: Smallest scale factor of the trispectrum tables (z = 9).
        tk3d_n_a: Scale factors of the tables, uniform up to 1.
        tk3d_k_min: Smallest wavenumber of the tables, 1/Mpc.
        tk3d_k_max: Largest wavenumber, 1/Mpc.
        tk3d_n_k: Log-spaced wavenumbers.
        disc_x_min: Smallest x = k R of the disc window of sigma_B^2.
        disc_x_max: Largest x.
        disc_n_x: Points of that window.
    """

    tk3d_a_min: float = 0.1
    tk3d_n_a: int = 64
    tk3d_k_min: float = 1e-4
    tk3d_k_max: float = 1e2
    tk3d_n_k: int = 160
    disc_x_min: float = 1e-4
    disc_x_max: float = 1e4
    disc_n_x: int = 4000


@dataclass(frozen=True)
class Limber:
    """Angular spectra in the Limber approximation.

    Attributes:
        n_z: Redshifts of the integral, uniform from z_min to the galaxies' largest redshift.
        z_min: Smallest redshift.
        z_min_low: Smallest redshift of the log-spaced grid that a kernel not vanishing at z = 0 needs (tSZ, CIB),
            and the covariances.
        z_low: Largest redshift of that log-spaced grid.
        n_z_low: Its points.
        n_z_high: Extra redshifts beyond the galaxies, uniform in ln(1 + z), up to a CMB source.
        z_power: Above this redshift P(k, z) is P(k, z_power) times [D(z) / D(z_power)]^2.
        k_min: Smallest wavenumber of the P(k, z) table, 1/Mpc.
        k_max: Largest wavenumber, 1/Mpc.
        n_k: Log-spaced wavenumbers.
        z_cmb_source: Default source plane of CMB lensing.
        isw_z_max: Default largest redshift of the ISW kernel.
    """

    n_z: int = 600
    z_min: float = 1e-3
    z_min_low: float = 1e-4
    z_low: float = 0.2
    n_z_low: int = 300
    n_z_high: int = 300
    z_power: float = 10.0
    k_min: float = 1e-5
    k_max: float = 1e3
    n_k: int = 800
    z_cmb_source: float = 1100.0
    isw_z_max: float = 6.0


@dataclass(frozen=True)
class NonLimber:
    """Angular spectra without the Limber approximation: FFTLog over ln(chi).

    Attributes:
        chi_min: Smallest comoving distance, Mpc.
        chi_max: Largest comoving distance, Mpc.
        n_chi: Log-spaced distances.
        bias: The power-law bias of the transform.
        k_min: Smallest wavenumber kept, 1/Mpc.
        k_max: Largest wavenumber kept, 1/Mpc.
        growth_k_min: Smallest wavenumber of the scale-dependent linear growth, 1/Mpc.
        growth_k_max: Largest one, 1/Mpc.
        n_growth: Log-spaced wavenumbers of that growth.
    """

    chi_min: float = 0.3
    chi_max: float = 2e4
    n_chi: int = 2048
    bias: float = 1.01
    k_min: float = 1e-5
    k_max: float = 1e3
    growth_k_min: float = 3e-5
    growth_k_max: float = 3.0
    n_growth: int = 16


@dataclass(frozen=True)
class FFTLog:
    """The FFTLog transforms of the correlation functions xi(r) and their multipoles.

    Attributes:
        k_min: Smallest wavenumber, 1/Mpc.
        k_max: Largest wavenumber, 1/Mpc.
        n: Log-spaced wavenumbers.
        bias: q: k^3 P k^-q decays at both ends of the grid.
    """

    k_min: float = 1e-5
    k_max: float = 1e4
    n: int = 2048
    bias: float = 1.5


@dataclass(frozen=True)
class PerturbationTheory:
    """One-loop perturbation theory (`jaxccl.nl_pt`).

    Attributes:
        k_min: Smallest wavenumber of the linear spectrum, 1/Mpc.
        k_max: Largest wavenumber, 1/Mpc.
        n_k: Log-spaced wavenumbers.
        nodes_per_octave: Nodes in q / k of the loop integrals.
        n_mu: Gauss-Legendre nodes in the angle.
        a_min: Smallest scale factor of the tabulated spectra.
        n_a: Scale factors of those tables.
    """

    k_min: float = 1e-5
    k_max: float = 1e3
    n_k: int = 2000
    nodes_per_octave: int = 22
    n_mu: int = 64
    a_min: float = 1 / 11
    n_a: int = 48


PHYSICS = Physics()
SIGMA8 = Sigma8Integral()
BACKGROUND = Background()
GROWTH = Growth()
CLASS = ClassRuns()
EMULATORS = Emulators()
HALOFIT = Halofit()
HALOS = HaloModel()
TRISPECTRUM = Trispectrum()
COVARIANCES = Covariances()
LIMBER = Limber()
NONLIMBER = NonLimber()
FFTLOG = FFTLog()
PERTURBATION = PerturbationTheory()

__all__ = ["BACKGROUND", "CLASS", "COVARIANCES", "EMULATORS", "FFTLOG", "GROWTH", "HALOFIT", "HALOS", "LIMBER",
           "NONLIMBER", "PERTURBATION", "PHYSICS", "SIGMA8", "TRISPECTRUM"]
