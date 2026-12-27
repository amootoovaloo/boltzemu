"""Every fixed number of boltzemu, grouped by what uses it.

Each group is a frozen dataclass with one instance, named in capitals:

    from boltzemu.constants import PHYSICS, LIMBER
    PHYSICS.c_km_s           # 299792.458
    LIMBER.n_z               # redshifts of the Limber integral

Physical constants and conventions are in `PHYSICS`; the others are numerical settings (grids, quadrature nodes,
ranges) chosen so that the results are converged to well below the accuracy of the emulators. Units: Mpc, km/s, K,
eV and solar masses unless stated.

The emulators depend on some of these values (`PHYSICS.t_cmb`, `PHYSICS.n_eff`, `CLASS.k_norm`,
`EMULATORS.n_massive_nu`): each trained emulator records them, and is refused if they change
(`boltzemu.emulator.core.description`).
"""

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
    """

    neutrino_quadrature_nodes: int = 80
    distance_a_min: float = 1e-9
    distance_n_a: int = 4096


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


@dataclass(frozen=True)
class ClassRuns:
    r"""CLASS, the reference: what it is asked for.

    Attributes:
        k_max: Largest wavenumber computed, $\mathrm{Mpc}^{-1}$ (beyond `SIGMA8.k_max`).
        z_max: Largest redshift computed.
        a_s: The amplitude of its runs (`Cosmology` normalises $P(k)$ itself).
        k_norm: Wavenumber where the transfer function is normalised to one, $\mathrm{Mpc}^{-1}$.
    """

    k_max: float = 60.0
    z_max: float = 10.0
    a_s: float = 2.1e-9
    k_norm: float = 1e-5


@dataclass(frozen=True)
class Emulators:
    r"""What the emulators of CLASS assume, and the memory bounds of making their training data.

    Attributes:
        n_massive_nu: Degenerate massive neutrino species of the `"nu"`, `"nu_w"` and `"nu_w0wa"` emulators.
        runs_per_chunk: CLASS runs between two growth integrations, to bound the memory.
        baseline_batch: Cosmologies per vectorised growth integration.
    """

    n_massive_nu: int = 3
    runs_per_chunk: int = 1024
    baseline_batch: int = 256


@dataclass(frozen=True)
class Halofit:
    r"""Halofit (Takahashi et al. 2012).

    Attributes:
        k_min: Smallest wavenumber of the $\sigma(R)$ integrals, $\mathrm{Mpc}^{-1}$.
        k_max: Largest wavenumber, $\mathrm{Mpc}^{-1}$.
        n_k: Log-spaced wavenumbers (200 per decade).
        sigma_precision: The smallest $R$ has $e^{-(k_\mathrm{max} R)^2}$ equal to this (as in CLASS).
        min_k_nonlinear: Below this wavenumber ($\mathrm{Mpc}^{-1}$), $P_\mathrm{NL} = P_\mathrm{lin}$; it sets the
            largest $R$ of the bisection.
        bisection_steps: Bisection steps in $\ln R$ for $\sigma(R) = 1$, followed by one Newton step.
    """

    k_min: float = 1e-5
    k_max: float = 1e3
    n_k: int = 1600
    sigma_precision: float = 0.05
    min_k_nonlinear: float = 1e-4
    bisection_steps: int = 60


@dataclass(frozen=True)
class HMcode:
    r"""HMcode-2020 (`backends.nonlinear.hmcode`): the numbers of Mead's reference implementation (HMcode-python and
    pyhalomodel), in its units ($h^{-1} M_\odot$, $h^{-1}\mathrm{Mpc}$, $h\,\mathrm{Mpc}^{-1}$), and the grids of the
    JAX calculation. The fitted coefficients of HMcode-2020 are written in its formulas.

    Attributes:
        newton_g: Newton's constant, m^3 kg^-1 s^-2 (the reference's value).
        solar_mass: The Sun's mass, kg (the reference's value).
        mpc: A megaparsec, m (the reference's value).
        log10_mass_min: Smallest halo mass, $\log_{10}$ of $h^{-1} M_\odot$.
        log10_mass_max: Largest halo mass.
        n_mass: Log-spaced halo masses (the trapezoid rule in $\nu$ over them, as the reference).
        k_min: Smallest wavenumber of the $\sigma(R)$ and $\sigma_v$ integrals, $h\,\mathrm{Mpc}^{-1}$.
        k_max: Largest wavenumber of those integrals (the linear spectrum extrapolated beyond the emulators').
        n_k: Log-spaced wavenumbers of those integrals.
        sheth_tormen_p: $p$ of the Sheth & Tormen (1999) mass function.
        sheth_tormen_q: $q$ of the Sheth & Tormen (1999) mass function.
        bullock_gamma: Bullock et al. (2001): the formation mass is this fraction of the halo's.
        dolag_z: The redshift standing for infinity in the Dolag correction of the concentration.
        a_initial: Scale factor where HMcode's growth equation starts.
        growth_steps: RK4 steps in $\ln a$ of that equation, from `a_initial` to 1.
        bisection_steps: Bisection steps in $\ln R$ for the nonlinear radius, followed by one Newton step.
        wiggle_sigma: Width of the Gaussian smoothing in $\ln k$ that isolates the wiggle.
        wiggle_k_min: Smallest wavenumber of the grid the wiggle is isolated on, $h\,\mathrm{Mpc}^{-1}$.
        wiggle_k_max: Largest wavenumber of that grid.
        wiggle_n_k: Log-spaced wavenumbers of that grid.
        wiggle_truncate: The smoothing kernel extends to this many widths (scipy's default).
        log10_t_agn: Default $\log_{10} T_\mathrm{AGN}$ of the feedback.
        direct_redshifts: Up to this many redshifts, the halo model is computed at each.
        redshift_nodes: For more (an angular spectrum asks for hundreds), the boost $P_\mathrm{NL}/P_\mathrm{L}$ is
            computed at this many redshifts, uniform in $\ln(1 + z)$ over those asked for, and interpolated (cubic in
            $\ln(1 + z)$, in $\ln$ of the boost); the linear spectrum is exact at every redshift.
    """

    newton_g: float = 6.6743e-11
    solar_mass: float = 1.9884e30
    mpc: float = 3.0857e22
    log10_mass_min: float = 0.0
    log10_mass_max: float = 18.0
    n_mass: int = 256
    k_min: float = 1e-5
    k_max: float = 1e5
    n_k: int = 4001
    sheth_tormen_p: float = 0.3
    sheth_tormen_q: float = 0.707
    bullock_gamma: float = 0.01
    dolag_z: float = 10.0
    a_initial: float = 1e-4
    growth_steps: int = 2000
    bisection_steps: int = 60
    wiggle_sigma: float = 0.25
    wiggle_k_min: float = 1e-4
    wiggle_k_max: float = 1e2
    wiggle_n_k: int = 1001
    wiggle_truncate: float = 4.0
    log10_t_agn: float = 7.8
    direct_redshifts: int = 64
    redshift_nodes: int = 64

    @property
    def rho_critical(self):
        r"""The critical density for $h = 1$, $(h^{-1} M_\odot) / (h^{-1}\mathrm{Mpc})^3$, from the reference's
        constants."""
        g = self.newton_g * self.solar_mass / (self.mpc * 1e3**2)
        return 3 * 100.0**2 / (8 * math.pi * g)

    @property
    def delta_v_eds(self):
        r"""The virial overdensity of an Einstein-de Sitter universe, $18\pi^2$."""
        return 18 * math.pi**2

    @property
    def delta_c_eds(self):
        r"""The linear collapse threshold of an Einstein-de Sitter universe, $(3/20)(12\pi)^{2/3}$."""
        return (3 / 20) * (12 * math.pi) ** (2 / 3)


@dataclass(frozen=True)
class SetBuild:
    r"""Building an emulator set (`emulator.build`).

    Attributes:
        correction_chunk: Pairs of CLASS runs saved together while generating a correction's data.
        manifest_version: Format of a set's manifest, `set.json`.
        check_per_model: Cosmologies of the final check per model, inside the prior.
        check_combinations: Cosmologies of the final check combining the splits and lists of masses with
            $N_\mathrm{eff}$, `T_ncdm` and dark energy.
        check_seed: Seed of the final check's Sobol design.
        check_redshifts: Redshifts of the final check.
        check_k_min: Smallest wavenumber of the final check, $\mathrm{Mpc}^{-1}$.
        check_k_max: Largest wavenumber of the final check.
        check_n_k: Log-spaced wavenumbers of the final check.
    """

    correction_chunk: int = 512
    manifest_version: int = 1
    check_per_model: int = 32
    check_combinations: int = 64
    check_seed: int = 99
    check_redshifts: tuple = (0.0, 1.0, 3.0)
    check_k_min: float = 1e-4
    check_k_max: float = 10.0
    check_n_k: int = 120


@dataclass(frozen=True)
class HaloModel:
    r"""The halo model: mass integrals, profiles and cluster counts.

    Attributes:
        log10_m_min: Smallest $\log_{10}(M / M_\odot)$ of the integrals over mass.
        log10_m_max: Largest $\log_{10}(M / M_\odot)$.
        n_m: Masses (Simpson's rule in $\log_{10} M$).
        cib_gauss_nodes: Gauss-Legendre nodes of the CIB's integral over subhalo luminosities.
        satellite_shear_gauss_nodes: Radial nodes of the satellite-shear transform ($kR$ up to several hundred).
        satellite_shear_x_max: Largest $x = kr$ of its tabulated angular kernel.
        satellite_shear_n_x: Points of that table.
        projection_gauss_nodes: Gauss-Legendre nodes of the projected profiles.
        projection_reach: Untruncated profiles are projected out to this many halo radii.
        counts_a_min: Cluster counts start at this scale factor by default ($z = 9$), as in CCL.
        einasto_gauss_nodes: Gauss-Legendre nodes of the truncated Einasto transform.
        einasto_q_min: Smallest $k r_s$ of the table of the untruncated Einasto transform.
        einasto_q_max: Largest $k r_s$ of that table.
        einasto_n_q: Points of that table.
        fourier_n_per_decade: Log-spaced radii per decade of the FFTLog that transforms a profile of one's own
            (`HaloProfile`).
        fourier_x_min: Its smallest radius, in halo radii.
        fourier_padding: Its largest radius, in radii of the profile's edge (zeros beyond the edge).
        fourier_bias: The power-law bias of that transform: below $3 - \gamma$ for a cusp $\rho \propto r^{-\gamma}$,
            which the periodic transform places beyond its largest radius (0.5 serves cusps to $r^{-2}$).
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
    fourier_n_per_decade: int = 200
    fourier_x_min: float = 1e-10
    fourier_padding: float = 100.0
    fourier_bias: float = 0.5


@dataclass(frozen=True)
class Trispectrum:
    r"""The trispectrum of two to four halos: its average over the angle between $\mathbf{k}_1$ and $\mathbf{k}_2$.

    Attributes:
        angle_min: Smallest angle between $\mathbf{k}_1$ and $-\mathbf{k}_2$ of the nodes; below it, one node.
        angle_split: Below this angle the nodes are uniform in its logarithm, above it linear.
        n_small: Gauss-Legendre nodes below `angle_split`.
        n_large: Gauss-Legendre nodes above it.
        n_k: Points of the table of $\ln P(k)$ the averages interpolate.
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
    r"""The default tables of the non-Gaussian covariances, and the window of $\sigma_B^2$.

    Attributes:
        tk3d_a_min: Smallest scale factor of the trispectrum tables ($z = 9$).
        tk3d_n_a: Scale factors of the tables, uniform up to 1.
        tk3d_k_min: Smallest wavenumber of the tables, $\mathrm{Mpc}^{-1}$.
        tk3d_k_max: Largest wavenumber, $\mathrm{Mpc}^{-1}$.
        tk3d_n_k: Log-spaced wavenumbers.
        disc_x_min: Smallest $x = kR$ of the disc window of $\sigma_B^2$.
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
    r"""Angular spectra in the Limber approximation.

    Attributes:
        n_z: Redshifts of the integral, uniform from `z_min` to the galaxies' largest redshift.
        z_min: Smallest redshift.
        z_min_low: Smallest redshift of the log-spaced grid that a kernel not vanishing at $z = 0$ needs (tSZ, CIB),
            and the covariances.
        z_low: Largest redshift of that log-spaced grid.
        n_z_low: Its points.
        n_z_high: Extra redshifts beyond the galaxies, uniform in $\ln(1 + z)$, up to a CMB source.
        kernel_jump: A tracer's kernel of one's own jumps where it changes between two nodes by more than this fraction
            of its largest value: the grid has points at both nodes.
        kernel_jumps_max: Above this many jumps (a noisy kernel), only the kernel's ends are grid points.
        edge_shift: Relative offset of the grid points either side of a kernel's edge, so that the trapezoid rule
            keeps the edge sharp: a step of a tracer's kernel, or the last redshift of a galaxy sample (as CCL, its
            $n(z)$ is zero beyond).
        z_power: Above this redshift $P(k, z) = P(k, z_p)\, [D(z) / D(z_p)]^2$, $z_p$ = `z_power`.
        k_min: Smallest wavenumber of the $P(k, z)$ table, $\mathrm{Mpc}^{-1}$.
        k_max: Largest wavenumber, $\mathrm{Mpc}^{-1}$.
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
    kernel_jump: float = 0.05
    kernel_jumps_max: int = 32
    edge_shift: float = 1e-9
    z_power: float = 10.0
    k_min: float = 1e-5
    k_max: float = 1e3
    n_k: int = 800
    z_cmb_source: float = 1100.0
    isw_z_max: float = 6.0


@dataclass(frozen=True)
class NonLimber:
    r"""Angular spectra without the Limber approximation: FFTLog over $\ln\chi$.

    Attributes:
        chi_min: Smallest comoving distance, Mpc.
        chi_max: Largest comoving distance, Mpc.
        n_chi: Log-spaced distances.
        bias: The power-law bias of the transform.
        k_min: Smallest wavenumber kept, $\mathrm{Mpc}^{-1}$.
        k_max: Largest wavenumber kept, $\mathrm{Mpc}^{-1}$.
        growth_k_min: Smallest wavenumber of the scale-dependent linear growth, $\mathrm{Mpc}^{-1}$.
        growth_k_max: Largest one, $\mathrm{Mpc}^{-1}$.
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
    r"""The FFTLog transforms of the correlation functions $\xi(r)$ and their multipoles.

    Attributes:
        k_min: Smallest wavenumber, $\mathrm{Mpc}^{-1}$.
        k_max: Largest wavenumber, $\mathrm{Mpc}^{-1}$.
        n: Log-spaced wavenumbers.
        bias: $q$, such that $k^3 P(k)\, k^{-q}$ decays at both ends of the grid.
    """

    k_min: float = 1e-5
    k_max: float = 1e4
    n: int = 2048
    bias: float = 1.5


@dataclass(frozen=True)
class PerturbationTheory:
    r"""One-loop perturbation theory (`jaxccl.nl_pt`).

    Attributes:
        k_min: Smallest wavenumber of the linear spectrum, $\mathrm{Mpc}^{-1}$.
        k_max: Largest wavenumber, $\mathrm{Mpc}^{-1}$.
        n_k: Log-spaced wavenumbers.
        nodes_per_octave: Nodes in $q/k$ of the loop integrals.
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


@dataclass(frozen=True)
class LagrangianPT:
    r"""Lagrangian perturbation theory (`jaxccl.lpt`): the grids and settings of velocileptors' resummed,
    k-expanded CLEFT, which CCL's `LagrangianPTCalculator` uses, in its units ($h\,\mathrm{Mpc}^{-1}$,
    $h^{-1}\mathrm{Mpc}$).

    Attributes:
        n_grid: Log-spaced points of the internal $k$ and $q$ grids.
        log10_k_min: Smallest internal $k$, $\log_{10}$ of $h\,\mathrm{Mpc}^{-1}$; the $q$ grid spans the inverse.
        log10_k_max: Largest internal $k$.
        cutoff: The linear spectrum is multiplied by $\exp[-(k/k_c)^2]$, $k_c$ in $h\,\mathrm{Mpc}^{-1}$.
        n_bessel: Spherical Bessel orders of the transforms, $j_0$ to $j_{n-1}$.
        r_bao: Scale of the BAO damping, $\Sigma^2 = X(r) + Y(r)$, $h^{-1}\mathrm{Mpc}$.
        nowiggle_k_min: Smallest $k$ of the wiggle/no-wiggle split (Wallisch's discrete sine transform).
        nowiggle_k_max: Largest $k$ of that split; outside it the no-wiggle spectrum is zero, as in velocileptors.
        nowiggle_log2_n: $\log_2$ of the points of the split's linear grid.
        nowiggle_smoothing: Width, in points, of the Gaussian smoothing that locates the BAO in the sine transform.
        nowiggle_window: Points on each side of the BAO's gap in the transform through which the spline that bridges
            it is fitted (the reference fits all of them; the spline's memory decays by about 4 per point).
        nowiggle_gap: Largest gap that can be bridged, in points.
        k_per_decade: CCL's default sampling of the calculator's $k$, per decade.
    """

    n_grid: int = 4000
    log10_k_min: float = -4.0
    log10_k_max: float = 3.0
    cutoff: float = 20.0
    n_bessel: int = 5
    r_bao: float = 110.0
    nowiggle_k_min: float = 1e-3
    nowiggle_k_max: float = 10.0
    nowiggle_log2_n: int = 16
    nowiggle_smoothing: float = 4.0
    nowiggle_window: int = 40
    nowiggle_gap: int = 192
    k_per_decade: int = 20


PHYSICS = Physics()
SIGMA8 = Sigma8Integral()
BACKGROUND = Background()
GROWTH = Growth()
CLASS = ClassRuns()
EMULATORS = Emulators()
HMCODE = HMcode()


@dataclass(frozen=True)
class CCLPhysicalConstants:
    r"""CCL's `physical_constants` (CCL 3.3), with CCL's names and values, for scripts that read them (`jaxccl.compat`).
    boltzemu's own computations use `PHYSICS`.

    Attributes:
        CLIGHT: Speed of light, m/s.
        CLIGHT_HMPC: $c / (100\,\mathrm{km\,s^{-1}})$, $h^{-1}\mathrm{Mpc}$.
        DELTAM12_sq: $\Delta m^2_{21}$, $\mathrm{eV}^2$.
        DELTAM13_sq_neg: $\Delta m^2_{31}$ of the inverted hierarchy, $\mathrm{eV}^2$.
        DELTAM13_sq_pos: $\Delta m^2_{31}$ of the normal hierarchy, $\mathrm{eV}^2$.
        EV_IN_J: An electron-volt, J.
        GNEWT: Newton's constant, $\mathrm{m^3\,kg^{-1}\,s^{-2}}$.
        HPLANCK: Planck's constant, J s.
        KBOLTZ: Boltzmann's constant, J/K.
        MPC_TO_METER: A megaparsec, m.
        RHO_CRITICAL: The critical density over $h^2$, $M_\odot\,\mathrm{Mpc}^{-3}$.
        SOLAR_MASS: The Sun's mass, kg.
        STBOLTZ: Stefan-Boltzmann's constant, $\mathrm{W\,m^{-2}\,K^{-4}}$.
        YEAR: A year, s.
    """

    CLIGHT: float = 299792458.0
    CLIGHT_HMPC: float = 2997.92458
    DELTAM12_sq: float = 7.62e-05
    DELTAM13_sq_neg: float = -0.00243
    DELTAM13_sq_pos: float = 0.00255
    EV_IN_J: float = 1.602176634e-19
    GNEWT: float = 6.6743e-11
    HPLANCK: float = 6.62607015e-34
    KBOLTZ: float = 1.380649e-23
    MPC_TO_METER: float = 3.085677581491367e22
    RHO_CRITICAL: float = 277536627203.6856
    SOLAR_MASS: float = 1.988409871e30
    STBOLTZ: float = 5.670374419e-08
    YEAR: float = 31558149.7635456


@dataclass(frozen=True)
class CCLDefaultParams:
    """CCL's `DefaultParams` (CCL 3.3): its default CMB temperature (K) and massive-neutrino temperature (in units of
    it), for scripts that read them (`jaxccl.compat`). boltzemu's defaults are `PHYSICS`'s, CLASS's."""

    T_CMB: float = 2.7255
    T_ncdm: float = 0.71611


@dataclass(frozen=True)
class CCLGSLParams:
    """CCL's `gsl_params` (CCL 3.3): the tolerances of its GSL integrals and root finders, with CCL's defaults.
    boltzemu integrates on fixed grids, so they have no effect (`jaxccl.compat`)."""

    EPS_SCALEFAC_GROWTH: float = 1e-06
    INTEGRATION_DISTANCE_EPSREL: float = 1e-06
    INTEGRATION_EPSREL: float = 0.0001
    INTEGRATION_GAUSS_KRONROD_POINTS: int = 4
    INTEGRATION_KNL_EPSREL: float = 1e-05
    INTEGRATION_LIMBER_EPSREL: float = 0.0001
    INTEGRATION_LIMBER_GAUSS_KRONROD_POINTS: int = 4
    INTEGRATION_SIGMAR_EPSREL: float = 1e-05
    LENSING_KERNEL_SPLINE_INTEGRATION: bool = True
    NZ_NORM_SPLINE_INTEGRATION: bool = True
    N_ITERATION: int = 1000
    ODE_GROWTH_EPSREL: float = 1e-06
    ROOT_EPSREL: float = 0.0001
    ROOT_N_ITERATION: int = 1000


@dataclass(frozen=True)
class CCLSplineParams:
    """CCL's `spline_params` (CCL 3.3), with CCL's defaults. The sampling of P(k, a) tables (`A_SPLINE_*_PK`,
    `A_SPLINE_MAX`, `K_MIN`, `K_MAX`, `N_K`) sets `get_pk_spline_a` and `get_pk_spline_lk`, as in CCL; the others have
    no effect (`jaxccl.compat`)."""

    A_SPLINE_MAX: float = 1.0
    A_SPLINE_MIN: float = 0.1
    A_SPLINE_MINLOG: float = 0.0001
    A_SPLINE_MINLOG_PK: float = 0.01
    A_SPLINE_MINLOG_SM: float = 0.01
    A_SPLINE_MIN_PK: float = 0.1
    A_SPLINE_MIN_SM: float = 0.1
    A_SPLINE_NA: int = 250
    A_SPLINE_NA_PK: int = 40
    A_SPLINE_NA_SM: int = 13
    A_SPLINE_NLOG: int = 250
    A_SPLINE_NLOG_PK: int = 11
    A_SPLINE_NLOG_SM: int = 6
    A_SPLINE_TYPE: object = None
    CORR_SPLINE_TYPE: object = None
    DCHI_INTEGRATION: float = 5.0
    DLOGK_INTEGRATION: float = 0.025
    D_SPLINE_TYPE: object = None
    ELL_MAX_CORR: float = 60000.0
    ELL_MIN_CORR: float = 0.01
    K_MAX: float = 1000.0
    K_MAX_SPLINE: float = 50.0
    K_MIN: float = 5e-05
    K_SPLINE_TYPE: object = None
    LOGM_SPLINE_DELTA: float = 0.025
    LOGM_SPLINE_MAX: float = 17.0
    LOGM_SPLINE_MIN: float = 6.0
    LOGM_SPLINE_NM: int = 50
    M_SPLINE_TYPE: object = None
    N_ELL_CORR: int = 5000
    N_K: int = 167
    N_K_3DCOR: int = 100000
    PLIN_SPLINE_TYPE: object = None
    PNL_SPLINE_TYPE: object = None


SET_BUILD = SetBuild()
HALOFIT = Halofit()
HALOS = HaloModel()
TRISPECTRUM = Trispectrum()
COVARIANCES = Covariances()
LIMBER = Limber()
NONLIMBER = NonLimber()
FFTLOG = FFTLog()
PERTURBATION = PerturbationTheory()
LPT = LagrangianPT()
CCL_PHYSICAL_CONSTANTS = CCLPhysicalConstants()
CCL_DEFAULT_PARAMS = CCLDefaultParams()
CCL_GSL_PARAMS = CCLGSLParams()
CCL_SPLINE_PARAMS = CCLSplineParams()

__all__ = [
    "BACKGROUND",
    "CCL_DEFAULT_PARAMS",
    "CCL_GSL_PARAMS",
    "CCL_PHYSICAL_CONSTANTS",
    "CCL_SPLINE_PARAMS",
    "CLASS",
    "COVARIANCES",
    "EMULATORS",
    "FFTLOG",
    "GROWTH",
    "HALOFIT",
    "HALOS",
    "HMCODE",
    "LIMBER",
    "LPT",
    "NONLIMBER",
    "PERTURBATION",
    "PHYSICS",
    "SET_BUILD",
    "SIGMA8",
    "TRISPECTRUM",
]
