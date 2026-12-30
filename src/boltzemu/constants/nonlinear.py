"""The nonlinear matter spectrum: halofit and HMcode-2020."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Halofit:
    r"""Halofit (Takahashi et al. 2012).

    Attributes:
        k_min: Smallest wavenumber of the $\sigma(R)$ integrals, $\mathrm{Mpc}^{-1}$.
        k_max: Largest wavenumber, $\mathrm{Mpc}^{-1}$.
        n_k: Log-spaced wavenumbers (200 per decade).
        sigma_precision: The smallest $R$ has $e^{-(k_\mathrm{max} R)^2}$ equal to this (as in CLASS).
        min_k_nonlinear: Below this wavenumber ($\mathrm{Mpc}^{-1}$), $P_\mathrm{NL} = P_\mathrm{lin}$; it sets the
            largest $R$ of the search.
        n_r: Radii, uniform in $\ln R$, that bracket $\sigma(R) = 1$.
        newton_steps: Newton steps from that bracket to the root (three reach rounding).
        extension_decades: Decades of $k$ beyond `k_max` over which the $\sigma(R)$ integrals continue, the
            spectrum extrapolated as CCL extrapolates its tables (`backends.nonlinear.halofit`); they reach the
            nonlinear scale at high redshift, where it lies beyond `k_max`.
        extension_n_k: Log-spaced wavenumbers of that extension (200 per decade).
        direct_redshifts: Up to this many redshifts, the nonlinear scale is found at each.
        redshift_nodes: For more (an angular spectrum asks for hundreds), the nonlinear scale, the effective index and
            the curvature are found at this many redshifts, uniform in $\ln(1 + z)$, and interpolated (cubic) between
            them; the fit is then evaluated at every redshift with its own linear spectrum and background.
    """

    k_min: float = 1e-5
    k_max: float = 1e3
    n_k: int = 1600
    sigma_precision: float = 0.05
    min_k_nonlinear: float = 1e-4
    n_r: int = 128
    newton_steps: int = 4
    extension_decades: float = 6.0
    extension_n_k: int = 1200
    direct_redshifts: int = 48
    redshift_nodes: int = 64


@dataclass(frozen=True)
class HMcode:
    r"""HMcode-2020 (`backends.nonlinear.hmcode`): the numbers of Mead's reference implementation (HMcode-python and
    pyhalomodel), in its units ($h^{-1} M_\odot$, $h^{-1}\mathrm{Mpc}$, $h\,\mathrm{Mpc}^{-1}$), and the grids of the
    JAX calculation. The fitted coefficients of HMcode-2020 are written in its formulas.

    Attributes:
        newton_g: Newton's constant, $\mathrm{m^3\,kg^{-1}\,s^{-2}}$ (the reference's value).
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
        newton_steps: Newton steps to the nonlinear radius, from the two masses of the grid that bracket it.
        wiggle_sigma: Width of the Gaussian smoothing in $\ln k$ that isolates the wiggle.
        wiggle_k_min: Smallest wavenumber of the grid the wiggle is isolated on, $h\,\mathrm{Mpc}^{-1}$.
        wiggle_k_max: Largest wavenumber of that grid.
        wiggle_n_k: Log-spaced wavenumbers of that grid.
        wiggle_truncate: The smoothing kernel extends to this many widths (scipy's default).
        log10_t_agn: Default $\log_{10} T_\mathrm{AGN}$ of the feedback.
        direct_redshifts: Up to this many redshifts, the halo model is computed at each.
        redshift_nodes: For more (an angular spectrum asks for hundreds), the boost $P_\mathrm{NL}/P_\mathrm{L}$ is
            computed at this many redshifts, uniform in $\ln(1 + z)$ over those asked for, and interpolated (cubic in
            $\ln(1 + z)$, in $\ln$ of the boost); the linear spectrum is exact at every redshift. It is the most nodes,
            for redshifts from 0 to 10.
        direct_wavenumbers: Up to this many wavenumbers, the one-halo terms are computed at each.
        one_halo_n_k: For more, they are computed at this many, log-spaced over those asked for, and interpolated
            (cubic in $\ln k$, in $\ln$ of the term). They are smooth in $k$: the spectrum changes by 0.001% up to
            $k = 10\ \mathrm{Mpc}^{-1}$. Beyond $k \approx 30\ \mathrm{Mpc}^{-1}$ the integral over `n_mass` masses
            itself varies by 0.1% between neighbouring $k$, and both ways are as close to the integral over many
            more masses.
        nodes_per_unit: Nodes per unit of $\ln(1 + z)$ when the redshifts are known when compiling: as many as the
            range asked for needs, at the spacing of `redshift_nodes` over $0 \le z \le 10$ (0.01% of the boost), at
            least `direct_redshifts`.
    """

    newton_g: float = 6.6743e-11
    solar_mass: float = 1.9884e30
    mpc: float = 3.0857e22
    log10_mass_min: float = 0.0
    log10_mass_max: float = 18.0
    n_mass: int = 256
    k_min: float = 1e-5
    k_max: float = 1e5
    n_k: int = 1001
    sheth_tormen_p: float = 0.3
    sheth_tormen_q: float = 0.707
    bullock_gamma: float = 0.01
    dolag_z: float = 10.0
    a_initial: float = 1e-4
    growth_steps: int = 2000
    newton_steps: int = 4
    wiggle_sigma: float = 0.25
    wiggle_k_min: float = 1e-4
    wiggle_k_max: float = 1e2
    wiggle_n_k: int = 1001
    wiggle_truncate: float = 4.0
    log10_t_agn: float = 7.8
    direct_redshifts: int = 24
    redshift_nodes: int = 64
    direct_wavenumbers: int = 240
    one_halo_n_k: int = 160
    nodes_per_unit: float = 27.0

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
class BaryonicFeedback:
    r"""The default parameters of the baryon models, CCL's (`jaxccl.baryons`).

    Attributes:
        fbar: van Daalen et al. (2019): the baryon fraction of halos in units of the cosmic one.
        mc: Schneider & Teyssier (2015): the mass below which halos have lost half their gas, $M_\odot$.
        eta_b: Schneider & Teyssier: the extent of the ejected gas, in units of the virial radius.
        k_s: Schneider & Teyssier: the wavenumber of the stellar component, $h\,\mathrm{Mpc}^{-1}$.
    """

    fbar: float = 0.7
    mc: float = 1.2e14
    eta_b: float = 0.5
    k_s: float = 55.0


HALOFIT = Halofit()
HMCODE = HMcode()
BARYONS = BaryonicFeedback()
