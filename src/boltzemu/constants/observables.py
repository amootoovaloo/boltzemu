"""Angular spectra, correlation functions and covariances."""

from dataclasses import dataclass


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
        z_power: $z_p$, above which the spectrum follows the growth factor,

            $$
            P(k, z) = P(k, z_p) \left[\frac{D(z)}{D(z_p)}\right]^2.
            $$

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
        k_low_transfer: The large-scale wavenumber of CCL's approximation for a transfer that depends on $k$ and $a$
            together, $T(k, a) \approx T(k_\mathrm{low}, a)\, T(k, \bar a) / T(k_\mathrm{low}, \bar a)$, in
            $\mathrm{Mpc}^{-1}$.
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
    k_low_transfer: float = 1e-5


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


COVARIANCES = Covariances()
LIMBER = Limber()
NONLIMBER = NonLimber()
FFTLOG = FFTLog()
