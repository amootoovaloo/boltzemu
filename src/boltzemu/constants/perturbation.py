"""One-loop perturbation theory, Eulerian and Lagrangian."""

from dataclasses import dataclass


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
        n_azimuths: Azimuths of the tidal tensors' angular averages, exact for their harmonics up to 4.
    """

    k_min: float = 1e-5
    k_max: float = 1e3
    n_k: int = 2000
    nodes_per_octave: int = 22
    n_mu: int = 64
    a_min: float = 1 / 11
    n_a: int = 48
    n_azimuths: int = 8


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


PERTURBATION = PerturbationTheory()
LPT = LagrangianPT()
