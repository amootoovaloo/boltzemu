"""The halo model and its trispectrum."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HaloModel:
    r"""The halo model: mass integrals, profiles and cluster counts.

    Attributes:
        log10_m_min: Smallest $\log_{10}(M / M_\odot)$ of the integrals over mass.
        log10_m_max: Largest $\log_{10}(M / M_\odot)$.
        n_m: Masses (Simpson's rule in $\log_{10} M$).
        sigma_n_k: Log-spaced wavenumbers of $\sigma(M)$ over the range of `SIGMA8` (200 per decade, where
            $\sigma_8$ itself takes 600): $6 \times 10^{-5}$% in the halo-model spectra, 1.5 times faster.
        a_batch: Scale factors computed together in the loops over scale factor (`compiled.each_a`): 8 at a
            time is twice as fast as one, the same results, and a few hundred MB more memory.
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
    sigma_n_k: int = 1600
    a_batch: int = 8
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


HALOS = HaloModel()
TRISPECTRUM = Trispectrum()
