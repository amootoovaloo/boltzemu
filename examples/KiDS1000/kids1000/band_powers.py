r"""From angular power spectra to band powers, as one matrix.

The band powers are measured from correlation functions on a finite range of angles, so each one is a weighted integral
of $C_\ell$ over all multipoles (Joachimi et al. 2021, arXiv:2007.01844, section 3):

$$
\mathcal{C}_{E,l} = \frac{1}{2 \mathcal{N}_l} \int d\ell\, \ell\, C_\ell \int d\theta\, \theta\, T(\theta)
\left[J_0(\ell\theta)\, g_+^l(\theta) + J_4(\ell\theta)\, g_-^l(\theta)\right],
$$

with $\mathcal{N}_l = \ln(\ell_\mathrm{up} / \ell_\mathrm{lo})$ and, for a top-hat band from $\ell_\mathrm{lo}$ to
$\ell_\mathrm{up}$,

$$
g_+^l(\theta) = \frac{1}{\theta^2} \left[x J_1(x)\right]_{\theta\ell_\mathrm{lo}}^{\theta\ell_\mathrm{up}}, \qquad
g_-^l(\theta) = \frac{1}{\theta^2}
\left[\left(x - \frac{8}{x}\right) J_1(x) - 8 J_2(x)\right]_{\theta\ell_\mathrm{lo}}^{\theta\ell_\mathrm{up}}.
$$

$T(\theta)$ selects the measured angles, with smooth edges. None of this depends on the cosmology: it is computed once,
with numpy, and the likelihood only multiplies by the matrix.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j0, j1, jv

from kids1000.config import BandPowerConfig

# one arcminute in radians
ARCMIN = np.pi / 180 / 60


def band_edges(config: BandPowerConfig) -> np.ndarray:
    """The edges of the log-spaced bands, (n_bands + 1,)."""
    return np.geomspace(*config.ell_range, config.n_bands + 1)


def apodisation(ln_theta: np.ndarray, ln_low: float, ln_high: float, width: float) -> np.ndarray:
    r"""$T(\theta)$: one inside the range, falling to zero as a squared cosine in $\ln\theta$ over `width`, centred on
    each end."""
    if width == 0:
        return ((ln_theta >= ln_low) & (ln_theta <= ln_high)).astype(float)
    rise = np.clip((ln_theta - ln_low) / width + 0.5, 0, 1)
    fall = np.clip((ln_high - ln_theta) / width + 0.5, 0, 1)
    return np.sin(np.pi / 2 * rise) ** 2 * np.sin(np.pi / 2 * fall) ** 2


def _j4(x: np.ndarray) -> np.ndarray:
    """The Bessel function J_4."""
    return jv(4, x)


def _g_plus(x: np.ndarray) -> np.ndarray:
    r"""$\theta^2 g_+$ at one edge of a band, $x = \theta\ell$ (module docstring)."""
    return x * j1(x)


def _g_minus(x: np.ndarray) -> np.ndarray:
    r"""$\theta^2 g_-$ at one edge of a band. It tends to -4 at zero, which cancels between the two edges."""
    return (x - 8 / x) * j1(x) - 8 * jv(2, x)


def window_functions(ell: np.ndarray, config: BandPowerConfig) -> np.ndarray:
    r"""$W_l(\ell)$, such that $\mathcal{C}_{E,l} = \int d\ln\ell\, W_l(\ell)\, C_\ell$: (n_bands, n_ell)."""
    edges = band_edges(config)
    low, high = (np.log(theta * ARCMIN) for theta in config.theta_range)
    margin = config.apodisation_width / 2
    ln_theta = np.linspace(low - margin, high + margin, config.n_theta)
    theta = np.exp(ln_theta)
    step = np.full(config.n_theta, ln_theta[1] - ln_theta[0])
    step[[0, -1]] /= 2
    # theta dtheta T(theta) = theta^2 T dln(theta), and theta^2 cancels the 1 / theta^2 of g
    weight = step * apodisation(ln_theta, low, high, config.apodisation_width)
    plus = np.diff(_g_plus(edges[:, None] * theta), axis=0) * weight
    minus = np.diff(_g_minus(edges[:, None] * theta), axis=0) * weight
    normalisation = np.diff(np.log(edges))[:, None]
    window = np.empty((config.n_bands, len(ell)))
    for block in np.array_split(np.arange(len(ell)), max(1, len(ell) // 256)):  # keeps the Bessel tables small
        x = ell[block, None] * theta
        window[:, block] = plus @ j0(x).T + minus @ _j4(x).T
    return window * ell**2 / (2 * normalisation)


def band_power_matrix(ell: np.ndarray, config: BandPowerConfig) -> np.ndarray:
    r"""The matrix $M$ with $\mathcal{C}_{E,l} = \sum_i M_{li}\, C_{\ell_i}$: (n_bands, n_ell).

    Between the multipoles given, $\ell\, C_\ell$ (which varies slowly) is a cubic spline in $\ln\ell$. A spline is
    linear in the values it passes through, so the interpolation and the integral are one matrix.
    """
    fine = np.geomspace(ell[0], ell[-1], config.n_ell_window)
    ln_fine = np.log(fine)
    step = np.full(len(fine), ln_fine[1] - ln_fine[0])
    step[[0, -1]] /= 2
    basis = CubicSpline(np.log(ell), np.diag(ell))(ln_fine) / fine[:, None]  # C at fine, for C = 1 at each ell
    return (window_functions(fine, config) * step) @ basis
