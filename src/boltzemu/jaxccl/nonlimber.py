"""Angular power spectra without the Limber approximation, for the linear spectrum.

With W the radial kernel of a term of a tracer and P the linear spectrum,

    C_ell = (2 / pi) int dk k^2 Delta_1(k) Delta_2(k),
    Delta(k) = f_ell int dchi W(chi) sqrt(P(k, z(chi))) B_ell(k chi),

    B_ell(x) = j_ell(x)          galaxy density, thermal SZ, CIB
               j_ell(x) / x^2    lensing, magnification, intrinsic alignments, CMB lensing, ISW
               j_ell''(x)        redshift-space distortions (W = -f n H)

which is exact in linear theory, where P(k, z1, z2)^2 = P(k, z1) P(k, z2). The method is the FKEM of Fang et al.
(2020, arXiv:1911.11947), CCL's: the integral over chi is a FFTLog on a fixed grid of ln(chi), so the Bessel functions
enter through their Mellin transforms, without sampling their oscillations. CCL takes the linear growth to be the
same at every k; here sqrt(P(k, z) / P(k, z_0)) keeps its dependence on k (near the horizon, and with massive
neutrinos): it is transformed at NONLIMBER_N_GROWTH wavenumbers and interpolated between them (cubic in ln k).

The nonlinear part of the spectrum lives on small scales, where Limber is accurate: cells.angular_cl_matrix adds
the Limber integral of P - P_linear. ell must be known when compiling (it sets the transforms); everything else,
the cosmology and the tracers, is differentiable.
"""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import loggamma

from boltzemu.constants import (
    NONLIMBER_BIAS,
    NONLIMBER_CHI_MAX,
    NONLIMBER_CHI_MIN,
    NONLIMBER_GROWTH_K_MAX,
    NONLIMBER_GROWTH_K_MIN,
    NONLIMBER_K_MAX,
    NONLIMBER_K_MIN,
    NONLIMBER_N_CHI,
    NONLIMBER_N_GROWTH,
)
from boltzemu.jaxccl.interpolation import cubic

CHI = np.geomspace(NONLIMBER_CHI_MIN, NONLIMBER_CHI_MAX, NONLIMBER_N_CHI)                 # Mpc
STEP = float(np.log(CHI[1] / CHI[0]))
SIZE, PAD = 2 * NONLIMBER_N_CHI, NONLIMBER_N_CHI // 2                                     # zero-padded transform
_CHI_0 = CHI[0] * np.exp(-PAD * STEP)
_K_ALL = np.exp(np.arange(SIZE) * STEP) / (_CHI_0 * np.exp((SIZE - 1) * STEP))            # reciprocal grid of chi
_KEPT = np.flatnonzero((_K_ALL >= NONLIMBER_K_MIN) & (_K_ALL <= NONLIMBER_K_MAX))
K = _K_ALL[_KEPT]                                                                         # 1/Mpc
GROWTH_K = np.geomspace(NONLIMBER_GROWTH_K_MIN, NONLIMBER_GROWTH_K_MAX, NONLIMBER_N_GROWTH)

DENSITY, LENSING, RSD = 0, 1, 2                                                           # which B_ell


@lru_cache(maxsize=16)
def _mellin(ell):
    """int dx x^(s - 1) B_ell(x) for the three B_ell, at s = NONLIMBER_BIAS + 2 pi i m / (SIZE STEP) in FFT order,
    times the phase of the reciprocal grids: shape (n_ell, 3, SIZE). ell a tuple."""
    m = np.fft.fftfreq(SIZE) * SIZE
    s = NONLIMBER_BIAS + 2j * np.pi * m / (SIZE * STEP)
    order = np.asarray(ell, dtype=float)[:, None]

    def bessel(power):
        return 2 ** (power - 2) * np.sqrt(np.pi) * np.exp(loggamma((order + power) / 2)
                                                          - loggamma((3 + order - power) / 2))

    shifted = bessel(s - 2)                                       # j_ell / x^2; and j_ell'' integrated by parts twice
    transforms = np.stack([bessel(s), shifted, (s - 1) * (s - 2) * shifted], axis=1)
    transforms = transforms * np.exp(-2j * np.pi * m / (SIZE * STEP) * np.log(_CHI_0 * _K_ALL[0]))
    transforms[..., SIZE // 2] = transforms[..., SIZE // 2].real                          # Nyquist term
    return transforms


def growth_on_chi(ln_k, ln_p, chi):
    """sqrt(P(k, z) / P(k, z_0)) at GROWTH_K on the grid CHI, from ln P (n_z, n_k) at the distances chi (n_z,),
    z_0 the first redshift: shape (n_growth, n_chi)."""
    at_k = cubic(jnp.log(jnp.asarray(GROWTH_K)), ln_k, ln_p.T)                             # (n_growth, n_z)
    return jnp.exp(0.5 * cubic(jnp.asarray(CHI), chi, (at_k - at_k[:, :1]).T)).T


def linear_cl(ell, chi, terms, growth, power):
    """C_ell for every pair of tracers: shape (n_tracers, n_tracers, n_ell).

    ell: concrete numbers. chi: (n_z,) distances the kernels are given at, terms: for each tracer a list of (B_ell
    (DENSITY, LENSING or RSD), W (n_z,), f_ell (n_ell,), species). growth: {species: growth_on_chi}, power:
    {species: P(K, z_0)}."""
    ell = tuple(np.atleast_1d(np.asarray(ell, dtype=float)).tolist())
    flat = [(i, *term) for i, tracer in enumerate(terms) for term in tracer]
    grid = jnp.asarray(CHI)
    kernels = cubic(grid, chi, jnp.stack([w for _, _, w, _, _ in flat], axis=1)).T          # (n_terms, n_chi)
    kernels = jnp.where((grid >= chi[0]) & (grid <= chi[-1]), kernels, 0.0)
    growths = jnp.stack([growth[species] for *_, species in flat])                          # (n_terms, n_growth, n_chi)
    values = kernels[:, None, :] * growths * grid ** (1 - NONLIMBER_BIAS)
    coefficients = jnp.fft.fft(jnp.pad(values, ((0, 0), (0, 0), (PAD, PAD))), axis=-1) / SIZE
    # between the wavenumbers of growth: cubic weights, (n_growth, n_k)
    weights = cubic(jnp.log(jnp.asarray(K)), jnp.log(jnp.asarray(GROWTH_K)), jnp.eye(len(GROWTH_K))).T
    amplitude = jnp.stack([jnp.sqrt(power[species]) for *_, species in flat]) * jnp.asarray(K) ** -NONLIMBER_BIAS
    factors = jnp.stack([jnp.asarray(f) for _, _, _, f, _ in flat], axis=1)                 # (n_ell, n_terms)
    kinds = np.array([kind for _, kind, *_ in flat])
    owner = jnp.asarray(np.eye(len(terms))[:, [i for i, *_ in flat]])                       # (n_tracers, n_terms)
    measure = 2 / np.pi * STEP * jnp.asarray(K) ** 3

    def one(at_ell):
        transforms, factor = at_ell
        series = jnp.real(jnp.fft.fft(coefficients * transforms[kinds][:, None, :], axis=-1))[..., _KEPT]
        delta = owner @ (factor[:, None] * amplitude * jnp.sum(series * weights, axis=1))   # (n_tracers, n_k)
        return (delta * measure) @ delta.T

    return jnp.moveaxis(jax.lax.map(one, (jnp.asarray(_mellin(ell)), factors)), 0, -1)
