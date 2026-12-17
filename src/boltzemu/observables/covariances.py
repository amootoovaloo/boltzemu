"""Gaussian covariance of angular power spectra, and the noise of shear and galaxy samples.

For tracers a, b, c, d and multipole bins of width Delta ell centred on ell, over a fraction f_sky of
the sky,

    Cov[C^ab_ell, C^cd_ell'] = delta_ell,ell' [ C~^ac C~^bd + C~^ad C~^bc ] / ((2 ell + 1) Delta ell f_sky),

with C~^ij = C^ij + delta_ij N^i: shape noise sigma_e^2 / n for cosmic shear (sigma_e per component),
shot noise 1 / n for galaxy counts, n the number density per steradian. Pure JAX: with C_ell from
cells.angular_cl_matrix, a Fisher matrix F = J^T Cov^-1 J follows from J = jax.jacfwd of the data vector.
"""

import jax.numpy as jnp
import numpy as np

ARCMIN2_PER_STERADIAN = (180 * 60 / np.pi) ** 2


def shape_noise(sigma_e, density_arcmin2):
    """N = sigma_e^2 / n for cosmic shear, sigma_e per shear component, n in galaxies per arcmin^2."""
    return sigma_e**2 / (density_arcmin2 * ARCMIN2_PER_STERADIAN)


def shot_noise(density_arcmin2):
    """N = 1 / n for galaxy counts, n in galaxies per arcmin^2."""
    return 1 / (density_arcmin2 * ARCMIN2_PER_STERADIAN)


def pairs(n_tracers):
    """The ordered pairs (i, j), i <= j, of the data vector."""
    return [(i, j) for i in range(n_tracers) for j in range(i, n_tracers)]


def data_vector(cl):
    """C_ell of every pair (i <= j) from a (n, n, n_ell) array, concatenated: shape (n_pairs n_ell,)."""
    return jnp.concatenate([cl[i, j] for i, j in pairs(cl.shape[0])])


def gaussian_covariance(cl, noise, ell, delta_ell, f_sky):
    """Covariance of data_vector(cl): shape (n_pairs n_ell, n_pairs n_ell), block-diagonal in ell.

    cl: (n, n, n_ell) signal spectra; noise: (n,) noise of each tracer (added to its auto-spectrum);
    ell, delta_ell: bin centres and widths, (n_ell,); f_sky: observed fraction of the sky."""
    n = cl.shape[0]
    total = cl + jnp.eye(n)[:, :, None] * jnp.asarray(noise, dtype=float)[:, None, None]
    modes = (2 * jnp.asarray(ell, dtype=float) + 1) * jnp.asarray(delta_ell, dtype=float) * f_sky
    blocks = []
    for a, b in pairs(n):
        row = []
        for c, d in pairs(n):
            row.append(jnp.diag((total[a, c] * total[b, d] + total[a, d] * total[b, c]) / modes))
        blocks.append(jnp.concatenate(row, axis=1))
    return jnp.concatenate(blocks, axis=0)
