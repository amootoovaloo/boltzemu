"""Baryonic feedback as a boost of the matter power spectrum, P_bar(k, z) = f(k, z) P(k, z) (CCL's baryons).

    baryons = bp.baryons.VanDaalen19(fbar=0.7)
    cl = bp.angular_cl(cosmo, shear, shear, ell, power=baryons)      # halofit times the boost

Each model is an Equinox module: a function (cosmo, k, z) -> P(k, z) of shape (n_z, n_k) that can be
passed as power to angular_cl, angular_cl_matrix and the correlation functions, and whose parameters
(fbar, log10_mc, ...) can be differentiated or vmapped like the cosmology's. base is the spectrum that
is boosted: halofit by default, or any such function.

    VanDaalen19     van Daalen et al. (2019), fitted at z = 0 for k <= 1 h/Mpc; no redshift dependence
    Schneider15     the baryonic correction model of Schneider & Teyssier (2015), as in CCL

The formulas, constants and units (k in h/Mpc inside the fits) are CCL's.
"""

import dataclasses
from typing import Callable, Optional

import equinox as eqx
import jax.numpy as jnp
import numpy as np

# default parameters, as CCL's: halo baryon fraction (van Daalen et al.); gas-ejection mass (M_sun), ratio of
# escape to ejection radii and stellar scale (h/Mpc) of Schneider & Teyssier
FBAR, LOG10_MC, ETA_B, K_S = 0.7, float(np.log10(1.2e14)), 0.5, 55.0

# van Daalen et al. (2019), Table 2 (fits of the suppression at z = 0), as in CCL: (a, b, c, d, e)
_VAN_DAALEN_19 = {"500c": (2.215, 0.1276, 1.309, -5.99, -0.5107), "200c": (2.111, 0.0038, 1.371, -5.816, -0.4005)}


def _halofit(cosmo, k, z):
    return cosmo.nonlinear_power(k, z)


class _Baryons(eqx.Module):
    """A boost of a power spectrum; subclasses define boost_factor(cosmo, k, z) of shape (n_z, *k.shape)."""

    def boost_factor(self, cosmo, k, z):
        raise NotImplementedError

    def include_baryonic_effects(self, cosmo, pk=None):
        """CCL's form: the boosted spectrum of pk (a function (cosmo, k, z) -> P; halofit if None)."""
        return dataclasses.replace(self, base=pk)

    def __call__(self, cosmo, k, z):
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        base = _halofit if self.base is None else self.base
        return base(cosmo, k, z) * self.boost_factor(cosmo, k, z)


class VanDaalen19(_Baryons):
    """f(k) = 1 - A exp(d fbar + e) / ((k/h)^-a + (k/h)^-b (c fbar)^(b - a)), A = 2^a + 2^b (c fbar)^(b - a):
    fbar is the halo baryon fraction in units of Omega_b / Omega_m; mass_def "500c" or "200c"."""

    fbar: float = FBAR
    mass_def: str = eqx.field(static=True, default="500c")
    base: Optional[Callable] = eqx.field(static=True, default=None)

    def __check_init__(self):
        if self.mass_def not in _VAN_DAALEN_19:
            raise ValueError(f"mass_def must be one of {tuple(_VAN_DAALEN_19)} for van Daalen et al. (2019)")

    def boost_factor(self, cosmo, k, z):
        a, b, c, d, e = _VAN_DAALEN_19[self.mass_def]
        kh = jnp.asarray(k, dtype=float) / cosmo.h
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        numerator = 2**a + 2**b * (c * self.fbar) ** (b - a)
        denominator = kh ** (-a) + kh ** (-b) * (c * self.fbar) ** (b - a)
        boost = 1 - numerator / denominator * jnp.exp(d * self.fbar + e)
        return jnp.broadcast_to(boost, z.shape + kh.shape)


class Schneider15(_Baryons):
    """Gas suppression G(k, z) = B / (1 + (k/k_g)^3) + 1 - B and stellar enhancement S(k) = 1 + (k/k_s)^2,
    with B(z) = (0.105 log10_mc - 1.27) / (1 + (z / 2.3)^2.5) and k_g = 0.7 (1 - B)^4 eta_b^-1.6 (k in h/Mpc):
    log10_mc the mass scale of gas ejection (M_sun), eta_b the ratio of escape to ejection radii, k_s in h/Mpc."""

    log10_mc: float = LOG10_MC
    eta_b: float = ETA_B
    k_s: float = K_S
    base: Optional[Callable] = eqx.field(static=True, default=None)

    def boost_factor(self, cosmo, k, z):
        kh = jnp.asarray(k, dtype=float) / cosmo.h
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float)).reshape((-1,) + (1,) * kh.ndim)
        b = (0.105 * self.log10_mc - 1.27) / (1 + (z / 2.3) ** 2.5)
        k_g = 0.7 * (1 - b) ** 4 * self.eta_b ** (-1.6)
        gas = b / (1 + (kh / k_g) ** 3) + 1 - b
        return gas * (1 + (kh / self.k_s) ** 2)
