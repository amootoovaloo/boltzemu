"""CCL's names and call signatures for boltzemu's functions, so that code written for CCL reads the same:

    import boltzemu as bp

    cosmo = bp.Cosmology(Omega_c=0.27, Omega_b=0.05, h=0.67, n_s=0.965, sigma8=0.81, transfer="emulator")
    chi = bp.comoving_radial_distance(cosmo, a)
    pk = bp.linear_matter_power(cosmo, k, a)
    shear = bp.WeakLensingTracer(cosmo, dndz=(z, n), ia_bias=(z, a_ia))
    counts = bp.NumberCountsTracer(cosmo, has_rsd=False, dndz=(z, n), bias=(z, b))
    cl = bp.angular_cl(cosmo, counts, shear, ell)
    xi = bp.correlation(cosmo, ell=ell, C_ell=cl, theta=theta, type="NG")

As in CCL, a scalar scale factor a gives an array shaped like k (or R, or r); an array of a adds a
leading axis. The distance functions (boltzemu.observables.distances) already have CCL's names and are
exported unchanged. The tracers take cosmo only for CCL's signature: boltzemu builds the kernels when the
spectra are computed, so one tracer serves any cosmology.

p_of_k_a, as in CCL, replaces the spectrum: a function (cosmo, k, z) -> P(k, z) of shape (n_z, n_k),
such as a baryon model (BaryonsvanDaalen19, BaryonsSchneider15). It is called with the cosmology of each
spectrum (cold dark matter and baryons, or all matter), which boltzemu keeps apart where CCL does not.

What differs from CCL: angular spectra are Limber only; correlation's "fftlog" method is an exact Bessel
sum here; P(k, z) is a function, not a Pk2D table.
"""

import jax.numpy as jnp
import numpy as np

from boltzemu.constants import ISW_Z_MAX, Z_CMB_SOURCE
from boltzemu.observables import baryons, cells, correlations, halos, power


def _at_a(values, a):
    """Drop the leading scale-factor axis when a is a number, as CCL does."""
    return values[0] if np.ndim(a) == 0 else values


def linear_matter_power(cosmo, k, a):
    """Linear P(k, a) in Mpc^3, k in 1/Mpc."""
    return _at_a(power.linear_power(cosmo, k, a), a)


def nonlin_matter_power(cosmo, k, a):
    """Nonlinear P(k, a) in Mpc^3 (halofit), k in 1/Mpc."""
    return _at_a(power.nonlinear_power(cosmo, k, a), a)


def sigmaR(cosmo, R, a=1.0):
    """sigma(R, a) of the linear spectrum, top-hat radius R in Mpc."""
    return _at_a(power.sigma_r(cosmo, R, a), a)


def sigmaM(cosmo, M, a):  # noqa: N802 (CCL's names)
    """sigma(M, a) of the linear spectrum at the Lagrangian radius of mass M (M_sun)."""
    values = halos.sigma_m(cosmo, jnp.atleast_1d(jnp.asarray(M, dtype=float)), a)
    return values[0] if np.ndim(M) == 0 else values


def sigma8(cosmo):
    """sigma8 today, of the linear spectrum of cosmo.matter."""
    return power.sigma8(cosmo)[0]


def growth_factor(cosmo, a):
    """D(a), normalised to D(1) = 1."""
    return _at_a(power.growth_factor(cosmo, a), a)


def growth_rate(cosmo, a):
    """f(a) = d ln D / d ln a."""
    return _at_a(power.growth_rate(cosmo, a), a)


def CMBLensingTracer(cosmo, *, z_source=Z_CMB_SOURCE):  # CCL's name
    """Lensing convergence of a source plane at z_source (the CMB by default)."""
    return cells.CMBLensing(z_source=float(z_source))


def ISWTracer(cosmo, *, z_max=ISW_Z_MAX):  # CCL's name
    """The integrated Sachs-Wolfe temperature anisotropy (kelvin) from structure at z <= z_max."""
    return cells.ISW(z_max=float(z_max))


def _on(z, pair):
    """CCL's (z, values) pair interpolated onto the redshifts z of dndz; None stays None."""
    if pair is None:
        return None
    z_values, values = (jnp.asarray(v, dtype=float) for v in pair)
    if z_values.shape == z.shape and bool(jnp.all(z_values == z)):
        return values
    return jnp.interp(z, z_values, values)


def WeakLensingTracer(cosmo, *, dndz, has_shear=True, ia_bias=None, use_A_ia=True):
    """Cosmic shear of sources with dndz = (z, n(z)); ia_bias = (z, A_IA(z)) for NLA intrinsic alignments."""
    if not has_shear or not use_A_ia:
        raise NotImplementedError("only has_shear=True with use_A_ia=True (CCL's defaults) is supported")
    z, nz = (jnp.asarray(v, dtype=float) for v in dndz)
    return cells.WeakLensing(z, nz, _on(z, ia_bias))


def NumberCountsTracer(cosmo, *, dndz, bias=None, mag_bias=None, has_rsd):
    """Galaxy clustering of a sample with dndz = (z, n(z)), linear bias = (z, b(z)), optional
    magnification bias mag_bias = (z, s(z)) and redshift-space distortions."""
    if bias is None:
        raise NotImplementedError("a bias (z, b(z)) is required: tracers without a density term are not supported")
    z, nz = (jnp.asarray(v, dtype=float) for v in dndz)
    return cells.NumberCounts(z, nz, _on(z, bias), _on(z, mag_bias), rsd=has_rsd)


def _power_function(p_of_k_a):
    """CCL's p_of_k_a: None or "delta_matter:delta_matter" (halofit), or a function (cosmo, k, z) -> P."""
    if p_of_k_a is None or p_of_k_a == "delta_matter:delta_matter":
        return None
    if callable(p_of_k_a):
        return p_of_k_a
    raise ValueError("p_of_k_a must be 'delta_matter:delta_matter' or a function (cosmo, k, z) -> P(k, z)")


def angular_cl(cosmo, tracer1, tracer2, ell, *, p_of_k_a=None, nonlinear=True):
    """Limber C_ell of two tracers; p_of_k_a replaces halofit (see the module docstring), and
    nonlinear=False (boltzemu's own option) gives the linear spectrum instead."""
    return cells.angular_cl(cosmo, tracer1, tracer2, ell, nonlinear, power=_power_function(p_of_k_a))


def BaryonsvanDaalen19(fbar=baryons.FBAR, mass_def="500c"):  # CCL's name
    """van Daalen et al. (2019): boltzemu.observables.baryons.VanDaalen19."""
    return baryons.VanDaalen19(fbar=fbar, mass_def=mass_def)


def BaryonsSchneider15(log10Mc=baryons.LOG10_MC, eta_b=baryons.ETA_B, k_s=baryons.K_S):  # CCL's names
    """Schneider & Teyssier (2015): boltzemu.observables.baryons.Schneider15."""
    return baryons.Schneider15(log10_mc=log10Mc, eta_b=eta_b, k_s=k_s)


def correlation(cosmo, *, ell, C_ell, theta, type="NN", method="fftlog"):
    """Angular correlation function at theta (degrees) from C_ell at ell; type "NN", "NG", "GG+" or "GG-"."""
    methods = {"fftlog": "bessel", "bessel": "bessel", "legendre": "legendre"}
    return correlations.angular_correlation(ell, C_ell, theta, type, methods[method])


def correlation_3d(cosmo, *, r, a, p_of_k_a=None):
    """xi(r, a) of the nonlinear spectrum of cosmo.matter (or p_of_k_a), r in Mpc."""
    return _at_a(correlations.correlation_3d(cosmo, r, a, power=_power_function(p_of_k_a)), a)


def correlation_multipole(cosmo, *, r, a, beta, ell, p_of_k_a=None):
    """Multipole ell (0, 2 or 4) of the Kaiser redshift-space correlation function, beta = f / b."""
    return _at_a(correlations.correlation_multipole(cosmo, r, a, beta, ell, power=_power_function(p_of_k_a)), a)
