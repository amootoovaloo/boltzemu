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

What differs from CCL: the spectrum is that of cosmo.matter ("cb" or "total") rather than a p_of_k_a
argument; angular spectra are Limber only; correlation's "fftlog" method is an exact Bessel sum here.
"""

import jax.numpy as jnp
import numpy as np

from boltzemu.observables import cells, correlations, power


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


def sigma8(cosmo):
    """sigma8 today, of the linear spectrum of cosmo.matter."""
    return power.sigma8(cosmo)[0]


def growth_factor(cosmo, a):
    """D(a), normalised to D(1) = 1."""
    return _at_a(power.growth_factor(cosmo, a), a)


def growth_rate(cosmo, a):
    """f(a) = d ln D / d ln a."""
    return _at_a(power.growth_rate(cosmo, a), a)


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


def correlation(cosmo, *, ell, C_ell, theta, type="NN", method="fftlog"):
    """Angular correlation function at theta (degrees) from C_ell at ell; type "NN", "NG", "GG+" or "GG-"."""
    methods = {"fftlog": "bessel", "bessel": "bessel", "legendre": "legendre"}
    return correlations.angular_correlation(ell, C_ell, theta, type, methods[method])


def correlation_3d(cosmo, *, r, a):
    """xi(r, a) of the nonlinear spectrum of cosmo.matter, r in Mpc."""
    return _at_a(correlations.correlation_3d(cosmo, r, a), a)


def correlation_multipole(cosmo, *, r, a, beta, ell):
    """Multipole ell (0, 2 or 4) of the Kaiser redshift-space correlation function, beta = f / b."""
    return _at_a(correlations.correlation_multipole(cosmo, r, a, beta, ell), a)
