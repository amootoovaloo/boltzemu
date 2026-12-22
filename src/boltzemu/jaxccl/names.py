"""CCL's names and call signatures for boltzemu's functions, so that code written for CCL reads the same:

    import boltzemu as bp

    cosmo = bp.Cosmology(Omega_c=0.27, Omega_b=0.05, h=0.67, n_s=0.965, sigma8=0.81, transfer_function="emulator")
    chi = bp.comoving_radial_distance(cosmo, a)
    pk = bp.linear_matter_power(cosmo, k, a)
    shear = bp.WeakLensingTracer(cosmo, dndz=(z, n), ia_bias=(z, a_ia))
    counts = bp.NumberCountsTracer(cosmo, has_rsd=False, dndz=(z, n), bias=(z, b))
    cl = bp.angular_cl(cosmo, counts, shear, ell)
    xi = bp.correlation(cosmo, ell=ell, C_ell=cl, theta=theta, type="NG")

As in CCL, a scalar scale factor a gives an array shaped like k (or R, or r); an array of a adds a
leading axis. The distance functions (boltzemu.jaxccl.distances) already have CCL's names and are
exported unchanged. The tracers take cosmo only for CCL's signature: boltzemu builds the kernels when the
spectra are computed, so one tracer serves any cosmology.

p_of_k_a, as in CCL, replaces the spectrum: a function `(cosmo, k, z) -> P(k, z)` of shape (n_z, n_k),
such as a baryon model (BaryonsvanDaalen19, BaryonsSchneider15). It is called with the cosmology of each
spectrum (cold dark matter and baryons, or all matter), which boltzemu keeps apart where CCL does not.

What differs from CCL: angular spectra are Limber except at ell <= l_limber, where the linear part is integrated
exactly; correlation's "fftlog" method is an exact Bessel sum here; the cosmology's P(k, z) is a function, not a
Pk2D table, and it stores no other named spectra (p_of_k_a is a Pk2D or a function instead).
"""

import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import LIMBER, PHYSICS
from boltzemu.cosmology import Cosmology
from boltzemu.jaxccl import baryons, cells, correlations, distances, halos, power
from boltzemu.jaxccl.pk2d import Pk2D


def _at_a(values, a):
    """Drop the leading scale-factor axis when a is a number, as CCL does."""
    return values[0] if np.ndim(a) == 0 else values


def linear_matter_power(cosmo, k, a):
    """Linear P(k, a) in Mpc^3, k in 1/Mpc."""
    return _at_a(power.linear_power(cosmo, k, a), a)


def nonlin_matter_power(cosmo, k, a):
    """Nonlinear P(k, a) in Mpc^3 (halofit), k in 1/Mpc."""
    return _at_a(power.nonlinear_power(cosmo, k, a), a)


DEFAULT_POWER_SPECTRUM = "delta_matter:delta_matter"   # CCL's name of the matter spectrum


def _evaluated(p_of_k_a, cosmo, k, a, default):
    """A spectrum named as CCL names it, at (k, a): the matter spectrum, a Pk2D, or a function (cosmo, k, z)."""
    if p_of_k_a is None or (isinstance(p_of_k_a, str) and p_of_k_a == DEFAULT_POWER_SPECTRUM):
        return default(cosmo, k, a)
    if isinstance(p_of_k_a, Pk2D):
        return p_of_k_a.eval(k, a, cosmo)
    if callable(p_of_k_a):
        z = 1 / jnp.atleast_1d(jnp.asarray(a, dtype=float)) - 1
        return _at_a(p_of_k_a(cosmo, jnp.asarray(k, dtype=float), z), a)
    raise ValueError(f"p_of_k_a must be {DEFAULT_POWER_SPECTRUM!r}, a Pk2D or a function `(cosmo, k, z) -> P(k, z)`;"
                     " boltzemu's Cosmology stores no other named spectra")


def linear_power(cosmo, k, a, *, p_of_k_a=DEFAULT_POWER_SPECTRUM):
    """CCL's linear_power: the linear matter spectrum (Mpc^3, k in 1/Mpc), or the spectrum p_of_k_a (a Pk2D or a
    function `(cosmo, k, z) -> P(k, z)`)."""
    return _evaluated(p_of_k_a, cosmo, k, a, linear_matter_power)


def nonlin_power(cosmo, k, a, *, p_of_k_a=DEFAULT_POWER_SPECTRUM):
    """CCL's nonlin_power: the nonlinear matter spectrum (the cosmology's matter_power_spectrum), or p_of_k_a."""
    return _evaluated(p_of_k_a, cosmo, k, a, nonlin_matter_power)


_VANILLA = dict(Omega_c=0.25, Omega_b=0.05, h=0.67, n_s=0.96, sigma8=0.81)


def CosmologyVanillaLCDM(**kwargs):  # noqa: N802 (CCL's name)
    """CCL's flat LambdaCDM of typical parameters (Omega_c = 0.25, Omega_b = 0.05, h = 0.67, n_s = 0.96,
    sigma8 = 0.81, no massive neutrinos); kwargs (transfer_function=, growth=, ...) go to Cosmology."""
    fixed = set(_VANILLA) | {"omega_cdm", "omega_b", "A_s"}
    if fixed & set(kwargs):
        raise ValueError(f"the LambdaCDM parameters are fixed: {sorted(_VANILLA)}")
    return Cosmology(**_VANILLA, **kwargs)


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


def CMBLensingTracer(cosmo, *, z_source=LIMBER.z_cmb_source):  # CCL's name
    """Lensing convergence of a source plane at z_source (the CMB by default)."""
    return cells.CMBLensing(z_source=float(z_source))


def ISWTracer(cosmo, *, z_max=LIMBER.isw_z_max):  # CCL's name
    """The integrated Sachs-Wolfe temperature anisotropy (kelvin) from structure at z <= z_max."""
    return cells.ISW(z_max=float(z_max))


def tSZTracer(cosmo, *, z_max=6.0, n_chi=1024):  # noqa: N802 (CCL's name)
    """The thermal Sunyaev-Zel'dovich Compton-y parameter: W = sigma_T / (m_e c^2) / (1 + z) for z <= z_max; use
    it with an electron-pressure spectrum in physical eV / cm^3 (bp.halos.HaloProfilePressureGNFW). n_chi is
    CCL's sampling, not needed here (boltzemu integrates on its own redshift grid)."""
    return cells.ZPower(amplitude=PHYSICS.sigma_t_over_me_c2, alpha=1.0, z_min=0.0, z_max=float(z_max))


def CIBTracer(cosmo, *, z_min=0.0, z_max=6.0, n_chi=1024):  # noqa: N802 (CCL's name)
    """The cosmic infrared background: W = 1 / (1 + z) for z_min <= z <= z_max; use it with a CIB emissivity
    spectrum (bp.halos.HaloProfileCIBShang12)."""
    return cells.ZPower(amplitude=1.0, alpha=1.0, z_min=float(z_min), z_max=float(z_max))


def _array(values):
    """values as floats; numpy if they are concrete, so that inside jit the redshifts of a tracer stay known."""
    return jnp.asarray(values, dtype=float) if isinstance(values, jax.core.Tracer) else np.asarray(values, dtype=float)


def _on(z, pair):
    """CCL's (z, values) pair interpolated onto the redshifts z of dndz; None stays None."""
    if pair is None:
        return None
    z_values, values = _array(pair[0]), jnp.asarray(pair[1], dtype=float)
    if not isinstance(z_values, jax.core.Tracer) and np.array_equal(z_values, z):
        return values
    return jnp.interp(z, z_values, values)


def WeakLensingTracer(cosmo, *, dndz, has_shear=True, ia_bias=None, use_A_ia=True):
    """Cosmic shear of sources with dndz = (z, n(z)); ia_bias = (z, A_IA(z)) for NLA intrinsic alignments, or, with
    use_A_ia=False, the raw amplitude that multiplies an alignment spectrum of one's own (p_of_k_a, for example
    that of bp.halos.SatelliteShearHOD). has_shear=False leaves the lensing out."""
    if not has_shear and ia_bias is None:
        raise ValueError("a tracer without shear needs ia_bias")
    z, nz = _array(dndz[0]), jnp.asarray(dndz[1], dtype=float)
    return cells.WeakLensing(z, nz, _on(z, ia_bias), has_shear=has_shear, use_A_ia=use_A_ia)


def NumberCountsTracer(cosmo, *, dndz, bias=None, mag_bias=None, has_rsd):
    """Galaxy clustering of a sample with dndz = (z, n(z)), linear bias = (z, b(z)), optional
    magnification bias mag_bias = (z, s(z)) and redshift-space distortions."""
    if bias is None:
        raise NotImplementedError("a bias (z, b(z)) is required: tracers without a density term are not supported")
    z, nz = _array(dndz[0]), jnp.asarray(dndz[1], dtype=float)
    return cells.NumberCounts(z, nz, _on(z, bias), _on(z, mag_bias), rsd=has_rsd)


def _power_function(p_of_k_a):
    """CCL's p_of_k_a: None or "delta_matter:delta_matter" (halofit), or a function `(cosmo, k, z) -> P`."""
    if p_of_k_a is None or p_of_k_a == "delta_matter:delta_matter":
        return None
    if callable(p_of_k_a):
        return p_of_k_a
    raise ValueError("p_of_k_a must be 'delta_matter:delta_matter' or a function `(cosmo, k, z) -> P(k, z)`")


def angular_cl(cosmo, tracer1, tracer2, ell, *, p_of_k_a=None, l_limber=-1, p_of_k_a_lin=None, nonlinear=True):
    """C_ell of two tracers; p_of_k_a replaces halofit (see the module docstring), and nonlinear=False (boltzemu's own
    option) gives the linear spectrum instead. Limber, except at ell <= l_limber, where the linear part of the
    spectrum is integrated exactly (jaxccl.nonlimber; CCL's FKEM); a p_of_k_a of one's own then needs its linear
    part, p_of_k_a_lin ("delta_matter:delta_matter" for the linear matter spectrum)."""
    if isinstance(l_limber, str):
        raise NotImplementedError("l_limber must be a number: choose it by comparing with Limber (~ 100 to 200)")
    linear = cells.default_power(False) if p_of_k_a_lin == "delta_matter:delta_matter" else p_of_k_a_lin
    return cells.angular_cl(cosmo, tracer1, tracer2, ell, nonlinear, power=_power_function(p_of_k_a),
                            l_limber=l_limber, power_linear=linear)


def BaryonsvanDaalen19(fbar=baryons.FBAR, mass_def="500c"):  # CCL's name
    """van Daalen et al. (2019): boltzemu.jaxccl.baryons.VanDaalen19."""
    return baryons.VanDaalen19(fbar=fbar, mass_def=mass_def)


def BaryonsSchneider15(log10Mc=baryons.LOG10_MC, eta_b=baryons.ETA_B, k_s=baryons.K_S):  # CCL's names
    """Schneider & Teyssier (2015): boltzemu.jaxccl.baryons.Schneider15."""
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


# ------------------------------------------------------------------------------------------------------------
# small functions of CCL's background, power, tracers and correlations modules


def sigmaV(cosmo, R, a=1.0):  # noqa: N802
    """rms linear displacement in a top-hat sphere of radius R (Mpc), in Mpc."""
    return _at_a(power.sigma_v(cosmo, R, a), a)


def kNL(cosmo, a):  # noqa: N802
    """Nonlinear scale k_NL of Lagrangian perturbation theory, 1/Mpc."""
    return _at_a(power.k_nl(cosmo, a), a)


def growth_factor_unnorm(cosmo, a):
    """Growth factor normalised to the scale factor at early times."""
    return _at_a(power.growth_factor_unnorm(cosmo, a), a)


def omega_x(cosmo, a, species):
    """Density fraction of a species at a (see boltzemu.jaxccl.distances.SPECIES)."""
    return distances.omega_x(cosmo, a, species)


def rho_x(cosmo, a, species, *, is_comoving=False):
    """Density of a species at a, M_sun / Mpc^3, physical or comoving."""
    return distances.rho_x(cosmo, a, species, is_comoving)


def sigma_critical(cosmo, *, a_lens, a_source):
    """Critical surface density of lensing, M_sun / Mpc^2."""
    return distances.sigma_critical(cosmo, a_lens, a_source)


def _resampled(chi, kernel, n_chi):
    """(chi, W) on n_chi distances uniform from 0 to the largest chi (CCL's sampling), or as computed."""
    if n_chi is None:
        return chi, kernel
    uniform = jnp.linspace(0.0, chi[-1], int(n_chi))
    return uniform, jnp.interp(uniform, chi, kernel, left=0.0, right=0.0)


def get_lensing_kernel(cosmo, *, dndz, mag_bias=None, n_chi=None):
    """(chi, W) of lensing for dndz = (z, n(z)), with mag_bias = (z, s(z)) as CCL (times -2 for magnification)."""
    z, nz = dndz
    s = None if mag_bias is None else _on(jnp.asarray(z, dtype=float), mag_bias)
    return _resampled(*cells.lensing_kernel(cosmo, z, nz, s), n_chi)


def get_density_kernel(cosmo, *, dndz):
    """(chi, W) of galaxy clustering, W = p(z) H(z)."""
    return cells.density_kernel(cosmo, *dndz)


def get_kappa_kernel(cosmo, *, z_source, n_samples=100):
    """(chi, W) of lensing by a source plane at z_source, on n_samples distances uniform in chi (as CCL)."""
    return _resampled(*cells.kappa_kernel(cosmo, z_source), n_samples)


def correlation_3dRsd(cosmo, *, r, a, mu, beta, p_of_k_a=None):  # noqa: N802
    """xi(r, mu) of the Kaiser model from its multipoles."""
    return _at_a(correlations.correlation_3d_rsd(cosmo, r, a, mu, beta, power=_power_function(p_of_k_a)), a)


def correlation_3dRsd_avgmu(cosmo, *, r, a, beta, p_of_k_a=None):  # noqa: N802
    """xi(r) of the Kaiser model averaged over mu (the monopole)."""
    return _at_a(correlations.correlation_3d_rsd_avgmu(cosmo, r, a, beta, power=_power_function(p_of_k_a)), a)


def correlation_pi_sigma(cosmo, *, pi, sigma, a, beta, p_of_k_a=None):
    """xi(pi, sigma) of the Kaiser model."""
    return _at_a(correlations.correlation_pi_sigma(cosmo, pi, sigma, a, beta, power=_power_function(p_of_k_a)), a)
