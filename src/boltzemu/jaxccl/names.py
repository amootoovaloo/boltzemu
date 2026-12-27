r"""CCL's names and call signatures for boltzemu's functions, so that code written for CCL reads the same:

```python
import boltzemu as bp

cosmo = bp.Cosmology(Omega_c=0.27, Omega_b=0.05, h=0.67, n_s=0.965, sigma8=0.81)
chi = bp.comoving_radial_distance(cosmo, a)
pk = bp.linear_matter_power(cosmo, k, a)
shear = bp.WeakLensingTracer(cosmo, dndz=(z, n), ia_bias=(z, a_ia))
counts = bp.NumberCountsTracer(cosmo, has_rsd=False, dndz=(z, n), bias=(z, b))
cl = bp.angular_cl(cosmo, counts, shear, ell)
xi = bp.correlation(cosmo, ell=ell, C_ell=cl, theta=theta, type="NG")
```

As in CCL, a number $a$ gives an array shaped like $k$ (or $R$, or $r$), and an array of $a$ adds a leading axis.
The distance functions (`jaxccl.distances`) already have CCL's names. The tracers take `cosmo` only for CCL's
signature: boltzemu builds the kernels when the spectra are computed, so one tracer serves any cosmology.

`p_of_k_a`, as in CCL, replaces the spectrum: a `Pk2D`, or any function `(k, a, cosmo) -> P(k, a)` with CCL's
shapes, such as a baryon model (`BaryonsvanDaalen19`, `BaryonsSchneider15`). It is called with the cosmology of
each spectrum (cold dark matter and baryons, or all matter).

Where boltzemu departs from CCL: angular spectra are Limber except at $\ell \le$ `l_limber`, where the linear part is
integrated exactly; `correlation`'s `"fftlog"` computes the exact Bessel integral; the cosmology's $P(k, z)$ is a
function rather than a `Pk2D` table.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from boltzemu.constants import LIMBER, PHYSICS
from boltzemu.cosmology import Cosmology
from boltzemu.jaxccl import cells, correlations, distances, halos, power
from boltzemu.jaxccl.baryons import BaryonsSchneider15, BaryonsvanDaalen19  # noqa: F401 (CCL's names)
from boltzemu.jaxccl.compat import get_pk_spline_a, get_pk_spline_lk, power_function as _power_function  # noqa: F401


def _like(values, x):
    """CCL's shapes: the last axis dropped when x (the separations or angles) is a number."""
    return values[..., 0] if np.ndim(x) == 0 else values


def _at_a(values, a):
    """Drop the leading scale-factor axis when a is a number, as CCL does."""
    return values[0] if np.ndim(a) == 0 else values


def linear_matter_power(cosmo, k: ArrayLike, a: ArrayLike):
    r"""The linear matter power spectrum $P(k, a)$ in $\mathrm{Mpc}^3$, for $k$ in $\mathrm{Mpc}^{-1}$.

    Examples:
        >>> import boltzemu as bp
        >>> import numpy as np
        >>> cosmo = bp.Cosmology(
        ...     omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81
        ... )
        >>> # Mpc^3, k in Mpc^-1, a = 1
        >>> print(f"{float(bp.linear_matter_power(cosmo, 0.1, 1.0)):.1f}")
        10496.1
    """
    return _at_a(power.linear_power(cosmo, k, a), a)


def nonlin_matter_power(cosmo, k: ArrayLike, a: ArrayLike):
    r"""The nonlinear matter power spectrum $P(k, a)$ in $\mathrm{Mpc}^3$ (halofit by default), for $k$ in
    $\mathrm{Mpc}^{-1}$.

    Examples:
        >>> import boltzemu as bp
        >>> import numpy as np
        >>> cosmo = bp.Cosmology(
        ...     omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81
        ... )
        >>> # halofit, at k = 1 Mpc^-1 today
        >>> print(f"{float(bp.nonlin_matter_power(cosmo, 1.0, 1.0)):.2f}")
        859.10
    """
    return _at_a(power.nonlinear_power(cosmo, k, a), a)


DEFAULT_POWER_SPECTRUM = "delta_matter:delta_matter"  # CCL's name of the matter spectrum


def _evaluated(p_of_k_a, cosmo, k, a, default):
    """A spectrum named as CCL names it, at (k, a): the matter spectrum, a Pk2D, or a function (k, a, cosmo)."""
    if p_of_k_a is None or (isinstance(p_of_k_a, str) and p_of_k_a == DEFAULT_POWER_SPECTRUM):
        return default(cosmo, k, a)
    if callable(p_of_k_a):
        return p_of_k_a(jnp.asarray(k, dtype=float), a, cosmo)
    raise ValueError(
        f"p_of_k_a must be {DEFAULT_POWER_SPECTRUM!r}, a Pk2D or a function `(k, a, cosmo) -> P(k, a)`;"
        " boltzemu's Cosmology stores no other named spectra"
    )


def linear_power(cosmo, k: ArrayLike, a: ArrayLike, *, p_of_k_a=DEFAULT_POWER_SPECTRUM):
    r"""CCL's `linear_power`: the linear matter spectrum in $\mathrm{Mpc}^3$, $k$ in $\mathrm{Mpc}^{-1}$, or the
    spectrum `p_of_k_a` (a `Pk2D` or a function `(k, a, cosmo) -> P(k, a)`).
    """
    return _evaluated(p_of_k_a, cosmo, k, a, linear_matter_power)


def nonlin_power(cosmo, k: ArrayLike, a: ArrayLike, *, p_of_k_a=DEFAULT_POWER_SPECTRUM):
    r"""CCL's `nonlin_power`: the nonlinear matter spectrum (the cosmology's `matter_power_spectrum`), or
    `p_of_k_a`.
    """
    return _evaluated(p_of_k_a, cosmo, k, a, nonlin_matter_power)


_VANILLA = dict(Omega_c=0.25, Omega_b=0.05, h=0.67, n_s=0.96, sigma8=0.81)


def CosmologyVanillaLCDM(**kwargs):
    r"""CCL's flat ΛCDM of typical parameters.

    $\Omega_c = 0.25$, $\Omega_b = 0.05$, $h = 0.67$, $n_s = 0.96$, $\sigma_8 = 0.81$, no massive neutrinos; keyword
    arguments (`transfer_function=`, `matter=`, ...) go to `Cosmology`.
    """
    fixed = set(_VANILLA) | {"omega_cdm", "omega_b", "A_s"}
    if fixed & set(kwargs):
        raise ValueError(f"the LambdaCDM parameters are fixed: {sorted(_VANILLA)}")
    return Cosmology(**_VANILLA, **kwargs)


def _linear_or_own(p_of_k_a):
    """CCL's p_of_k_a where the default is the linear spectrum: None for it, or the spectrum of one's own."""
    return _power_function(p_of_k_a)


def sigmaR(cosmo, R: ArrayLike, a: ArrayLike = 1.0, *, p_of_k_a=DEFAULT_POWER_SPECTRUM):
    r"""$\sigma(R, a)$ of the linear spectrum (or `p_of_k_a`), for a top-hat radius $R$ in Mpc."""
    return _at_a(power.sigma_r(cosmo, R, a, _linear_or_own(p_of_k_a)), a)


def sigmaM(cosmo, M: ArrayLike, a: ArrayLike):
    r"""$\sigma(M, a)$ of the linear spectrum at the Lagrangian radius of a mass $M$ in $M_\odot$."""
    values = halos.sigma_m(cosmo, jnp.atleast_1d(jnp.asarray(M, dtype=float)), a)
    return values[0] if np.ndim(M) == 0 else values


def sigma8(cosmo, *, p_of_k_a=DEFAULT_POWER_SPECTRUM):
    r"""$\sigma_8$ today, of the linear spectrum of `cosmo.matter` (or `p_of_k_a`).

    Examples:
        >>> import boltzemu as bp
        >>> import numpy as np
        >>> cosmo = bp.Cosmology(
        ...     omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81
        ... )
        >>> print(f"{float(bp.sigma8(cosmo)):.4f}")
        0.8100
    """
    return power.sigma8(cosmo, 1.0, _linear_or_own(p_of_k_a))[0]


def growth_factor(cosmo, a: ArrayLike):
    r"""The growth factor $D(a)$, normalised to $D(1) = 1$.

    Examples:
        >>> import boltzemu as bp
        >>> import numpy as np
        >>> cosmo = bp.Cosmology(
        ...     omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81
        ... )
        >>> bp.growth_factor(cosmo, np.array([1.0, 0.5])).round(4)
        Array([1.    , 0.6061], dtype=float64)
    """
    return _at_a(power.growth_factor(cosmo, a), a)


def growth_rate(cosmo, a: ArrayLike):
    r"""The growth rate $f(a) = d\ln D / d\ln a$."""
    return _at_a(power.growth_rate(cosmo, a), a)


def CMBLensingTracer(cosmo, *, z_source=LIMBER.z_cmb_source, n_samples=100):  # CCL's name
    r"""The lensing convergence of a source plane at `z_source`, the CMB by default.

    `n_samples` is CCL's sampling of the kernel; boltzemu samples it on the grid of the Limber integral, so it has no
    effect.
    """
    return cells.CMBLensing(z_source=float(z_source))


def ISWTracer(cosmo, *, z_max=LIMBER.isw_z_max, n_chi=1024):  # CCL's name
    r"""The integrated Sachs-Wolfe temperature anisotropy, in kelvin, from structure at $z \le$ `z_max`.

    `n_chi` is CCL's sampling of the kernel and has no effect, as `n_samples` of `CMBLensingTracer`.
    """
    return cells.ISW(z_max=float(z_max))


def tSZTracer(cosmo, *, z_max=6.0, n_chi=1024):
    r"""The thermal Sunyaev-Zel'dovich Compton-$y$ parameter, for $z \le$ `z_max`:

    $$
    W = \frac{\sigma_T}{m_e c^2}\, \frac{1}{1 + z}.
    $$

    Use it with an electron-pressure spectrum in physical $\mathrm{eV\,cm^{-3}}$ (`bp.halos.HaloProfilePressureGNFW`).
    `n_chi` is CCL's sampling, not needed here: boltzemu integrates on its own redshift grid.
    """
    return cells.ZPower(amplitude=PHYSICS.sigma_t_over_me_c2, alpha=1.0, z_min=0.0, z_max=float(z_max))


def CIBTracer(cosmo, *, z_min=0.0, z_max=6.0, n_chi=1024):
    r"""The cosmic infrared background, $W = 1 / (1 + z)$ for $z_\mathrm{min} \le z \le z_\mathrm{max}$.

    Use it with a CIB emissivity spectrum (`bp.halos.HaloProfileCIBShang12`).
    """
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


def WeakLensingTracer(cosmo, *, dndz, has_shear=True, ia_bias=None, use_A_ia=True, n_samples=256):
    r"""Cosmic shear of sources with `dndz` $= (z, n(z))$.

    `ia_bias` $= (z, A_\mathrm{IA}(z))$ adds NLA intrinsic alignments; with `use_A_ia=False` it is the raw amplitude
    that multiplies an alignment spectrum of one's own (`p_of_k_a`, for example that of `bp.halos.SatelliteShearHOD`).
    `has_shear=False` leaves the lensing out. `n_samples`, CCL's sampling of the kernel, has no effect, as in
    `CMBLensingTracer`.
    """
    if not has_shear and ia_bias is None:
        raise ValueError("a tracer without shear needs ia_bias")
    z, nz = _array(dndz[0]), jnp.asarray(dndz[1], dtype=float)
    return cells.WeakLensing(z, nz, _on(z, ia_bias), has_shear=has_shear, use_A_ia=use_A_ia)


def NumberCountsTracer(cosmo, *, dndz, bias=None, mag_bias=None, has_rsd, n_samples=256):
    r"""Galaxy clustering of a sample with `dndz` $= (z, n(z))$ and linear `bias` $= (z, b(z))$.

    Magnification bias `mag_bias` $= (z, s(z))$ and redshift-space distortions are optional. As in CCL, `bias=None`
    leaves the density term out, for a tracer of redshift-space distortions or magnification alone. `n_samples`, CCL's
    sampling of the kernel, has no effect, as in `CMBLensingTracer`.
    """
    if bias is None and mag_bias is None and not has_rsd:
        raise ValueError("a number-counts tracer needs at least one of bias, mag_bias and has_rsd")
    z, nz = _array(dndz[0]), jnp.asarray(dndz[1], dtype=float)
    return cells.NumberCounts(z, nz, _on(z, bias), _on(z, mag_bias), rsd=has_rsd)


def angular_cl(
    cosmo,
    tracer1,
    tracer2,
    ell: ArrayLike,
    *,
    p_of_k_a=None,
    l_limber=-1,
    limber_max_error=0.01,
    limber_integration_method="qag_quad",
    non_limber_integration_method="FKEM",
    fkem_chi_min=None,
    fkem_Nchi=None,
    p_of_k_a_lin=None,
    return_meta=False,
    nonlinear=True,
):
    r"""The angular power spectrum $C_\ell$ of two tracers.

    `p_of_k_a` replaces halofit (module docstring), and `nonlinear=False`, boltzemu's own option, gives the linear
    spectrum. The integral is Limber's, except at $\ell \le$ `l_limber`, where the linear part of the spectrum is
    integrated exactly (`jaxccl.nonlimber`, CCL's FKEM); a `p_of_k_a` of one's own then needs its linear part,
    `p_of_k_a_lin` (`"delta_matter:delta_matter"` for the linear matter spectrum).

    As in CCL, the exact integral is used up to the first multipole at or above `l_limber`, included, and that multipole
    is CCL's `l_limber` of `return_meta`. `l_limber="auto"` finds it as CCL does: the first multipole where Limber is
    within `limber_max_error` of the exact integral (CCL compares each pair of the tracers' terms, boltzemu the two
    tracers). CCL's other numerical choices are accepted: `limber_integration_method` (boltzemu integrates on its own
    grid, see `cells`), `fkem_chi_min` and `fkem_Nchi` (the distances of `NONLIMBER`) have no effect. `return_meta`
    also returns CCL's `{"l_limber": ...}`.

    Examples:
        >>> import boltzemu as bp
        >>> import numpy as np
        >>> cosmo = bp.Cosmology(
        ...     omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81
        ... )
        >>> z = np.linspace(0.0, 2.0, 200)
        >>> nz = np.exp(-0.5 * ((z - 0.8) / 0.2) ** 2)
        >>> shear = bp.WeakLensingTracer(cosmo, dndz=(z, nz))
        >>> cl = bp.angular_cl(cosmo, shear, shear, np.array([100.0, 1000.0]))
        >>> print(", ".join(f"{c:.3e}" for c in np.asarray(cl)))
        4.964e-09, 2.854e-10
    """
    if isinstance(l_limber, str) and l_limber != "auto":
        raise ValueError("l_limber must be a number or 'auto'")
    if non_limber_integration_method != "FKEM":
        raise NotImplementedError("only CCL's FKEM non-Limber method is available")
    linear = cells.default_power(False) if p_of_k_a_lin == "delta_matter:delta_matter" else p_of_k_a_lin
    power = _power_function(p_of_k_a)

    def computed(last):
        return cells.angular_cl(
            cosmo, tracer1, tracer2, ell, nonlinear, power=power, l_limber=last, power_linear=linear
        )

    try:
        ells = np.atleast_1d(np.asarray(ell, dtype=float))
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        if l_limber == "auto":
            raise ValueError("l_limber='auto' needs the multipoles as numbers (not traced under jit)") from None
        return computed(l_limber)  # cells refuses traced multipoles with the exact integral
    if l_limber == "auto":
        limber, exact = computed(-1), computed(float(ells[-1]))
        close = np.flatnonzero(np.abs(np.asarray(exact) / np.asarray(limber) - 1) < limber_max_error)
        l_limber = float(ells[close[0]]) if close.size else float(ells[-1])
        cl = jnp.where(jnp.asarray(ells) <= l_limber, exact, limber).reshape(jnp.shape(exact))
    else:
        if l_limber >= 0:
            above = ells[ells >= l_limber]
            l_limber = float(above[0]) if above.size else l_limber  # CCL's: the first at or above it
        cl = computed(l_limber)
    return (cl, {"l_limber": l_limber}) if return_meta else cl


def correlation(cosmo, *, ell: ArrayLike, C_ell, theta: ArrayLike, type="NN", method="fftlog"):
    r"""The angular correlation function at `theta` (degrees) from $C_\ell$ at `ell`.

    `type` is `"NN"`, `"NG"`, `"GG+"` or `"GG-"`; `method` is `"fftlog"`, `"bessel"` or `"legendre"`, in any case, as
    CCL's, and `"fftlog"` computes the integral of `"bessel"`.

    Examples:
        >>> import boltzemu as bp
        >>> import numpy as np
        >>> cosmo = bp.Cosmology(
        ...     omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81
        ... )
        >>> z = np.linspace(0.0, 2.0, 200)
        >>> nz = np.exp(-0.5 * ((z - 0.8) / 0.2) ** 2)
        >>> shear = bp.WeakLensingTracer(cosmo, dndz=(z, nz))
        >>> ell = np.geomspace(2, 3e4, 300)
        >>> cl = bp.angular_cl(cosmo, shear, shear, ell)
        >>> theta = np.array([0.1, 1.0])  # degrees
        >>> xi = bp.correlation(cosmo, ell=ell, C_ell=cl, theta=theta, type="GG+")
        >>> print(", ".join(f"{x:.3e}" for x in np.asarray(xi)))  # theta in degrees
        3.683e-05, 4.523e-06
    """
    methods = {"fftlog": "bessel", "bessel": "bessel", "legendre": "legendre"}
    method = str(method).lower()
    if method not in methods:
        raise ValueError(f"Invalid correlation method {method!r}: 'fftlog', 'bessel' or 'legendre'")
    return _like(
        correlations.angular_correlation(
            ell, C_ell, jnp.atleast_1d(jnp.asarray(theta, dtype=float)), type, methods[method]
        ),
        theta,
    )


def correlation_3d(cosmo, *, r: ArrayLike, a: ArrayLike, p_of_k_a=None):
    r"""$\xi(r, a)$ of the nonlinear spectrum of `cosmo.matter` (or `p_of_k_a`), for $r$ in Mpc."""
    values = correlations.correlation_3d(
        cosmo, jnp.atleast_1d(jnp.asarray(r, dtype=float)), a, power=_power_function(p_of_k_a)
    )
    return _like(_at_a(values, a), r)


def correlation_multipole(cosmo, *, r: ArrayLike, a: ArrayLike, beta, ell: ArrayLike, p_of_k_a=None):
    r"""The multipole $\ell = 0$, 2 or 4 of the Kaiser redshift-space correlation function, with
    $\beta = f / b$.
    """
    values = correlations.correlation_multipole(
        cosmo, jnp.atleast_1d(jnp.asarray(r, dtype=float)), a, beta, ell, power=_power_function(p_of_k_a)
    )
    return _like(_at_a(values, a), r)


# ------------------------------------------------------------------------------------------------------------
# small functions of CCL's background, power, tracers and correlations modules


def sigmaV(cosmo, R: ArrayLike, a: ArrayLike = 1.0, *, p_of_k_a=DEFAULT_POWER_SPECTRUM):
    r"""The rms linear displacement in a top-hat sphere of radius $R$ in Mpc, in Mpc (of `p_of_k_a` if given)."""
    return _at_a(power.sigma_v(cosmo, R, a, _linear_or_own(p_of_k_a)), a)


def kNL(cosmo, a: ArrayLike, *, p_of_k_a=DEFAULT_POWER_SPECTRUM):
    r"""The nonlinear scale $k_\mathrm{NL}$ of Lagrangian perturbation theory, in $\mathrm{Mpc}^{-1}$ (of `p_of_k_a` if
    given).
    """
    return _at_a(power.k_nl(cosmo, a, _linear_or_own(p_of_k_a)), a)


def growth_factor_unnorm(cosmo, a: ArrayLike):
    r"""The growth factor normalised to the scale factor at early times."""
    return _at_a(power.growth_factor_unnorm(cosmo, a), a)


def omega_x(cosmo, a: ArrayLike, species):
    r"""The density fraction $\Omega_x(a)$ of a species (`jaxccl.distances.SPECIES`)."""
    return distances.omega_x(cosmo, a, species)


def rho_x(cosmo, a: ArrayLike, species, *, is_comoving=False):
    r"""The density $\rho_x(a)$ of a species in $M_\odot\,\mathrm{Mpc}^{-3}$, physical or comoving."""
    return distances.rho_x(cosmo, a, species, is_comoving)


def sigma_critical(cosmo, *, a_lens: ArrayLike, a_source: ArrayLike):
    r"""The critical surface density of lensing, $\Sigma_\mathrm{crit}$ in $M_\odot\,\mathrm{Mpc}^{-2}$."""
    return distances.sigma_critical(cosmo, a_lens, a_source)


def _resampled(chi, kernel, n_chi):
    """(chi, W) on n_chi distances uniform from 0 to the largest chi (CCL's sampling), or as computed."""
    if n_chi is None:
        return chi, kernel
    uniform = jnp.linspace(0.0, chi[-1], int(n_chi))
    return uniform, jnp.interp(uniform, chi, kernel, left=0.0, right=0.0)


def get_lensing_kernel(cosmo, *, dndz, mag_bias=None, n_chi=None):
    r"""$(\chi, W)$ of lensing for `dndz` $= (z, n(z))$, with `mag_bias` $= (z, s(z))$ as CCL's (times
    $-2$ for magnification).
    """
    z, nz = dndz
    s = None if mag_bias is None else _on(jnp.asarray(z, dtype=float), mag_bias)
    return _resampled(*cells.lensing_kernel(cosmo, z, nz, s), n_chi)


def get_density_kernel(cosmo, *, dndz):
    r"""$(\chi, W)$ of galaxy clustering, $W = p(z) H(z)$."""
    return cells.density_kernel(cosmo, *dndz)


def get_kappa_kernel(cosmo, *, z_source, n_samples=100):
    r"""$(\chi, W)$ of lensing by a source plane at `z_source`, on `n_samples` distances uniform in $\chi$, as
    CCL's.
    """
    return _resampled(*cells.kappa_kernel(cosmo, z_source), n_samples)


def correlation_3dRsd(cosmo, *, r: ArrayLike, a: ArrayLike, mu, beta, p_of_k_a=None, use_spline=True):
    r"""$\xi(r, \mu)$ of the Kaiser model from its multipoles.

    `use_spline`, CCL's choice between interpolating the multipoles and computing them at each $r$, has no effect: they
    are computed at each $r$.
    """
    values = correlations.correlation_3d_rsd(
        cosmo, jnp.atleast_1d(jnp.asarray(r, dtype=float)), a, mu, beta, power=_power_function(p_of_k_a)
    )
    return _like(_at_a(values, a), r)


def correlation_3dRsd_avgmu(cosmo, *, r: ArrayLike, a: ArrayLike, beta, p_of_k_a=None):
    r"""$\xi(r)$ of the Kaiser model averaged over $\mu$: the monopole."""
    values = correlations.correlation_3d_rsd_avgmu(
        cosmo, jnp.atleast_1d(jnp.asarray(r, dtype=float)), a, beta, power=_power_function(p_of_k_a)
    )
    return _like(_at_a(values, a), r)


def correlation_pi_sigma(cosmo, *, pi, sigma, a: ArrayLike, beta, use_spline=True, p_of_k_a=None):
    r"""$\xi(\pi, \sigma)$ of the Kaiser model. `use_spline` has no effect (`correlation_3dRsd`)."""
    separations = jnp.atleast_1d(jnp.asarray(sigma, dtype=float))
    values = correlations.correlation_pi_sigma(cosmo, pi, separations, a, beta, power=_power_function(p_of_k_a))
    return _like(_at_a(values, a), sigma)
