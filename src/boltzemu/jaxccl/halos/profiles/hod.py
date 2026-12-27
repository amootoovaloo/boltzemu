"""Galaxies: the halo occupation distribution, and the intrinsic shear of satellites. See the `halos`
package docstring."""

import functools
from typing import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf, sici
from scipy import special

from boltzemu.constants import HALOS
from boltzemu.jaxccl.halos.concentration import _nfw_mass
from boltzemu.jaxccl.halos.massdef import MassDef, _mass_def
from boltzemu.jaxccl.halos.profiles.base import HaloProfile, ccl_shaped


class HaloProfileHOD(HaloProfile):
    r"""Galaxies of a halo occupation distribution (Zheng et al. 2005, as CCL's `HaloProfileHOD`).

    Centrals, a fraction `fc` of them, sit at the centre; satellites follow an NFW profile with scale radius
    $b_g r_s$, truncated at $b_\mathrm{max} R$:

    $$
    \begin{gathered}
    N_c(M) = \frac{1}{2}\left[1 + \mathrm{erf}\left(\frac{\ln(M / M_\mathrm{min})}{\sigma_{\ln M}}\right)\right], \\
    N_s(M) = \left(\frac{M - M_0}{M_1}\right)^\alpha \text{ for } M > M_0.
    \end{gathered}
    $$

    Each parameter $p$ evolves as $p_0 + p_p (a - a_\mathrm{pivot})$; masses are given as $\log_{10}(M/M_\odot)$.
    With `ns_independent`, satellites need no central. The profile is normalised by the mean galaxy density,

    $$
    \bar n_g = \int n(M) \langle N_g\rangle(M)\, d\log_{10} M,
    $$

    so `fourier` gives the galaxy count profile. The parameters are differentiable.
    """

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: Callable = eqx.field(static=True)
    log10Mmin_0: float = 12.0  # noqa: N815 (CCL's names)
    log10Mmin_p: float = 0.0  # noqa: N815
    siglnM_0: float = 0.4  # noqa: N815
    siglnM_p: float = 0.0  # noqa: N815
    log10M0_0: float = 7.0  # noqa: N815
    log10M0_p: float = 0.0  # noqa: N815
    log10M1_0: float = 13.3  # noqa: N815
    log10M1_p: float = 0.0  # noqa: N815
    alpha_0: float = 1.0
    alpha_p: float = 0.0
    fc_0: float = 1.0
    fc_p: float = 0.0
    bg_0: float = 1.0
    bg_p: float = 0.0
    bmax_0: float = 1.0
    bmax_p: float = 0.0
    a_pivot: float = 1.0
    ns_independent: bool = eqx.field(static=True, default=False)
    is_number_counts: bool = eqx.field(static=True, default=True, kw_only=True)

    def _at(self, name, a):
        return getattr(self, name + "_0") + getattr(self, name + "_p") * (a - self.a_pivot)

    def n_centrals(self, m, a):
        return 0.5 * (1 + erf(jnp.log(m / 10.0 ** self._at("log10Mmin", a)) / self._at("siglnM", a)))

    def n_satellites(self, m, a):
        m0, m1 = 10.0 ** self._at("log10M0", a), 10.0 ** self._at("log10M1", a)
        return jnp.where(m >= m0, (jnp.abs(m - m0) / m1) ** self._at("alpha", a), 0.0)

    def _satellite_fourier(self, cosmo, k, m, a):
        """The satellites' normalised NFW profile, shape (n_m, n_k)."""
        m, _, c, r_s = self._scale(cosmo, m, a)
        k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
        bg, bmax = self._at("bg", a), self._at("bmax", a)
        c = c * bmax / bg
        x = k[None, :] * (r_s * bg)[:, None]
        si1, ci1 = sici((1 + c[:, None]) * x)
        si2, ci2 = sici(x)
        p2 = jnp.sin(x) * (si1 - si2) + jnp.cos(x) * (ci1 - ci2)
        p3 = jnp.sin(c[:, None] * x) / ((1 + c[:, None]) * x)
        return (p2 - p3) / _nfw_mass(c)[:, None]

    def _occupation(self, m, a):
        m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
        return self.n_centrals(m, a)[:, None], self.n_satellites(m, a)[:, None], self._at("fc", a)

    def _usat_real(self, cosmo, r, M, a):  # noqa: N803 (CCL's names)
        r"""CCL's: the satellites' normalised NFW profile at comoving radii $r$, truncated at $b_\mathrm{max} R$, shape
        (n_M, n_r) (CCL's shapes for numbers)."""
        m, radius, c, r_s = self._scale(cosmo, M, a)
        r_use = jnp.atleast_1d(jnp.asarray(r, dtype=float))
        bg, bmax = self._at("bg", a), self._at("bmax", a)
        x = r_use[None, :] / (r_s * bg)[:, None]
        norm = 1 / (4 * np.pi * (bg * r_s) ** 3 * _nfw_mass(c * bmax / bg))
        prof = jnp.where(r_use[None, :] > (radius * bmax)[:, None], 0.0, norm[:, None] / (x * (1 + x) ** 2))
        return _ccl_shape(prof, r, M)

    def _real(self, cosmo, r, M, a):  # noqa: N803 (CCL's names)
        r"""CCL's: the galaxy profile in real space, the centrals' fraction a constant term as in CCL."""
        n_c, n_s, fc = self._occupation(M, a)
        u = self._usat_real(cosmo, jnp.atleast_1d(jnp.asarray(r, dtype=float)), jnp.atleast_1d(M), a)
        prof = n_c * fc + n_s * u if self.ns_independent else n_c * (fc + n_s * u)
        return _ccl_shape(prof, r, M)

    def _usat_fourier(self, cosmo, k, M, a):  # noqa: N803 (CCL's names)
        r"""CCL's: the Fourier transform of the satellites' profile, shape (n_M, n_k) (CCL's shapes for numbers)."""
        return _ccl_shape(self._satellite_fourier(cosmo, k, M, a), k, M)

    @ccl_shaped
    def fourier(self, cosmo, k, M, a):  # noqa: N803 (CCL's names)
        m = M
        n_c, n_s, fc = self._occupation(m, a)
        u = self._satellite_fourier(cosmo, k, m, a)
        return n_c * fc + n_s * u if self.ns_independent else n_c * (fc + n_s * u)

    @ccl_shaped
    def fourier_variance(self, cosmo, k, M, a):  # noqa: N803 (CCL's names)
        r"""$\langle N_g (N_g - 1)\rangle u^2$: the galaxy pairs of one halo (CCL's `Profile2ptHOD`), shape (n_m,
        n_k)."""
        m = M
        n_c, n_s, fc = self._occupation(m, a)
        satellites = n_s * self._satellite_fourier(cosmo, k, m, a)
        if self.ns_independent:
            return 2 * n_c * fc * satellites + satellites**2
        return n_c * (2 * fc * satellites + satellites**2)

    def get_normalization(self, cosmo, a, hmc=None):
        r"""The mean galaxy density $\bar n_g$ ($\mathrm{Mpc}^{-3}$), from the mass function of `hmc`."""
        if hmc is None:
            raise ValueError("the HOD's normalisation, the mean galaxy density, needs a halo-model calculator (hmc)")

        def mean_number(m):
            n_c, n_s, fc = self.n_centrals(m, a), self.n_satellites(m, a), self._at("fc", a)
            return n_c * fc + n_s if self.ns_independent else n_c * (fc + n_s)

        return hmc.integrate_over_massfunc(mean_number, cosmo, a)



def _ccl_shape(values, x, m):
    """CCL's shapes: the axis of a number (mass or radius) dropped."""
    if np.ndim(x) == 0:
        values = values[:, 0]
    if np.ndim(m) == 0:
        values = values[0]
    return values


@functools.lru_cache(maxsize=32)
def _shear_angular_coefficient(ell, b):
    """f_l of the satellites' projected shear for a radial slope b (Fortuna et al. 2021, their eq. C8, with the wave
    vector perpendicular to the line of sight), as CCL's SatelliteShearHOD."""
    g = np.array([0, 0, np.pi / 2, 0, np.pi / 2, 0, 15 * np.pi / 32, 0, 7 * np.pi / 16, 0, 105 * np.pi / 256, 0,
                  99 * np.pi / 256])
    power = 1 if b == 0 else b
    total = 0.0
    for m in range(ell + 1):                        # at theta_k = pi / 2 only j = m survives
        x = m + power
        angular = 2 * special.gamma(x / 2 + 1) * special.gamma(0.5) / (2 * special.gamma(x / 2 + 1.5)) if g[m] else 0.0
        total += special.binom(ell, m) * special.binom((ell + m - 1) / 2, ell) * g[m] * angular
    return 2**ell * total


@functools.lru_cache(maxsize=16)
def _shear_kernel(b, lmax):
    """K(x) / x^2, K = sum over even l from 2 to lmax of (-1)^(l / 2) (2 l + 1) f_l j_l(x), on a uniform grid of x
    (K ~ x^2 at small x: divided out, it is interpolated accurately there too)."""
    x = np.linspace(0.0, HALOS.satellite_shear_x_max, HALOS.satellite_shear_n_x)
    x[0] = 1e-3 * x[1]                                  # the limit x -> 0
    return sum((-1) ** (ell // 2) * (2 * ell + 1) * _shear_angular_coefficient(ell, b) * special.spherical_jn(ell, x)
               for ell in range(2, lmax + 1, 2)) / x**2


class SatelliteShearHOD(HaloProfileHOD):
    r"""The intrinsic shear of satellite galaxies, aligned radially in their halo (Fortuna et al. 2021), as CCL's
    `SatelliteShearHOD`.

    The profile is $N_c N_s\, \gamma(r)\, u(r)$, with $u$ the satellites' NFW profile and

    $$
    \gamma(r) = a_{1h} \left(\frac{r}{R}\right)^b,
    $$

    $r$ at least 0.06 Mpc and $\gamma$ at most 0.3 ($a_{1h}$ everywhere if $b = 0$), summed over the multipoles
    $\ell = 2, 4, \dots, \ell_\mathrm{max} \le 12$. Its Fourier transform is negative: satellites point towards the
    centre. The HOD parameters are those of `HaloProfileHOD` (centrals do not contribute, `fc` = 0), normalised by the
    density of all galaxies. Use its spectra with `WeakLensingTracer(..., has_shear=False, ia_bias=(z, 1),
    use_A_ia=False)`.

    CCL's numerical settings (`integration_method`, `rmin`, `N_r`, `N_jn`) are accepted and have no effect: the
    radial integral is a Gauss-Legendre sum over the halo, on tabulated kernels (`HALOS.satellite_shear_*`).
    """

    fc_0: float = 0.0
    a1h: float = 0.001
    b: float = eqx.field(static=True, default=-2)
    lmax: int = eqx.field(static=True, default=6)
    integration_method: str = eqx.field(static=True, default="FFTLog", kw_only=True)
    rmin: float = eqx.field(static=True, default=0.001, kw_only=True)
    N_r: int = eqx.field(static=True, default=512, kw_only=True)  # noqa: N815 (CCL's names)
    N_jn: int = eqx.field(static=True, default=10000, kw_only=True)  # noqa: N815

    def __check_init__(self):
        if not 2 <= self.lmax <= 12:
            raise ValueError("lmax must be between 2 and 12")

    def gamma_I(self, r, r_vir):  # noqa: N802 (CCL's name)
        r"""$\gamma(r)$ at radii r (Mpc) of halos of radius `r_vir` (class docstring)."""
        if self.b == 0:
            return self.a1h * jnp.ones_like(r)
        return jnp.minimum(self.a1h * (jnp.maximum(r, 0.06) / r_vir) ** self.b, 0.3)

    def _real(self, cosmo, r, M, a):  # noqa: N803 (CCL's names)
        r"""CCL's: the satellites' intrinsic shear in real space, $\gamma(r)\, u(r|M)$, shape (n_M, n_r)."""
        m, radius, _, _ = self._scale(cosmo, M, a)
        r_use = jnp.atleast_1d(jnp.asarray(r, dtype=float))
        u = self._usat_real(cosmo, r_use, m, a)
        return _ccl_shape(self.gamma_I(r_use[None, :], radius[:, None]) * u, r, M)

    def _satellite_fourier(self, cosmo, k, m, a):
        m, radius, c, r_s = self._scale(cosmo, m, a)
        k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
        bg, bmax = self._at("bg", a), self._at("bmax", a)
        r_g, r_max, c_g = r_s * bg, radius * bmax, c * bmax / bg
        r = 0.5 * r_max[:, None] * (_SHEAR_X + 1)                                          # (n_m, n_r)
        y = r / r_g[:, None]
        u = 1 / (y * (1 + y) ** 2) / (4 * np.pi * r_g**3 * _nfw_mass(c_g))[:, None]
        weighted = 0.5 * r_max[:, None] * _SHEAR_W * r**2 * u * self.gamma_I(r, radius[:, None])
        kernel = jnp.asarray(_shear_kernel(self.b, self.lmax - self.lmax % 2))
        step = HALOS.satellite_shear_x_max / (HALOS.satellite_shear_n_x - 1)

        def at(k_value):
            position = jnp.minimum(k_value * r / step, HALOS.satellite_shear_n_x - 1.001)
            index = position.astype(int)
            fraction = position - index
            interpolated = (1 - fraction) * kernel[index] + fraction * kernel[index + 1]
            return jnp.sum(weighted * (k_value * r) ** 2 * interpolated, axis=1)

        return jax.vmap(at, out_axes=1)(k)

    def get_normalization(self, cosmo, a, hmc=None):
        r"""The mean density of all galaxies, centrals included."""
        def mean_number(m):
            n_c, n_s = self.n_centrals(m, a), self.n_satellites(m, a)
            return n_c + n_s if self.ns_independent else n_c * (1 + n_s)

        return hmc.integrate_over_massfunc(mean_number, cosmo, a)


_SHEAR_X, _SHEAR_W = np.polynomial.legendre.leggauss(HALOS.satellite_shear_gauss_nodes)
