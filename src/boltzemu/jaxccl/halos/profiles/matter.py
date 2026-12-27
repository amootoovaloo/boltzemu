"""Matter profiles: Navarro-Frenk-White, Hernquist and Einasto. See the `halos` package docstring."""

from typing import Callable, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammainc, gammaln, sici

from boltzemu.constants import HALOS
from boltzemu.jaxccl import correlations
from boltzemu.jaxccl.halos.concentration import _nfw_mass, mass_translator
from boltzemu.jaxccl.halos.massdef import MassDef, _mass_def, sigma_m
from boltzemu.jaxccl.halos.profiles.base import HaloProfileMatter, _trailing, ccl_shaped


class HaloProfileNFW(HaloProfileMatter):
    r"""The Navarro-Frenk-White matter profile, truncated at the halo radius (the default, as CCL) or not.

    $$
    \begin{gathered}
    \rho(r) = \frac{\rho_s}{x (1 + x)^2}, \\
    x = r / r_s.
    \end{gathered}
    $$

    `fourier(cosmo, k, m, a)` is its Fourier transform in $M_\odot$, analytic with the sine and cosine integrals,
    shape (n_m, n_k).
    """

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: Callable = eqx.field(static=True)
    truncated: bool = eqx.field(static=True, default=True)
    fourier_analytic: bool = eqx.field(static=True, default=True, kw_only=True)        # CCL's choices of method:
    projected_analytic: bool = eqx.field(static=True, default=False, kw_only=True)     # boltzemu uses the exact
    cumul2d_analytic: bool = eqx.field(static=True, default=False, kw_only=True)       # forms where they exist

    def _real_at(self, cosmo, r, m, a):
        m, _, c, r_s = self._scale(cosmo, m, a)
        x = r / _trailing(r_s, r)
        return _trailing(m / (4 * np.pi * r_s**3 * _nfw_mass(c)), r) / (x * (1 + x) ** 2)

    @ccl_shaped
    def fourier(self, cosmo, k, M, a):  # noqa: N803 (CCL's names)
        m = M
        m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
        k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
        radius = self.mass_def.get_radius(cosmo, m, a) / a                     # comoving
        c = self.concentration(cosmo, m, a)
        x = k[None, :] * (radius / c)[:, None]
        si2, ci2 = sici(x)
        p1 = m / (jnp.log(1 + c) - c / (1 + c))
        if self.truncated:
            si1, ci1 = sici((1 + c[:, None]) * x)
            p2 = jnp.sin(x) * (si1 - si2) + jnp.cos(x) * (ci1 - ci2)
            p3 = jnp.sin(c[:, None] * x) / ((1 + c[:, None]) * x)
            return p1[:, None] * (p2 - p3)
        return p1[:, None] * (jnp.sin(x) * (0.5 * np.pi - si2) - jnp.cos(x) * ci2)


class HaloProfileHernquist(HaloProfileMatter):
    r"""The Hernquist (1990) profile, truncated at the halo radius (the default, as CCL) or not:

    $$
    \begin{gathered}
    \rho(r) = \frac{\rho_s}{x (1 + x)^3}, \\
    x = r / r_s.
    \end{gathered}
    $$

    Its Fourier transform is analytic, with the sine and cosine integrals.
    """

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: Callable = eqx.field(static=True)
    truncated: bool = eqx.field(static=True, default=True)
    fourier_analytic: bool = eqx.field(static=True, default=False, kw_only=True)        # CCL's choices of method:
    projected_analytic: bool = eqx.field(static=True, default=False, kw_only=True)     # boltzemu uses the exact
    cumul2d_analytic: bool = eqx.field(static=True, default=False, kw_only=True)       # forms where they exist

    def _real_at(self, cosmo, r, m, a):
        m, _, c, r_s = self._scale(cosmo, m, a)
        x = r / _trailing(r_s, r)
        return _trailing(m / (2 * np.pi * r_s**3 * (c / (1 + c)) ** 2), r) / (x * (1 + x) ** 3)

    @ccl_shaped
    def fourier(self, cosmo, k, M, a):  # noqa: N803 (CCL's names)
        m = M
        m, _, c, r_s = self._scale(cosmo, m, a)
        k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
        x = k[None, :] * r_s[:, None]
        si2, ci2 = sici(x)
        p1 = m / ((c / (c + 1)) ** 2 / 2)
        if self.truncated:
            cp1 = c[:, None] + 1
            si1, ci1 = sici(cp1 * x)
            p2 = x * jnp.sin(x) * (ci1 - ci2) - x * jnp.cos(x) * (si1 - si2)
            p3 = -1 + jnp.sin(c[:, None] * x) / (cp1**2 * x) + cp1 * jnp.cos(c[:, None] * x) / cp1**2
            return p1[:, None] * (p2 - p3) / 2
        p2 = (-x * (2 * jnp.sin(x) * ci2 + np.pi * jnp.cos(x)) + 2 * x * jnp.cos(x) * si2 + 2) / 4
        return p1[:, None] * p2


# k r_s (untruncated)
_EINASTO_Q = np.logspace(np.log10(HALOS.einasto_q_min), np.log10(HALOS.einasto_q_max), HALOS.einasto_n_q)
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(HALOS.einasto_gauss_nodes)


class HaloProfileEinasto(HaloProfileMatter):
    r"""The Einasto (1965) profile, normalised to $M$ within the halo radius:

    $$
    \begin{gathered}
    \rho(r) = \rho_s \exp\left[-\frac{2}{\alpha}\left(x^\alpha - 1\right)\right], \\
    x = r / r_s.
    \end{gathered}
    $$

    Untruncated (the default, as CCL) or truncated at the halo radius. $\alpha$ is a number, or `"cosmo"`: the fit of
    Gao et al. (2008), $\alpha = 0.155 + 0.0095\, \nu^2$ with $\nu$ the peak height of the virial mass. The Fourier
    transform is numerical: FFTLog in $x$ (untruncated) or Gauss-Legendre quadrature over the halo (truncated).
    """

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: Callable = eqx.field(static=True)
    truncated: bool = eqx.field(static=True, default=False)
    alpha: Union[float, str] = eqx.field(static=True, default="cosmo")
    projected_quad: bool = eqx.field(static=True, default=False, kw_only=True)         # CCL's choice of method

    def get_alpha(self, cosmo, m, a):
        m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
        if self.alpha != "cosmo":
            return jnp.full_like(m, float(self.alpha))
        m_vir = mass_translator(mass_in=self.mass_def, mass_out=MassDef("vir", "matter"),
                                concentration=self.concentration)(cosmo, m, a)
        nu = 1.686 / sigma_m(cosmo, m_vir, a)
        return 0.155 + 0.0095 * nu**2

    def _mass_within(self, c, alpha):
        """M / (rho_s r_s^3) within the concentration c."""
        s = 3 / alpha
        return (np.pi * 2 ** (2 - s) * alpha ** (s - 1) * jnp.exp(2 / alpha) * jnp.exp(gammaln(s))
                * gammainc(s, 2 / alpha * c**alpha))

    def _real_at(self, cosmo, r, m, a):
        m, _, c, r_s = self._scale(cosmo, m, a)
        alpha = self.get_alpha(cosmo, m, a)
        slope = _trailing(alpha, r)
        x = r / _trailing(r_s, r)
        return _trailing(m / r_s**3 / self._mass_within(c, alpha), r) * jnp.exp(-2 * (x**slope - 1) / slope)

    @ccl_shaped
    def fourier(self, cosmo, k, M, a):  # noqa: N803 (CCL's names)
        m = M
        m, _, c, r_s = self._scale(cosmo, m, a)
        k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
        alpha = self.get_alpha(cosmo, m, a)
        mass_within = self._mass_within(c, alpha)
        q = k[None, :] * r_s[:, None]                                              # (n_m, n_k)
        if self.truncated:
            x = (jnp.asarray(_GAUSS_X)[None, :] + 1) / 2 * c[:, None]               # nodes on [0, c]
            w = jnp.asarray(_GAUSS_W)[None, :] * c[:, None] / 2
            shape = x**2 * jnp.exp(-2 * (x ** alpha[:, None] - 1) / alpha[:, None]) * w   # (n_m, n_nodes)
            transform = 4 * np.pi * jnp.einsum("mn,mkn->mk", shape, jnp.sinc(q[:, :, None] * x[:, None, :] / np.pi))
        else:
            grid = correlations.FFTLOG_GRID                                         # dimensionless x
            profile = jnp.exp(-2 * (grid[None, :] ** alpha[:, None] - 1) / alpha[:, None])
            table = (2 * np.pi) ** 3 * correlations.hankel(profile, jnp.asarray(_EINASTO_Q), 0)      # (n_m, n_q)
            transform = jax.vmap(lambda row, qq: jnp.interp(jnp.log(qq), jnp.log(jnp.asarray(_EINASTO_Q)), row))(
                table, q)
        return (m / mass_within)[:, None] * transform
