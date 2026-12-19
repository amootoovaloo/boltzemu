"""Halo profiles in Fourier space (NFW, Hernquist, Einasto, the HOD of galaxies) and the one-halo two-point
profiles (Profile2pt, Profile2ptHOD). See the halos package docstring."""

from typing import Callable, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf, gammainc, gammaln, sici

from boltzemu.constants import (
    EINASTO_GAUSS_NODES,
    EINASTO_N_Q,
    EINASTO_Q_MAX,
    EINASTO_Q_MIN,
)
from boltzemu.jaxccl import correlations
from boltzemu.jaxccl.halos.concentration import _nfw_mass, mass_translator
from boltzemu.jaxccl.halos.massdef import MassDef, _mass_def, rho_m, sigma_m


class _MatterProfile(eqx.Module):
    """A matter profile: fourier(cosmo, k, m, a) in M_sun, shape (n_m, n_k), normalised by rho_m."""

    is_number_counts = False

    def get_normalization(self, cosmo, a, hmc=None):
        """The matter density that turns the profile into a density contrast (CCL's normalisation)."""
        return rho_m(cosmo)

    def _scale(self, cosmo, m, a):
        """(m, comoving halo radius, concentration, scale radius) as arrays."""
        m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
        radius = self.mass_def.get_radius(cosmo, m, a) / a
        c = self.concentration(cosmo, m, a)
        return m, radius, c, radius / c


class HaloProfileNFW(_MatterProfile):
    """The Navarro-Frenk-White matter profile; truncated at the halo radius (the default, as CCL) or not.
    fourier(cosmo, k, m, a) is its Fourier transform in M_sun (analytic, with Si and Ci), shape (n_m, n_k)."""

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: Callable = eqx.field(static=True)
    truncated: bool = eqx.field(static=True, default=True)

    def fourier(self, cosmo, k, m, a):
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


class HaloProfileHernquist(_MatterProfile):
    """The Hernquist (1990) profile, rho = rho_s / (x (1 + x)^3), truncated at the halo radius (the default, as
    CCL) or not; its Fourier transform is analytic (with Si and Ci)."""

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: Callable = eqx.field(static=True)
    truncated: bool = eqx.field(static=True, default=True)

    def fourier(self, cosmo, k, m, a):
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


_EINASTO_Q = np.logspace(np.log10(EINASTO_Q_MIN), np.log10(EINASTO_Q_MAX), EINASTO_N_Q)   # k r_s (untruncated)
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(EINASTO_GAUSS_NODES)


class HaloProfileEinasto(_MatterProfile):
    """The Einasto (1965) profile, rho = rho_s exp(-2 (x^alpha - 1) / alpha), x = r / r_s, normalised to M within
    the halo radius; untruncated (the default, as CCL) or truncated there. alpha a number, or "cosmo": the fit
    of Gao et al. (2008), alpha = 0.155 + 0.0095 nu^2 with nu of the virial mass. The Fourier transform is
    numerical: FFTLog in x (untruncated) or Gauss-Legendre quadrature over the halo (truncated)."""

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: Callable = eqx.field(static=True)
    truncated: bool = eqx.field(static=True, default=False)
    alpha: Union[float, str] = eqx.field(static=True, default="cosmo")

    def get_alpha(self, cosmo, m, a):
        m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
        if self.alpha != "cosmo":
            return jnp.full_like(m, float(self.alpha))
        m_vir = mass_translator(mass_in=self.mass_def, mass_out=MassDef("vir", "matter"),
                                concentration=self.concentration)(cosmo, m, a)
        nu = 1.686 / sigma_m(cosmo, m_vir, a)
        return 0.155 + 0.0095 * nu**2

    def fourier(self, cosmo, k, m, a):
        m, _, c, r_s = self._scale(cosmo, m, a)
        k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
        alpha = self.get_alpha(cosmo, m, a)
        s = 3 / alpha
        mass_within = (np.pi * 2 ** (2 - s) * alpha ** (s - 1) * jnp.exp(2 / alpha) * jnp.exp(gammaln(s))
                       * gammainc(s, 2 / alpha * c**alpha))                    # M / (rho_s r_s^3)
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


class HaloProfileHOD(_MatterProfile):
    """Galaxies of a halo occupation distribution (Zheng et al. 2005, as CCL's HaloProfileHOD): centrals
    N_c = [1 + erf(ln(M / M_min) / sigma_lnM)] / 2 at the centre (a fraction fc of them), satellites
    N_s = ((M - M0) / M1)^alpha for M > M0 in an NFW profile with scale radius bg r_s, truncated at bmax R.
    Each parameter p evolves as p_0 + p_p (a - a_pivot); log10 masses in M_sun. ns_independent: satellites need
    no central. Normalised by the mean galaxy density n_g = int n(M) <N_g>(M), so fourier gives the galaxy
    count profile; the parameters are differentiable."""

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

    is_number_counts = True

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

    def fourier(self, cosmo, k, m, a):
        n_c, n_s, fc = self._occupation(m, a)
        u = self._satellite_fourier(cosmo, k, m, a)
        return n_c * fc + n_s * u if self.ns_independent else n_c * (fc + n_s * u)

    def fourier_variance(self, cosmo, k, m, a):
        """<N_g (N_g - 1)> u^2: the galaxy pairs of one halo (CCL's Profile2ptHOD), shape (n_m, n_k)."""
        n_c, n_s, fc = self._occupation(m, a)
        satellites = n_s * self._satellite_fourier(cosmo, k, m, a)
        if self.ns_independent:
            return 2 * n_c * fc * satellites + satellites**2
        return n_c * (2 * fc * satellites + satellites**2)

    def get_normalization(self, cosmo, a, hmc=None):
        """The mean galaxy density n_g (1/Mpc^3), from the mass function of hmc."""
        if hmc is None:
            raise ValueError("the HOD's normalisation, the mean galaxy density, needs a halo-model calculator (hmc)")

        def mean_number(m):
            n_c, n_s, fc = self.n_centrals(m, a), self.n_satellites(m, a), self._at("fc", a)
            return n_c * fc + n_s if self.ns_independent else n_c * (fc + n_s)

        return hmc.integrate_over_massfunc(mean_number, cosmo, a)



class Profile2pt(eqx.Module):
    """The one-halo two-point profile <u1 u2> = (1 + r_corr) u1 u2 (CCL's Profile2pt): r_corr correlates the
    two profiles' scatter at fixed mass."""

    r_corr: float = 0.0

    def fourier_2pt(self, cosmo, k, m, a, prof, prof2=None):
        u1 = prof.fourier(cosmo, k, m, a)
        u2 = u1 if prof2 is None or prof2 is prof else prof2.fourier(cosmo, k, m, a)
        return (1 + self.r_corr) * u1 * u2


class Profile2ptHOD(Profile2pt):
    """<N_g (N_g - 1)> u^2 of a galaxy profile with itself, without central-central self-pairs (CCL's
    Profile2ptHOD); for two different profiles, the plain product."""

    def fourier_2pt(self, cosmo, k, m, a, prof, prof2=None):
        if prof2 is None or prof2 is prof:
            return prof.fourier_variance(cosmo, k, m, a)
        return super().fourier_2pt(cosmo, k, m, a, prof, prof2)
