r"""Halo profiles in Fourier space, and the one-halo two-point profiles. See the `halos` package docstring.

The profiles are NFW, Hernquist, Einasto, the HOD of galaxies, the GNFW electron pressure, the CIB emissivity and
the intrinsic shear of satellites; the two-point profiles are `Profile2pt`, `Profile2ptHOD` and `Profile2ptCIB`.
"""

import functools
from typing import Callable, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf, gammainc, gammaln, sici
from scipy import integrate, special

from boltzemu.constants import HALOS, PHYSICS
from boltzemu.jaxccl import correlations, distances
from boltzemu.jaxccl.halos.concentration import _nfw_mass, mass_translator
from boltzemu.jaxccl.halos.massdef import MassDef, _mass_def, rho_m, sigma_m

_GAUSS_T, _GAUSS_V = np.polynomial.legendre.leggauss(HALOS.projection_gauss_nodes)
_GAUSS_T, _GAUSS_V = 0.5 * (_GAUSS_T + 1), 0.5 * _GAUSS_V                                  # on [0, 1]


class _Spherical(eqx.Module):
    """Real space and projections of a profile that gives _real_at(cosmo, r, m, a), its value at comoving radii r of
    shape (n_m, ...) without truncation, and _edge(cosmo, m, a), the comoving radius (n_m,) where it ends. Radii are
    comoving throughout, as in CCL, and every result has shape (n_m, n_r)."""

    def _edge(self, cosmo, m, a):
        radius = self.mass_def.get_radius(cosmo, m, a) / a
        return radius if getattr(self, "truncated", False) else HALOS.projection_reach * radius

    def real(self, cosmo, r, m, a):
        r"""The profile at radius $r$ (zero beyond its edge)."""
        m, r = (jnp.atleast_1d(jnp.asarray(v, dtype=float)) for v in (m, r))
        values = self._real_at(cosmo, jnp.broadcast_to(r, (len(m), len(r))), m, a)
        return jnp.where(r[None, :] <= self._edge(cosmo, m, a)[:, None], values, 0.0)

    def _beyond(self, cosmo, r_t, m, a):
        """Radii r = R cosh(u) from R to the edge, u and the weights du, (n_m, n_r, n_nodes); none if R is outside."""
        ratio = self._edge(cosmo, m, a)[:, None] / r_t[None, :]
        inside = ratio > 1
        reach = jnp.arccosh(jnp.where(inside, ratio, 2.0))
        u = reach[..., None] * _GAUSS_T
        return r_t[None, :, None] * jnp.cosh(u), u, jnp.where(inside, reach, 0.0)[..., None] * _GAUSS_V

    def projected(self, cosmo, r_t, m, a):
        r"""The profile projected along the line of sight at transverse radius $R$ (for matter, in
        $M_\odot\,\mathrm{Mpc}^{-2}$,
        comoving):

        $$
        \Sigma(R) = 2 \int_R^\infty \frac{r\, \rho(r)}{\sqrt{r^2 - R^2}}\, dr.
        $$
        """
        m, r_t = (jnp.atleast_1d(jnp.asarray(v, dtype=float)) for v in (m, r_t))
        r, _, weights = self._beyond(cosmo, r_t, m, a)
        return 2 * jnp.sum(weights * r * self._real_at(cosmo, r, m, a), axis=-1)

    def cumul2d(self, cosmo, r_t, m, a):
        r"""The mean of the projected profile within $R$, $\bar\Sigma(<R)$: what the cylinder of radius $R$ contains,
        over $\pi R^2$."""
        m, r_t = (jnp.atleast_1d(jnp.asarray(v, dtype=float)) for v in (m, r_t))
        sphere = jnp.minimum(r_t[None, :], self._edge(cosmo, m, a)[:, None])[..., None]
        inner = sphere * _GAUSS_T**2                                    # dense at the centre, where profiles are steep
        inside = jnp.sum(_GAUSS_V * 2 * _GAUSS_T * sphere * inner**2 * self._real_at(cosmo, inner, m, a), axis=-1)
        r, u, weights = self._beyond(cosmo, r_t, m, a)
        fraction = 2 / (jnp.exp(2 * u) + 1)                             # 1 - tanh(u): of a shell, within the cylinder
        shells = jnp.sum(weights * fraction * r**2 * r_t[None, :, None] * jnp.sinh(u) * self._real_at(cosmo, r, m, a),
                         axis=-1)
        return 4 * (inside + shells) / r_t[None, :] ** 2


class _Lens(_Spherical):
    """Weak lensing by a halo of matter at comoving transverse radius r, for a lens and a source at a_lens, a_source."""

    def _over_critical(self, cosmo, surface_density, a_lens, a_source):
        return surface_density / a_lens**2 / distances.sigma_critical(cosmo, a_lens, a_source)

    def convergence(self, cosmo, r, m, *, a_lens, a_source):
        r"""The convergence, $\kappa = \Sigma / \Sigma_\mathrm{crit}$."""
        return self._over_critical(cosmo, self.projected(cosmo, r, m, a_lens), a_lens, a_source)

    def shear(self, cosmo, r, m, *, a_lens, a_source):
        r"""The tangential shear,

        $$
        \gamma(r) = \frac{\bar\Sigma(<r) - \Sigma(r)}{\Sigma_\mathrm{crit}}.
        $$
        """
        excess = self.cumul2d(cosmo, r, m, a_lens) - self.projected(cosmo, r, m, a_lens)
        return self._over_critical(cosmo, excess, a_lens, a_source)

    def reduced_shear(self, cosmo, r, m, *, a_lens, a_source):
        r"""The reduced shear, $g = \gamma / (1 - \kappa)$, what the shapes of galaxies measure."""
        where = dict(a_lens=a_lens, a_source=a_source)
        return self.shear(cosmo, r, m, **where) / (1 - self.convergence(cosmo, r, m, **where))

    def magnification(self, cosmo, r, m, *, a_lens, a_source):
        r"""The magnification, $\mu = 1 / [(1 - \kappa)^2 - \gamma^2]$."""
        where = dict(a_lens=a_lens, a_source=a_source)
        return 1 / ((1 - self.convergence(cosmo, r, m, **where)) ** 2 - self.shear(cosmo, r, m, **where) ** 2)


def _trailing(values, r):
    """values (n_m,) shaped to broadcast against radii (n_m, ...)."""
    return values.reshape((-1,) + (1,) * (r.ndim - 1))


class _Profile(eqx.Module):
    """A halo profile that is not a matter density (pressure, emissivity): unit normalisation, as CCL's."""

    is_number_counts = False

    def get_normalization(self, cosmo, a, hmc=None):
        return 1.0


class _MatterProfile(eqx.Module):
    """A matter profile: fourier(cosmo, k, m, a) in M_sun, shape (n_m, n_k), normalised by rho_m."""

    is_number_counts = False

    def get_normalization(self, cosmo, a, hmc=None):
        r"""The matter density that turns the profile into a density contrast (CCL's normalisation)."""
        return rho_m(cosmo)

    def _scale(self, cosmo, m, a):
        """(m, comoving halo radius, concentration, scale radius) as arrays."""
        m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
        radius = self.mass_def.get_radius(cosmo, m, a) / a
        c = self.concentration(cosmo, m, a)
        return m, radius, c, radius / c


class HaloProfileNFW(_Lens, _MatterProfile):
    r"""The Navarro-Frenk-White matter profile, truncated at the halo radius (the default, as CCL) or not.

    $$
    \rho(r) = \frac{\rho_s}{x (1 + x)^2}, \qquad x = r / r_s.
    $$

    `fourier(cosmo, k, m, a)` is its Fourier transform in $M_\odot$, analytic with the sine and cosine integrals,
    shape (n_m, n_k).
    """

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: Callable = eqx.field(static=True)
    truncated: bool = eqx.field(static=True, default=True)

    def _real_at(self, cosmo, r, m, a):
        m, _, c, r_s = self._scale(cosmo, m, a)
        x = r / _trailing(r_s, r)
        return _trailing(m / (4 * np.pi * r_s**3 * _nfw_mass(c)), r) / (x * (1 + x) ** 2)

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


class HaloProfileHernquist(_Lens, _MatterProfile):
    r"""The Hernquist (1990) profile, truncated at the halo radius (the default, as CCL) or not:

    $$
    \rho(r) = \frac{\rho_s}{x (1 + x)^3}, \qquad x = r / r_s.
    $$

    Its Fourier transform is analytic, with the sine and cosine integrals.
    """

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: Callable = eqx.field(static=True)
    truncated: bool = eqx.field(static=True, default=True)

    def _real_at(self, cosmo, r, m, a):
        m, _, c, r_s = self._scale(cosmo, m, a)
        x = r / _trailing(r_s, r)
        return _trailing(m / (2 * np.pi * r_s**3 * (c / (1 + c)) ** 2), r) / (x * (1 + x) ** 3)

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


# k r_s (untruncated)
_EINASTO_Q = np.logspace(np.log10(HALOS.einasto_q_min), np.log10(HALOS.einasto_q_max), HALOS.einasto_n_q)
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(HALOS.einasto_gauss_nodes)


class HaloProfileEinasto(_Lens, _MatterProfile):
    r"""The Einasto (1965) profile, normalised to $M$ within the halo radius:

    $$
    \rho(r) = \rho_s \exp\left[-\frac{2}{\alpha}\left(x^\alpha - 1\right)\right], \qquad x = r / r_s.
    $$

    Untruncated (the default, as CCL) or truncated at the halo radius. $\alpha$ is a number, or "cosmo": the fit of Gao
    et al. (2008), $\alpha = 0.155 + 0.0095\, \nu^2$ with $\nu$ the peak height of the virial mass. The Fourier
    transform is numerical: FFTLog in $x$ (untruncated) or Gauss-Legendre quadrature over the halo (truncated).
    """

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

    def fourier(self, cosmo, k, m, a):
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


class HaloProfileHOD(_MatterProfile):
    r"""Galaxies of a halo occupation distribution (Zheng et al. 2005, as CCL's `HaloProfileHOD`).

    Centrals, a fraction `fc` of them, sit at the centre; satellites follow an NFW profile with scale radius
    $b_g r_s$, truncated at $b_\mathrm{max} R$:

    $$
    N_c(M) = \frac{1}{2}\left[1 + \mathrm{erf}\left(\frac{\ln(M / M_\mathrm{min})}{\sigma_{\ln M}}\right)\right],
    \qquad N_s(M) = \left(\frac{M - M_0}{M_1}\right)^\alpha \text{ for } M > M_0.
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
        r"""$\langle N_g (N_g - 1)\rangle u^2$: the galaxy pairs of one halo (CCL's `Profile2ptHOD`), shape (n_m,
        n_k)."""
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



@functools.lru_cache(maxsize=32)
def _gnfw_fourier_table(c500, alpha, beta, gamma, q_min, q_max, n_q, x_out):
    """F(q) = int x^2 f(x) sin(q x) / (q x) dx of the GNFW shape f(x), from x = 1e-4 to x_out, on n_q log-spaced q
    (scipy's Fourier quadrature, as CCL; computed once per shape)."""
    def shape(x):
        return (c500 * x) ** (-gamma) * (1 + (c500 * x) ** alpha) ** (-(beta - gamma) / alpha)

    q = np.geomspace(q_min, q_max, n_q)
    table = np.array([integrate.quad(lambda x: shape(x) * x, 1e-4, x_out, weight="sin", wvar=qq)[0] / qq for qq in q])
    return np.log(q), table


def _interp_extrapolated(x, xp, fp):
    """Linear interpolation of fp(xp), continued linearly beyond both ends."""
    inside = jnp.interp(x, xp, fp)
    low = fp[0] + (x - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0])
    high = fp[-1] + (x - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
    return jnp.where(x < xp[0], low, jnp.where(x > xp[-1], high, inside))


class HaloProfilePressureGNFW(_Spherical, _Profile):
    r"""The electron pressure of the generalised NFW profile (Arnaud et al. 2010), as CCL's `HaloProfilePressureGNFW`.

    The defaults are those of Planck 2013 XX. In physical $\mathrm{eV\,cm^{-3}}$,

    $$
    P_e(r) = C P_0\, h_{70}^{p_h} \left(c_{500} x\right)^{-\gamma} \left[1 + (c_{500} x)^\alpha\right]^{(\gamma -
    \beta)/\alpha},
    \qquad x = \frac{r}{R_{500c}},
    $$

    $$
    C = 1.65\, h_{70}^2\, E(z)^{8/3} \left(\frac{h_{70}\, b_M M}{3 \times 10^{14} M_\odot}\right)^{2/3 + \alpha_P},
    $$

    with $R_{500c}$ that of the biased mass $b_M M$ (`mass_bias`) and $p_h$ = `P0_hexp`. `fourier(cosmo, k, m, a)` is
    $4\pi R^3 C F(kR)$, with $F$ tabulated once per shape (`c500`, `alpha`, `beta`, `gamma` and `x_out` are static) and
    interpolated in $\ln kR$; `real` and `projected` give $P_e(r)$ and its integral along the line of sight (the
    Compton $y$ of a cluster, up to a factor). `P0`, `alpha_P`, `mass_bias` and `P0_hexp` are differentiable.
    """

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    mass_bias: float = 0.8
    P0: float = 6.41  # noqa: N815 (CCL's names)
    c500: float = eqx.field(static=True, default=1.81)
    alpha: float = eqx.field(static=True, default=1.33)
    alpha_P: float = 0.12  # noqa: N815
    beta: float = eqx.field(static=True, default=4.13)
    gamma: float = eqx.field(static=True, default=0.31)
    P0_hexp: float = -1.0  # noqa: N815
    qrange: tuple = eqx.field(static=True, default=(1e-3, 1e3))
    nq: int = eqx.field(static=True, default=128)
    x_out: float = eqx.field(static=True, default=np.inf)

    def form_factor(self, x):
        return (self.c500 * x) ** (-self.gamma) * (1 + (self.c500 * x) ** self.alpha) ** (
            -(self.beta - self.gamma) / self.alpha)

    def _norm(self, cosmo, m, a):
        h70 = cosmo.h / 0.7
        mass_term = (h70 * m * self.mass_bias / 3e14) ** (2 / 3 + self.alpha_P)
        return self.P0 * h70**self.P0_hexp * 1.65 * h70**2 * mass_term * distances.h_over_h0(cosmo, a) ** (8 / 3)

    def _radius(self, cosmo, m, a):
        return self.mass_def.get_radius(cosmo, m * self.mass_bias, a) / a                 # comoving

    def _edge(self, cosmo, m, a):
        return min(self.x_out, HALOS.projection_reach) * self._radius(cosmo, m, a)

    def _real_at(self, cosmo, r, m, a):
        return _trailing(self._norm(cosmo, m, a), r) * self.form_factor(r / _trailing(self._radius(cosmo, m, a), r))

    def fourier(self, cosmo, k, m, a):
        m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
        k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
        ln_q, table = _gnfw_fourier_table(self.c500, self.alpha, self.beta, self.gamma, *self.qrange, self.nq,
                                          self.x_out)
        radius = self._radius(cosmo, m, a)
        f = _interp_extrapolated(jnp.log(k[None, :] * radius[:, None]), jnp.asarray(ln_q), jnp.asarray(table))
        return (4 * np.pi * radius**3 * self._norm(cosmo, m, a))[:, None] * f


_CIB_X, _CIB_W = np.polynomial.legendre.leggauss(HALOS.cib_gauss_nodes)


class HaloProfileCIBShang12(_Profile):
    r"""The CIB emissivity of Shang et al. (2012), as CCL's `HaloProfileCIBShang12`, at the observed frequency `nu_GHz`.

    $$
    j(k|M) = \frac{1}{4\pi} \left[L_c + L_s\, u(k|M)\right] S(\nu / a),
    $$

    with $u$ the normalised NFW profile. A (sub)halo of mass $m$ emits

    $$
    L(m, a) = L_0\, a^{-s_z}\, m\, G(\log_{10} m;\ \log_{10} M_\mathrm{eff}, \sigma_{\log_{10} M}),
    $$

    $G$ a normalised Gaussian; centrals emit above $M_\mathrm{min}$, satellites through the subhalo mass function of
    Tinker & Wetzel (2010). $S$ is a modified black body of temperature $T_0 a^{-\alpha}$ and index $\beta$, with a
    power law $\nu^{-\gamma}$ above its joining frequency, and $S = 1$ there. With the default $L_0$ the units are
    $\mathrm{Jy\,Mpc^{-1}\,sr^{-1}}$. Every parameter but `Mmin` is differentiable.
    """

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: Callable = eqx.field(static=True)
    nu_GHz: float  # noqa: N815 (CCL's names)
    alpha: float = 0.36
    T0: float = 24.4  # noqa: N815
    beta: float = 1.75
    gamma: float = 1.7
    s_z: float = 3.6
    log10Meff: float = 12.6  # noqa: N815
    siglog10M: float = 0.707  # noqa: N815
    Mmin: float = eqx.field(static=True, default=1e10)  # noqa: N815
    L0: float = 6.4e-8  # noqa: N815

    def spectrum(self, nu, a):
        r"""$S$ at the emitted frequency $\nu$ (GHz)."""
        x = PHYSICS.h_ghz_over_k_b * nu * a**self.alpha / self.T0
        q = self.beta + 3 + self.gamma
        x0 = q
        for _ in range(30):                         # d ln S / d ln x = -gamma at the join: x0 = q (1 - exp(-x0))
            x0 = q * (1 - jnp.exp(-x0))

        def black_body(y):
            return y ** (3 + self.beta) / jnp.expm1(y)

        below = black_body(jnp.minimum(x, x0)) / black_body(x0)
        return jnp.where(x <= x0, below, (x0 / x) ** self.gamma)

    def luminosity(self, log10_m, a):
        gauss = jnp.exp(-0.5 * ((log10_m - self.log10Meff) / self.siglog10M) ** 2) / np.sqrt(2 * np.pi)
        return self.L0 * a ** (-self.s_z) * 10.0**log10_m * gauss / self.siglog10M

    def central_luminosity(self, m, a):
        return jnp.where(m >= self.Mmin, self.luminosity(jnp.log10(m), a), 0.0)

    def satellite_luminosity(self, m, a):
        r"""The luminosity of the satellites of a halo of mass $m$:

        $$
        L_s(m) = \int_{M_\mathrm{min}}^{2.5\, m} \frac{dN}{d\ln m_s}\, L(m_s)\, d\ln m_s,
        $$

        beyond which the subhalo mass function is below $10^{-40}$.
        """
        low, high = np.log10(self.Mmin), jnp.log10(m) + np.log10(2.5)
        half = 0.5 * jnp.maximum(high - low, 0.0)[:, None]
        log10_sub = low + half * (jnp.asarray(_CIB_X)[None, :] + 1)
        ratio = 10.0**log10_sub / m[:, None]
        subhalos = 0.3 * ratio**-0.7 * jnp.exp(-9.9 * ratio**2.5)
        integral = jnp.sum(jnp.asarray(_CIB_W) * subhalos * self.luminosity(log10_sub, a), axis=1)
        return jnp.where(m >= self.Mmin, half[:, 0] * np.log(10) * integral, 0.0)

    def _parts(self, cosmo, k, m, a):
        """Centrals (n_m, 1) and satellites (n_m, n_k), without the spectrum."""
        m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
        nfw = HaloProfileNFW(mass_def=self.mass_def, concentration=self.concentration)
        u = nfw.fourier(cosmo, k, m, a) / m[:, None]
        return self.central_luminosity(m, a)[:, None], self.satellite_luminosity(m, a)[:, None] * u

    def fourier(self, cosmo, k, m, a):
        centrals, satellites = self._parts(cosmo, k, m, a)
        return (centrals + satellites) * self.spectrum(self.nu_GHz / a, a) / (4 * np.pi)

    def fourier_variance(self, cosmo, k, m, a, nu_other=None):
        r"""The pairs of emitters of one halo, without the centrals' self-pairs, between this frequency and `nu_other`
        (CCL's
        `Profile2ptCIB`): $2 L_c L_s u + (L_s u)^2$.
        """
        centrals, satellites = self._parts(cosmo, k, m, a)
        nu_other = self.nu_GHz if nu_other is None else nu_other
        spectra = self.spectrum(self.nu_GHz / a, a) * self.spectrum(nu_other / a, a)
        return (2 * centrals * satellites + satellites**2) * spectra / (4 * np.pi) ** 2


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
    """

    fc_0: float = 0.0
    a1h: float = 0.001
    b: float = eqx.field(static=True, default=-2)
    lmax: int = eqx.field(static=True, default=6)

    def __check_init__(self):
        if not 2 <= self.lmax <= 12:
            raise ValueError("lmax must be between 2 and 12")

    def gamma_I(self, r, r_halo):  # noqa: N802 (CCL's name)
        if self.b == 0:
            return self.a1h * jnp.ones_like(r)
        return jnp.minimum(self.a1h * (jnp.maximum(r, 0.06) / r_halo) ** self.b, 0.3)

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


class Profile2pt(eqx.Module):
    r"""The one-halo two-point profile, $\langle u_1 u_2\rangle = (1 + r_\mathrm{corr})\, u_1 u_2$ (CCL's `Profile2pt`).

    `r_corr` correlates the scatter of the two profiles at fixed mass.
    """

    r_corr: float = 0.0

    def fourier_2pt(self, cosmo, k, m, a, prof, prof2=None):
        u1 = prof.fourier(cosmo, k, m, a)
        u2 = u1 if prof2 is None or prof2 is prof else prof2.fourier(cosmo, k, m, a)
        return (1 + self.r_corr) * u1 * u2


class Profile2ptHOD(Profile2pt):
    r"""$\langle N_g (N_g - 1)\rangle u^2$ of a galaxy profile with itself, without the central-central self-pairs
    (CCL's
    `Profile2ptHOD`); for two different profiles, the plain product.
    """

    def fourier_2pt(self, cosmo, k, m, a, prof, prof2=None):
        if prof2 is None or prof2 is prof:
            return prof.fourier_variance(cosmo, k, m, a)
        return super().fourier_2pt(cosmo, k, m, a, prof, prof2)


class Profile2ptCIB(Profile2pt):
    r"""The CIB of one halo at two frequencies, without the centrals' self-pairs (CCL's `Profile2ptCIB`)."""

    def fourier_2pt(self, cosmo, k, m, a, prof, prof2=None):
        prof2 = prof if prof2 is None else prof2
        if not (isinstance(prof, HaloProfileCIBShang12) and isinstance(prof2, HaloProfileCIBShang12)):
            raise TypeError("both profiles must be HaloProfileCIBShang12")
        return prof.fourier_variance(cosmo, k, m, a, nu_other=prof2.nu_GHz)
