"""What every profile shares: the profile in real space, its projection and lensing, and the
normalisations. See the `halos` package docstring."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import HALOS
from boltzemu.jaxccl import distances
from boltzemu.jaxccl.halos.massdef import rho_m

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
