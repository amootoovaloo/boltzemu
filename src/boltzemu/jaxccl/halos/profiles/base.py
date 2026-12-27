"""What every profile shares: the profile in real space, its projection and lensing, the normalisations, and the
public base classes (CCL's `HaloProfile`, `HaloProfileMatter`, `HaloProfilePressure`, `HaloProfileCIB`). See the
`halos` package docstring."""

import functools
import inspect
from functools import lru_cache

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import loggamma

from boltzemu.constants import HALOS
from boltzemu.interpolation import cubic
from boltzemu.jaxccl import distances
from boltzemu.jaxccl.halos.massdef import MassDef, _mass_def, rho_m

_GAUSS_T, _GAUSS_V = np.polynomial.legendre.leggauss(HALOS.projection_gauss_nodes)
_GAUSS_T, _GAUSS_V = 0.5 * (_GAUSS_T + 1), 0.5 * _GAUSS_V                                  # on [0, 1]



def ccl_shaped(method):
    """CCL's shapes for a profile's method(cosmo, x, M, ...), x the radii or wavenumbers: (n_M, n_x), the axis of a
    number dropped (both for two numbers)."""
    signature = inspect.signature(method)
    x_name = list(signature.parameters)[2]

    @functools.wraps(method)
    def shaped(self, *args, **kwargs):
        # the method is given arrays, so that the shaped methods it calls keep both axes; the axes are dropped here
        bound = signature.bind(self, *args, **kwargs)
        x, mass = bound.arguments[x_name], bound.arguments["M"]
        bound.arguments[x_name], bound.arguments["M"] = (jnp.atleast_1d(jnp.asarray(v)) for v in (x, mass))
        values = method(*bound.args, **bound.kwargs)
        if np.ndim(x) == 0:
            values = values[:, 0]
        if np.ndim(mass) == 0:
            values = values[0]
        return values

    return shaped


class _Spherical(eqx.Module):
    """Real space and projections of a profile that gives _real_at(cosmo, r, m, a), its value at comoving radii r of
    shape (n_m, ...) without truncation, and _edge(cosmo, m, a), the comoving radius (n_m,) where it ends. Radii are
    comoving throughout, as in CCL, and every result has shape (n_m, n_r)."""

    def _edge(self, cosmo, m, a):
        radius = self.mass_def.get_radius(cosmo, m, a) / a
        return radius if getattr(self, "truncated", False) else HALOS.projection_reach * radius

    @ccl_shaped
    def real(self, cosmo, r, M, a):  # noqa: N803 (CCL's names)
        r"""The profile at radius $r$ (zero beyond its edge)."""
        m = M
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

    @ccl_shaped
    def projected(self, cosmo, r_t, M, a):  # noqa: N803 (CCL's names)
        r"""The profile projected along the line of sight at transverse radius $R$ (for matter, in
        $M_\odot\,\mathrm{Mpc}^{-2}$,
        comoving):

        $$
        \Sigma(R) = 2 \int_R^\infty \frac{r\, \rho(r)}{\sqrt{r^2 - R^2}}\, dr.
        $$
        """
        m = M
        m, r_t = (jnp.atleast_1d(jnp.asarray(v, dtype=float)) for v in (m, r_t))
        r, _, weights = self._beyond(cosmo, r_t, m, a)
        return 2 * jnp.sum(weights * r * self._real_at(cosmo, r, m, a), axis=-1)

    @ccl_shaped
    def cumul2d(self, cosmo, r_t, M, a):  # noqa: N803 (CCL's names)
        r"""The mean of the projected profile within $R$, $\bar\Sigma(<R)$: what the cylinder of radius $R$ contains,
        over $\pi R^2$."""
        m = M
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

    @ccl_shaped
    def convergence(self, cosmo, r, M, *, a_lens, a_source):  # noqa: N803 (CCL's names)
        r"""The convergence, $\kappa = \Sigma / \Sigma_\mathrm{crit}$."""
        m = M
        return self._over_critical(cosmo, self.projected(cosmo, r, m, a_lens), a_lens, a_source)

    @ccl_shaped
    def shear(self, cosmo, r, M, *, a_lens, a_source):  # noqa: N803 (CCL's names)
        r"""The tangential shear,

        $$
        \gamma(r) = \frac{\bar\Sigma(<r) - \Sigma(r)}{\Sigma_\mathrm{crit}}.
        $$
        """
        m = M
        excess = self.cumul2d(cosmo, r, m, a_lens) - self.projected(cosmo, r, m, a_lens)
        return self._over_critical(cosmo, excess, a_lens, a_source)

    @ccl_shaped
    def reduced_shear(self, cosmo, r, M, *, a_lens, a_source):  # noqa: N803 (CCL's names)
        r"""The reduced shear, $g = \gamma / (1 - \kappa)$, what the shapes of galaxies measure."""
        m = M
        where = dict(a_lens=a_lens, a_source=a_source)
        return self.shear(cosmo, r, m, **where) / (1 - self.convergence(cosmo, r, m, **where))

    @ccl_shaped
    def magnification(self, cosmo, r, M, *, a_lens, a_source):  # noqa: N803 (CCL's names)
        r"""The magnification, $\mu = 1 / [(1 - \kappa)^2 - \gamma^2]$."""
        m = M
        where = dict(a_lens=a_lens, a_source=a_source)
        return 1 / ((1 - self.convergence(cosmo, r, m, **where)) ** 2 - self.shear(cosmo, r, m, **where) ** 2)


def _trailing(values, r):
    """values (n_m,) shaped to broadcast against radii (n_m, ...)."""
    return values.reshape((-1,) + (1,) * (r.ndim - 1))


@lru_cache(maxsize=4)
def _fftlog(reach):
    """The FFTLog of a profile from radii x (in halo radii) to q = k R: (ln x, ln q, the factors of each Fourier
    mode (the Mellin transform of j_0 at bias + i eta, times the phase of the two grids), the weights of the
    profile). The edge of the profile, x = reach, is a point of the grid with half weight (the step
    as the trapezoid sees it), and zeros pad it to `HALOS.fourier_padding` times the edge."""
    step = np.log(10.0) / HALOS.fourier_n_per_decade
    inside = int(round(np.log(reach / HALOS.fourier_x_min) / step))
    padding = int(round(np.log(HALOS.fourier_padding) / step))
    padding += (inside + padding + 1) % 2                                   # an even number of points
    ln_x = np.log(reach) + step * np.arange(-inside, padding + 1)
    n = len(ln_x)
    ln_q = -ln_x[::-1]                                                      # q_0 = 1 / x_max
    eta = 2 * np.pi * np.fft.fftfreq(n) * n / (n * step)
    s = HALOS.fourier_bias + 1j * eta
    mellin = 2 ** (s - 2) * np.sqrt(np.pi) * np.exp(loggamma(s / 2) - loggamma((3 - s) / 2))
    mellin[n // 2] = 0.0                                                    # the Nyquist mode
    factors = mellin * np.exp(-1j * eta * (ln_x[0] + ln_q[0]))
    weights = np.ones(n)
    weights[inside] = 0.5
    weights[inside + 1:] = 0.0
    return ln_x, ln_q, factors, weights


class HaloProfile(_Lens):
    r"""A halo profile of one's own, CCL's `HaloProfile`: subclass it and define `_real`, `_fourier`, or both.

    `_real(cosmo, r, M, a)` gives the profile at comoving radii $r$ (Mpc, shape (n_r,)) for masses $M$ ($M_\odot$,
    shape (n_M,)), of shape (n_M, n_r); `real`, `projected`, `cumul2d` and, without `_fourier`, `fourier` follow
    from it. The Fourier transform is then computed by FFTLog,

    $$
    \tilde\rho(k) = 4\pi \int_0^\infty r^2 \rho(r)\, j_0(kr)\, dr,
    $$

    with the power-law bias `HALOS.fourier_bias` (the profile's cusp must be shallower than $r^{-2.5}$),

    on `HALOS.fourier_n_per_decade` radii per decade from `HALOS.fourier_x_min` halo radii to the edge (one halo
    radius if `truncated`, `HALOS.projection_reach` otherwise), padded with zeros. `_fourier(cosmo, k, M, a)`, of shape
    (n_M, n_k), replaces it. The normalisation is one; `HaloProfileMatter` divides by the matter density.

    Example:
        ```python
        class Isothermal(bp.halos.HaloProfileMatter):
            truncated: bool = True

            def _real(self, cosmo, r, M, a):
                radius = self.mass_def.get_radius(cosmo, M, a) / a          # comoving
                return M[:, None] / (4 * jnp.pi * radius[:, None] * r[None, :] ** 2)

        profile = Isothermal(mass_def="200m")
        u = profile.fourier(cosmo, k, M, a)
        ```

    Attributes:
        mass_def: The mass definition: a `MassDef` or its name (`"200m"`, `"200c"`, `"500c"`, `"vir"`, `"fof"`).
    """

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def)
    concentration: object = eqx.field(static=True, default=None, kw_only=True)     # CCL's: for profiles that use one
    is_number_counts: bool = eqx.field(static=True, default=False, kw_only=True)   # CCL's: True for galaxies

    @ccl_shaped
    def fourier_variance(self, cosmo, k, M, a):  # noqa: N803 (CCL's names)
        r"""$\langle u^2 \rangle(k|M)$, CCL's default: the square of the profile (galaxy profiles have their own)."""
        return self.fourier(cosmo, k, M, a) ** 2

    def update_precision_fftlog(self, **kwargs):
        """CCL's settings of its FFTLog: boltzemu's transforms take theirs from `HALOS` (constants), so these have no
        effect; the profile itself is returned."""
        return self

    def get_normalization(self, cosmo, a, hmc=None):
        r"""What turns the profile into the field it traces: one, as CCL's."""
        return 1.0

    def _real(self, cosmo, r, M, a):  # noqa: N803 (CCL's names)
        raise NotImplementedError(f"{type(self).__name__} defines neither _real nor _fourier")

    def _real_at(self, cosmo, r, m, a):
        """_real at radii r of shape (n_m, ...), one mass at a time. A `_real` written with NumPy, as CCL's users
        write it, cannot be traced by JAX: given numbers (not inside jit or grad), it is then called for one mass after
        the other."""
        flat = r.reshape(r.shape[0], -1)
        try:
            values = jax.vmap(lambda radii, mass: jnp.reshape(self._real(cosmo, radii, mass[None], a), (-1,)))(flat, m)
        except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
            if any(isinstance(x, jax.core.Tracer) for x in (flat, m, a)):
                raise TypeError(f"{type(self).__name__}._real uses NumPy, which JAX cannot trace: write it with "
                                "jax.numpy to use it inside jit or grad") from None
            values = jnp.stack([jnp.reshape(jnp.asarray(self._real(cosmo, np.asarray(flat[i]), np.asarray(m[i:i + 1]),
                                                                   a)), (-1,)) for i in range(len(m))])
        return values.reshape(r.shape)

    def _scale(self, cosmo, m, a):
        """(m, comoving halo radius, concentration, scale radius) as arrays."""
        m = jnp.atleast_1d(jnp.asarray(m, dtype=float))
        radius = self.mass_def.get_radius(cosmo, m, a) / a
        c = self.concentration(cosmo, m, a)
        return m, radius, c, radius / c

    @ccl_shaped
    def fourier(self, cosmo, k, M, a):  # noqa: N803 (CCL's names)
        r"""The Fourier transform of the profile, shape (n_M, n_k): `_fourier` if defined, else by FFTLog."""
        m = jnp.atleast_1d(jnp.asarray(M, dtype=float))
        k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
        if hasattr(self, "_fourier"):
            return jnp.reshape(self._fourier(cosmo, k, m, a), (len(m), len(k)))
        reach = 1.0 if getattr(self, "truncated", False) else HALOS.projection_reach
        ln_x, ln_q, factors, weights = _fftlog(reach)
        radius = self.mass_def.get_radius(cosmo, m, a) / a                                  # comoving
        x, ln_q = jnp.exp(jnp.asarray(ln_x)), jnp.asarray(ln_q)
        values = self._real_at(cosmo, radius[:, None] * x[None, :], m, a) * jnp.asarray(weights)  # (n_m, n_x)
        bias = HALOS.fourier_bias
        modes = jnp.fft.fft(x ** (3 - bias) * values, axis=-1) / len(ln_x)
        table = jnp.exp(-bias * ln_q) * jnp.real(jnp.fft.fft(modes * jnp.asarray(factors), axis=-1))  # (n_m, n_q)
        at_k = jax.vmap(lambda ln_kr, row: cubic(ln_kr, jnp.asarray(ln_q), row))(
            jnp.log(k[None, :] * radius[:, None]), table)
        return 4 * np.pi * radius[:, None] ** 3 * at_k


class HaloProfileMatter(HaloProfile):
    r"""A profile of matter, CCL's `HaloProfileMatter`: `fourier` in $M_\odot$, normalised by the matter density
    $\bar\rho_m$ into a density contrast, and lensing by the halo (`convergence`, `shear`, `reduced_shear`,
    `magnification`). Subclass it as `HaloProfile`."""

    def get_normalization(self, cosmo, a, hmc=None):
        r"""The matter density that turns the profile into a density contrast (CCL's normalisation)."""
        return rho_m(cosmo)


class HaloProfilePressure(HaloProfile):
    r"""A profile of electron pressure, CCL's `HaloProfilePressure` (for the thermal SZ effect): unit
    normalisation."""


class HaloProfileCIB(HaloProfile):
    r"""A profile of CIB emissivity, CCL's `HaloProfileCIB`: unit normalisation."""
