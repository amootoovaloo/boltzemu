r"""Covariances of angular power spectra (CCL's covariances), and the noise of shear and galaxy samples.

**Gaussian.** For tracers $a, b, c, d$ and multipole bins of width $\Delta\ell$ centred on $\ell$, over a
fraction $f_\mathrm{sky}$ of the sky,

$$
\begin{gathered}
\mathrm{Cov}\left[C_\ell^{ab}, C_{\ell'}^{cd}\right] = \delta_{\ell\ell'} \frac{\tilde C_\ell^{ac} \tilde C_\ell^{bd} +
\tilde C_\ell^{ad} \tilde C_\ell^{bc}}{(2\ell + 1)\, \Delta\ell\, f_\mathrm{sky}}, \\
\tilde C^{ij} = C^{ij} + \delta_{ij} N^i,
\end{gathered}
$$

with the shape noise $N = \sigma_e^2 / n$ for cosmic shear ($\sigma_e$ per component) and the shot noise $N = 1/n$
for galaxy counts, $n$ the number density per steradian. Pure JAX: with $C_\ell$ from `angular_cl_matrix`, a
Fisher matrix $F = J^T \mathrm{Cov}^{-1} J$ follows from $J$ = `jax.jacfwd` of the data vector.

**Non-Gaussian**, in the Limber approximation, from a trispectrum $T(k_1, k_2, a)$ tabulated as a `Tk3D` (the halo
model's: `halos.halomod_Tk3D_1h`, `halos.halomod_Tk3D_SSC`, `halos.halomod_Tk3D_cNG`). With $K_a(\ell, \chi)$ the
full kernel of tracer $a$ (every term, its $\ell$ prefactor included) and $k_i = (\ell_i + \tfrac{1}{2})/r(\chi)$,

$$
\mathrm{Cov}^\mathrm{cNG} = \frac{1}{4\pi f_\mathrm{sky}} \int \frac{d\chi}{r^6(\chi)}\, K_a K_b(\ell)\,
K_c K_d(\ell')\, T(k_1, k_2, a),
$$

$$
\mathrm{Cov}^\mathrm{SSC} = \int \frac{d\chi}{r^4(\chi)}\, K_a K_b(\ell)\, K_c K_d(\ell')\, \sigma_B^2(a)\,
T(k_1, k_2, a),
$$

with $\sigma_B^2$ the variance of the background density in a disc of the survey's area (`sigma2_B_disc`). As in
CCL, the covariances are returned with shape (n_ell2, n_ell1).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy import special

from boltzemu.constants import COVARIANCES
from boltzemu.jaxccl import cells, distances
from boltzemu.jaxccl.compat import get_pk_spline_a, power_function

ARCMIN2_PER_STERADIAN = (180 * 60 / np.pi) ** 2


def shape_noise(sigma_e, density_arcmin2):
    r"""The shape noise of cosmic shear, $N = \sigma_e^2 / n$.

    Args:
        sigma_e: Intrinsic ellipticity dispersion per shear component, $\sigma_e$.
        density_arcmin2: Number density $n$, galaxies per $\mathrm{arcmin}^2$.

    Returns:
        $N$, per steradian.
    """
    return sigma_e**2 / (density_arcmin2 * ARCMIN2_PER_STERADIAN)


def shot_noise(density_arcmin2):
    r"""The shot noise of galaxy counts, $N = 1/n$, for $n$ in galaxies per $\mathrm{arcmin}^2$ (per steradian)."""
    return 1 / (density_arcmin2 * ARCMIN2_PER_STERADIAN)


def pairs(n_tracers):
    r"""The ordered pairs $(i, j)$, $i \le j$, of the data vector."""
    return [(i, j) for i in range(n_tracers) for j in range(i, n_tracers)]


def data_vector(cl):
    r"""$C_\ell$ of every pair ($i \le j$) from an (n, n, n_ell) array, concatenated: shape (n_pairs × n_ell,)."""
    return jnp.concatenate([cl[i, j] for i, j in pairs(cl.shape[0])])


def gaussian_covariance(cl, noise, ell, delta_ell, f_sky):
    r"""The Gaussian covariance of `data_vector(cl)`, block-diagonal in $\ell$ (module docstring).

    Args:
        cl: Signal spectra, (n, n, n_ell).
        noise: Noise of each tracer, (n,), added to its auto-spectrum.
        ell: Bin centres, (n_ell,).
        delta_ell: Bin widths, (n_ell,).
        f_sky: Observed fraction of the sky.

    Returns:
        The covariance, (n_pairs × n_ell, n_pairs × n_ell).
    """
    n = cl.shape[0]
    total = cl + jnp.eye(n)[:, :, None] * jnp.asarray(noise, dtype=float)[:, None, None]
    modes = (2 * jnp.asarray(ell, dtype=float) + 1) * jnp.asarray(delta_ell, dtype=float) * f_sky
    a, b = np.array(pairs(n)).T
    c, d = a, b  # the pairs of the columns
    a, b = a[:, None], b[:, None]
    blocks = (total[a, c] * total[b, d] + total[a, d] * total[b, c]) / modes  # (n_pairs, n_pairs, n_ell)
    n_pairs, n_ell = blocks.shape[1:]
    at = np.arange(n_ell)  # each block is diagonal in ell
    covariance = jnp.zeros((n_pairs, n_ell, n_pairs, n_ell)).at[:, at, :, at].set(jnp.moveaxis(blocks, -1, 0))
    return covariance.reshape(n_pairs * n_ell, n_pairs * n_ell)


# ------------------------------------------------------------------------------------------------------------
# trispectra


class Tk3D(eqx.Module):
    r"""A trispectrum $T(k_1, k_2, a)$ on a grid of scale factors and $\ln k$ (CCL's `Tk3D`), called as
    `tk(k1, k2, a)`: $T$ at k1 (n_a, n1), k2 (n_a, n2) and a (n_a,), of shape (n_a, n1, n2).

    Either a full table, or, when it factorises as $T = p_1(k_1, a)\, p_2(k_2, a)$, the two factors. Outside the grid
    the nearest value is used. In $k_1$ and $k_2$ the interpolation is linear on triangles, the grid's cells cut
    along $k_1 = k_2$: the trispectrum of several halos has a narrow ridge there, which bilinear interpolation would
    mix with its sides.

    CCL lays its arrays out as (n_a, n_k2, n_k1), the last axis for $k_1$, the wavenumber of the first pair of tracers
    of a covariance (as its trispectrum functions return them); boltzemu's `table` is (n_a, n_k1, n_k2). CCL's
    arguments (`tkk_arr`), its call `tk(k, a)` and `get_spline_arrays` are in CCL's layout.

    Attributes:
        a: Scale factors, increasing, (n_a,).
        ln_k: $\ln k$, k in $\mathrm{Mpc}^{-1}$, (n_k,).
        table: The full table, (n_a, n_k, n_k), indexed [a, k1, k2]; or None.
        pk1: The first factor, (n_a, n_k); or None.
        pk2: The second factor (the first if None).
        is_log: The arrays hold $\ln T$ (or $\ln p_1$, $\ln p_2$) and are interpolated as such: more accurate for
            positive, power-law-like trispectra such as the halo model's.
    """

    a: jax.Array
    ln_k: jax.Array
    table: jax.Array = None
    pk1: jax.Array = None
    pk2: jax.Array = None
    is_log: bool = eqx.field(static=True, default=False)

    def __init__(
        self,
        *,
        a=None,
        ln_k=None,
        table=None,
        pk1=None,
        pk2=None,
        is_log=False,
        a_arr=None,
        lk_arr=None,
        tkk_arr=None,
        pk1_arr=None,
        pk2_arr=None,
        is_logt=None,
        extrap_order_lok=1,
        extrap_order_hik=1,
    ):
        r"""Build the trispectrum, with boltzemu's arguments or CCL's.

        Args:
            a: Scale factors (boltzemu's name; CCL's: `a_arr`).
            ln_k: $\ln k$ (CCL's: `lk_arr`).
            table: The full table, (n_a, n_k1, n_k2) (CCL's: `tkk_arr`, (n_a, n_k2, n_k1)).
            pk1: The first factor of a separable trispectrum (CCL's: `pk1_arr`).
            pk2: The second (CCL's: `pk2_arr`).
            is_log: Whether the arrays hold logarithms (CCL's: `is_logt`, True by default when CCL's arguments are
                used).
            a_arr: See `a`.
            lk_arr: See `ln_k`.
            tkk_arr: See `table`: CCL's layout, (n_a, n_k2, n_k1).
            pk1_arr: See `pk1`.
            pk2_arr: See `pk2`.
            is_logt: See `is_log`.
            extrap_order_lok: CCL's extrapolation below the table; boltzemu takes the nearest value.
            extrap_order_hik: The same above it.
        """
        ccl_style = a_arr is not None or lk_arr is not None
        self.a = jnp.asarray(a_arr if a is None else a, dtype=float)
        self.ln_k = jnp.asarray(lk_arr if ln_k is None else ln_k, dtype=float)
        self.table = (
            table
            if table is not None
            else (None if tkk_arr is None else jnp.swapaxes(jnp.asarray(tkk_arr, dtype=float), 1, 2))
        )
        self.pk1 = pk1_arr if pk1 is None else pk1
        self.pk2 = pk2_arr if pk2 is None else pk2
        self.is_log = bool(is_logt if is_logt is not None else (True if ccl_style else is_log))

    def get_spline_arrays(self):
        r"""CCL's: (a, $\ln k$, $\ln k$, the arrays), the arrays [T] (CCL's layout, (n_a, n_k2, n_k1)) or [$p_1$,
        $p_2$], not logarithms."""
        out = (
            [jnp.swapaxes(self.table, 1, 2)]
            if self.table is not None
            else [self.pk1, self.pk2 if self.pk2 is not None else self.pk1]
        )
        out = [jnp.exp(x) if self.is_log else x for x in out]
        return self.a, self.ln_k, self.ln_k, out

    def __call__(self, k1, k2=None, a=None):
        r"""$T$ at k1 (n_a', n1), k2 (n_a', n2) and a (n_a',): shape (n_a', n1, n2). Or CCL's call, `tk(k, a)`: at
        k (n_k,) on both sides, in CCL's layout, [k2, k1]: (n_k, n_k) for a number a, (n_a, n_k, n_k) for an array."""
        if a is None:  # CCL's tk(k, a)
            k, a_ccl = jnp.atleast_1d(jnp.asarray(k1, dtype=float)), jnp.asarray(k2, dtype=float)
            a_flat = jnp.atleast_1d(a_ccl)
            values = jnp.swapaxes(
                self(jnp.broadcast_to(k, a_flat.shape + k.shape), jnp.broadcast_to(k, a_flat.shape + k.shape), a_flat),
                -1,
                -2,
            )
            return values[0] if a_ccl.ndim == 0 else values
        a = jnp.atleast_1d(jnp.asarray(a, dtype=float))
        if self.table is None:
            first = self._factor(self.pk1, k1, a)
            second = self._factor(self.pk2 if self.pk2 is not None else self.pk1, k2, a)
            product = first[:, :, None] + second[:, None, :] if self.is_log else first[:, :, None] * second[:, None, :]
            return jnp.exp(product) if self.is_log else product
        at_a = self._in_a(self.table, a)  # (n_a', n_k, n_k)

        def one(table, x1, x2):
            (i, s), (j, t) = self._cell(x1), self._cell(x2)
            i, s, j, t = i[:, None], s[:, None], j[None, :], t[None, :]
            corner = jnp.where(s > t, table[i + 1, j], table[i, j + 1])
            return (
                (1 - jnp.maximum(s, t)) * table[i, j]
                + jnp.abs(s - t) * corner
                + jnp.minimum(s, t) * table[i + 1, j + 1]
            )

        values = jax.vmap(one)(at_a, jnp.asarray(k1), jnp.asarray(k2))
        return jnp.exp(values) if self.is_log else values

    def _cell(self, k):
        """The interval of the grid that holds each k, and the position in it from 0 to 1."""
        grid = jnp.asarray(self.ln_k)
        x = jnp.clip(jnp.log(k), grid[0], grid[-1])
        i = jnp.clip(jnp.searchsorted(grid, x, side="right") - 1, 0, len(grid) - 2)
        return i, (x - grid[i]) / (grid[i + 1] - grid[i])

    def _in_a(self, values, a):
        """values (n_a, ...) linearly interpolated in a: (n_a', ...)."""
        flat = values.reshape(len(self.a), -1)
        out = jax.vmap(lambda column: jnp.interp(a, self.a, column), in_axes=1, out_axes=1)(flat)
        return out.reshape((len(a),) + values.shape[1:])

    def _factor(self, values, k, a):
        at_a = self._in_a(values, a)  # (n_a', n_k)
        return jax.vmap(lambda row, x: jnp.interp(jnp.log(x), self.ln_k, row))(at_a, jnp.asarray(k))


# ------------------------------------------------------------------------------------------------------------
# super-sample variance

# x = k R
_DISC_LN_X = np.linspace(np.log(COVARIANCES.disc_x_min), np.log(COVARIANCES.disc_x_max), COVARIANCES.disc_n_x)
_DISC_X = np.exp(_DISC_LN_X)
_DISC_WINDOW2 = (2 * special.j1(_DISC_X) / _DISC_X) ** 2  # independent of cosmology: computed once


def _scale_factors(a_arr):
    """CCL's a_arr: the given scale factors, or CCL's sampling of P(k, a) (get_pk_spline_a) when None."""

    return jnp.atleast_1d(jnp.asarray(get_pk_spline_a() if a_arr is None else a_arr, dtype=float))


def _matter_power(cosmo, k, a, p_of_k_a):
    """The linear matter spectrum, or CCL's p_of_k_a: (n_a, n_k)."""

    own = power_function(p_of_k_a)
    a = jnp.atleast_1d(jnp.asarray(a, dtype=float))
    if own is None:
        return cosmo.linear_matter_power(k, a)
    from boltzemu.cosmology import of_scale_factors  # noqa: PLC0415

    return of_scale_factors(own, cosmo, k, a)


def sigma2_B_disc(cosmo, a_arr=None, *, fsky=1.0, p_of_k_a="delta_matter:delta_matter"):
    r"""The variance of the linear density in a disc of the survey's area, seen at distance $\chi(a)$.

    Args:
        cosmo: The cosmology.
        a_arr: Scale factors (CCL's sampling of $P(k, a)$ if None).
        fsky: Fraction of the sky the disc covers.
        p_of_k_a: The spectrum, CCL's way: the linear matter spectrum by default, or a `Pk2D` or function.

    Returns:
        $\sigma_B^2(a)$.

    Notes:
        $$
        \begin{gathered}
        \sigma_B^2 = \frac{1}{2\pi} \int k\, P_\mathrm{lin}(k, a) \left[\frac{2 J_1(kR)}{kR}\right]^2 dk, \\
        R = D_M(a) \arccos(1 - 2 f_\mathrm{sky}),
        \end{gathered}
        $$

        with $D_M$ the transverse comoving distance.
    """
    a = _scale_factors(a_arr)
    radius = distances.comoving_angular_distance(cosmo, a) * np.arccos(1 - 2 * fsky)
    k = cells.K_LIMBER
    p = _matter_power(cosmo, k, a, p_of_k_a)  # (n_a, n_K)
    ln_x = jnp.log(k)[None, :] + jnp.log(jnp.maximum(radius, 1e-30))[:, None]
    window2 = jnp.interp(ln_x, jnp.asarray(_DISC_LN_X), jnp.asarray(_DISC_WINDOW2), left=1.0, right=0.0)
    return jnp.trapezoid(k**2 * p * window2, jnp.log(k), axis=1) / (2 * np.pi)


def sigma2_B_from_mask(cosmo, a_arr=None, *, mask_wl=None, p_of_k_a="delta_matter:delta_matter"):
    r"""The variance of the projected linear density over a survey footprint, from the power spectrum of its mask.

    Args:
        cosmo: The cosmology.
        a_arr: Scale factors (CCL's sampling of $P(k, a)$ if None).
        p_of_k_a: The spectrum, as `sigma2_B_disc`.
        mask_wl: The mask's angular power spectrum at every integer $\ell$ from zero, normalised as
            $\sum_m W_{\ell m} W^*_{\ell m}$ (Lacasa & Grain 2019; eq. E.10 of arXiv:2007.01844).

    Returns:
        $\sigma_B^2(a)$.

    Notes:
        $$
        \sigma_B^2(a) = \sum_\ell \frac{w_\ell}{\chi^2}\, P_\mathrm{lin}\left(\frac{\ell + 1/2}{\chi}, a\right).
        $$

        At $a = 1$ ($\chi = 0$) it does not depend on the footprint, and the disc's value is used, as in CCL.
    """
    if mask_wl is None:
        raise ValueError("sigma2_B_from_mask needs mask_wl, the mask's angular power spectrum")
    a = _scale_factors(a_arr)
    mask_wl = jnp.asarray(mask_wl, dtype=float)
    ell = jnp.arange(mask_wl.size, dtype=float)
    today = 1 - a < 1e-6
    chi = jnp.where(today, 1.0, distances.comoving_angular_distance(cosmo, a))  # 1: any value, unused
    power = jax.vmap(lambda chi_i, a_i: _matter_power(cosmo, (ell + 0.5) / chi_i, a_i, p_of_k_a)[0])(chi, a)
    projected = jnp.sum(power * mask_wl, axis=1) / chi**2
    return jnp.where(today, sigma2_B_disc(cosmo, a, p_of_k_a=p_of_k_a), projected)


# ------------------------------------------------------------------------------------------------------------
# connected and super-sample covariances


def _kernels(cosmo, tracer, ell, grid):
    """K(ell, chi): every term of the tracer, with its ell prefactor; shape (n_ell, n_z)."""
    total = 0.0
    for kind, kernel, prefactor, _ in cells.tracer_terms(tracer, grid, cosmo):
        total = total + prefactor(ell)[:, None] * cells.effective_kernel(kind, kernel, ell, grid)
    return total


def _projected(cosmo, tracers, ell, ell2, chi_power, weight_of_a, t_of_kk_a):
    tracer1, tracer2, tracer3, tracer4 = tracers
    ell = jnp.atleast_1d(jnp.asarray(ell, dtype=float))
    ell2 = ell if ell2 is None else jnp.atleast_1d(jnp.asarray(ell2, dtype=float))
    z = cells.grid_redshifts(list(tracers), nearby=True)  # the 1-halo term at low ell: z < 0.01
    grid = cells.limber_grid(cosmo, z)
    a = 1 / (1 + grid.z)
    k1 = (ell[None, :] + 0.5) / grid.distance[:, None]  # (n_z, n_ell)
    k2 = (ell2[None, :] + 0.5) / grid.distance[:, None]
    first = (_kernels(cosmo, tracer1, ell, grid) * _kernels(cosmo, tracer2, ell, grid)).T  # (n_z, n_ell)
    second = (_kernels(cosmo, tracer3, ell2, grid) * _kernels(cosmo, tracer4, ell2, grid)).T
    trispectrum = t_of_kk_a(k1, k2, a)  # (n_z, n_ell, n_ell2)
    integrand = (
        first[:, :, None]
        * second[:, None, :]
        * trispectrum
        * (weight_of_a(a) / (grid.hubble * grid.distance**chi_power))[:, None, None]
    )
    return jnp.trapezoid(integrand, grid.z, axis=0).T  # (n_ell2, n_ell)


def angular_cl_cov_cNG(
    cosmo,
    tracer1,
    tracer2,
    *,
    ell,
    t_of_kk_a,
    tracer3=None,
    tracer4=None,
    ell2=None,
    fsky=1.0,
    integration_method="qag_quad",
):
    r"""The connected non-Gaussian covariance of $C_\ell^{12}$ and $C_{\ell'}^{34}$ (module docstring).

    `integration_method` is CCL's choice of quadrature; boltzemu integrates on its own grid, so it has no effect.

    Args:
        cosmo: The cosmology.
        tracer1: First tracer of the first spectrum.
        tracer2: Second tracer of the first spectrum.
        ell: Multipoles of the first spectrum.
        t_of_kk_a: The trispectrum, a `Tk3D` or a function (k1, k2, a).
        tracer3: First tracer of the second spectrum (tracer1 if None).
        tracer4: Second tracer of the second spectrum (tracer2 if None).
        ell2: Multipoles of the second spectrum (ell if None).
        fsky: Fraction of the sky observed.

    Returns:
        The covariance, (n_ell2, n_ell).
    """
    tracers = (tracer1, tracer2, tracer1 if tracer3 is None else tracer3, tracer2 if tracer4 is None else tracer4)

    def survey_area(a):
        return jnp.ones_like(a) / (4 * np.pi * fsky)

    return _projected(cosmo, tracers, ell, ell2, 6, survey_area, t_of_kk_a)


def angular_cl_cov_SSC(
    cosmo,
    tracer1,
    tracer2,
    *,
    ell,
    t_of_kk_a,
    tracer3=None,
    tracer4=None,
    ell2=None,
    sigma2_B=None,
    fsky=1.0,
    integration_method="qag_quad",
):
    r"""The super-sample covariance of $C_\ell^{12}$ and $C_{\ell'}^{34}$ (module docstring).

    `integration_method` is CCL's choice of quadrature; no effect, as in `angular_cl_cov_cNG`.

    Args:
        cosmo: The cosmology.
        tracer1: First tracer of the first spectrum.
        tracer2: Second tracer of the first spectrum.
        ell: Multipoles of the first spectrum.
        t_of_kk_a: The response, a `Tk3D` (`halos.halomod_Tk3D_SSC`) or a function (k1, k2, a).
        tracer3: First tracer of the second spectrum (tracer1 if None).
        tracer4: Second tracer of the second spectrum (tracer2 if None).
        ell2: Multipoles of the second spectrum (ell if None).
        sigma2_B: A pair $(a, \sigma_B^2(a))$ in place of the disc of area `fsky`.
        fsky: Fraction of the sky observed.

    Returns:
        The covariance, (n_ell2, n_ell).
    """
    tracers = (tracer1, tracer2, tracer1 if tracer3 is None else tracer3, tracer2 if tracer4 is None else tracer4)

    def variance(a):
        if sigma2_B is None:
            return sigma2_B_disc(cosmo, a, fsky=fsky)
        a_table, values = (jnp.asarray(v, dtype=float) for v in sigma2_B)
        return jnp.interp(a, a_table, values)

    return _projected(cosmo, tracers, ell, ell2, 4, variance, t_of_kk_a)
