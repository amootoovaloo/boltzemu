r"""The halo-model power spectrum, trispectrum and super-sample response, their `Tk3D` tables and `HaloModelPk2D`
(see the `halos` package docstring).
"""

import dataclasses
import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu import compiled
from boltzemu.constants import COVARIANCES
from boltzemu.jaxccl import covariances
from boltzemu.jaxccl.pk2d import Pk2D

# ------------------------------------------------------------------------------------------------------------
# power spectrum, trispectrum and super-sample response


class _Spectrum(eqx.Module):
    """The 2-halo spectrum as a function of (cosmo, k, a): the linear one (given None), the nonlinear one
    ("nonlinear"), or a spectrum of one's own, `(k, a, cosmo) -> P` (a `Pk2D` or a function). A module rather than a
    closure, so that the compiled functions that take it are found again (`_each_a`)."""

    given: object = None

    def __call__(self, cosmo, k, a):
        if self.given is None:
            return cosmo.linear_matter_power(k, a)
        if isinstance(self.given, str):
            return cosmo.nonlin_matter_power(k, a)
        return self.given(k, a, cosmo)


def _spectrum(p_of_k_a):
    """The 2-halo spectrum (`_Spectrum`): linear by default (None or CCL's "linear"), CCL's "nonlinear", or a
    spectrum of one's own."""
    if p_of_k_a is None or (isinstance(p_of_k_a, str) and p_of_k_a == "linear"):
        return _Spectrum()
    if isinstance(p_of_k_a, str):
        if p_of_k_a not in ("nonlinear", "delta_matter:delta_matter"):
            raise ValueError(f"p_of_k_a must be 'linear', 'nonlinear', a Pk2D or a function; got {p_of_k_a!r}")
        return _Spectrum("nonlinear")
    return _Spectrum(p_of_k_a)


def ccl_shape(k_axes):
    """CCL's shapes for a function of (cosmo, hmc, k, a, ...): the k axes (k_axes of them, last) dropped when k is a
    number."""

    def wrap(function):
        @functools.wraps(function)
        def shaped(cosmo, hmc, k, a, *args, **kwargs):
            values = function(cosmo, hmc, k, a, *args, **kwargs)
            return values[(Ellipsis,) + (0,) * k_axes] if np.ndim(k) == 0 else values

        return shaped

    return wrap


@dataclasses.dataclass(frozen=True)
class _Ref:
    """The place of an object in the pool of `_each_a`."""

    index: int


def _share(tree, pool, seen):
    """tree with each object (anything but containers, None and Python numbers and strings) replaced by its _Ref
    in pool, the same object by the same _Ref."""
    if isinstance(tree, (tuple, list)):
        return type(tree)(_share(x, pool, seen) for x in tree)
    if tree is None or isinstance(tree, (bool, int, float, str)):
        return tree
    if id(tree) not in seen:
        seen[id(tree)] = len(pool)
        pool.append(tree)
    return _Ref(seen[id(tree)])


def _unshare(tree, pool):
    if isinstance(tree, (tuple, list)):
        return type(tree)(_unshare(x, pool) for x in tree)
    return pool[tree.index] if isinstance(tree, _Ref) else tree


@eqx.filter_jit
def _mapped(kernel, a, layout, pool):
    operands = _unshare(layout, pool)
    if a.ndim == 0:
        return kernel(a, *operands)
    return jax.lax.map(lambda value: kernel(value, *operands), a)


def _each_a(kernel, a, *operands):
    """kernel(a, *operands) for a number a, or for each a of an array (stacked along a first axis), run as a loop
    (jax.lax.map), which keeps the memory of one scale factor at a time.

    kernel is a function of the module (not a closure) and the operands are passed to it: their arrays and Python
    floats are traced and the rest compared by value (`boltzemu.compiled`), so that a second call, with a new
    cosmology or new profiles of the same kinds, reuses the compiled function. An object given twice is the same
    object inside (the halo integrals are shared by identity, `pk_4pt._HaloIntegrals`).
    """
    pool = []
    layout = _share(operands, pool, {})
    return _mapped(kernel, jnp.asarray(a, dtype=float), layout, compiled.traced_floats(tuple(pool)))


@ccl_shape(1)
def halomod_mean_profile_1pt(cosmo, hmc, k, a, prof):
    r"""The mean of the field: $\int n(M)\, u(k|M)\, d\log_{10} M$ over the profile's normalisation.

    At $k \to 0$, for example, the mean electron pressure. Shape (n_a, n_k), or (n_k,) for a number `a`.
    """
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    return _each_a(_mean_1pt, a, cosmo, hmc, k, prof)


def _mean_1pt(a, cosmo, hmc, k, prof):
    return hmc.I_0_1(cosmo, k, a, prof) / prof.get_normalization(cosmo, a, hmc)


@ccl_shape(1)
def halomod_bias_1pt(cosmo, hmc, k, a, prof):
    r"""$\int n(M)\, b(M)\, u(k|M)\, d\log_{10} M$ over the profile's normalisation.

    At $k \to 0$ the linear bias of a galaxy sample (`HaloProfileHOD`), and one for matter. Shape (n_a, n_k), or
    (n_k,) for a number `a`.
    """
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    return _each_a(_bias_1pt, a, cosmo, hmc, k, prof)


def _bias_1pt(a, cosmo, hmc, k, prof):
    return hmc.I_1_1(cosmo, k, a, prof) / prof.get_normalization(cosmo, a, hmc)


@ccl_shape(1)
def halomod_power_spectrum(
    cosmo,
    hmc,
    k,
    a,
    prof,
    *,
    prof2=None,
    prof_2pt=None,
    p_of_k_a=None,
    get_1h=True,
    get_2h=True,
    smooth_transition=None,
    suppress_1h=None,
    extrap_pk=False,
):
    r"""The halo-model power spectrum.

    Args:
        cosmo: The cosmology.
        hmc: The `HMCalculator`.
        k: Wavenumbers, $\mathrm{Mpc}^{-1}$.
        a: Scale factors.
        prof: The first profile.
        prof2: The second (prof if None).
        prof_2pt: The one-halo two-point profile (`Profile2pt`, `Profile2ptHOD`).
        p_of_k_a: The linear spectrum of the two-halo term, in place of the cosmology's.
        get_1h: Include the one-halo term.
        get_2h: Include the two-halo term.
        smooth_transition: CCL's $\alpha(a)$, a function of the scale factor, or None.
        suppress_1h: CCL's $k_*(a)$, a function of the scale factor, or None.
        extrap_pk: CCL's choice to extrapolate `p_of_k_a` beyond its wavenumbers; no effect, boltzemu's spectra hold
            at every k.

    Returns:
        $P(k, a)$ in $\mathrm{Mpc}^3$, shape (n_a, n_k), or (n_k,) for a number `a`.

    Notes:
        $$
        P(k) = \frac{I_{1,1}^{(1)}(k)\, I_{1,1}^{(2)}(k)\, P_\mathrm{lin}(k) + I_{0,2}(k)}{\rho_1 \rho_2},
        $$

        with $\rho_i$ the normalisations of the profiles. With CCL's options,

        $$
        \begin{gathered}
        P = \left(P_{2h}^\alpha + P_{1h}^\alpha\right)^{1/\alpha}, \\
        P_{1h} \to P_{1h}\, \frac{(k/k_*)^4}{1 + (k/k_*)^4}.
        \end{gathered}
        $$
    """
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    prof2 = prof if prof2 is None else prof2
    spectrum = _spectrum(p_of_k_a)
    return _each_a(
        _power, a, cosmo, hmc, k, prof, prof2, prof_2pt, spectrum, get_1h, get_2h, smooth_transition, suppress_1h
    )


def _power(a, cosmo, hmc, k, prof, prof2, prof_2pt, spectrum, get_1h, get_2h, smooth_transition, suppress_1h):
    norm = prof.get_normalization(cosmo, a, hmc) * prof2.get_normalization(cosmo, a, hmc)
    two_halo = 0.0
    if get_2h:
        i11 = hmc.I_1_1(cosmo, k, a, prof)
        i11_2 = i11 if prof2 is prof else hmc.I_1_1(cosmo, k, a, prof2)
        two_halo = spectrum(cosmo, k, a) * i11 * i11_2
    one_halo = 0.0
    if get_1h:
        one_halo = hmc.I_0_2(cosmo, k, a, prof, prof2, prof_2pt)
        if suppress_1h is not None:
            k_star = suppress_1h(a)
            one_halo = one_halo * (k / k_star) ** 4 / (1 + (k / k_star) ** 4)
    if smooth_transition is None:
        return (one_halo + two_halo) / norm
    alpha = smooth_transition(a)
    return (one_halo**alpha + two_halo**alpha) ** (1 / alpha) / norm


@ccl_shape(2)
def halomod_trispectrum_1h(
    cosmo, hmc, k, a, prof, *, prof2=None, prof3=None, prof4=None, prof12_2pt=None, prof34_2pt=None
):
    r"""The one-halo trispectrum, $T(k_1, k_2) = I_{0,22}(k_1, k_2) / \rho_1 \rho_2 \rho_3 \rho_4$: shape (n_a, n_k,
    n_k)."""
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    prof2 = prof if prof2 is None else prof2
    prof3 = prof if prof3 is None else prof3
    prof4 = prof2 if prof4 is None else prof4
    return _each_a(_trispectrum_1h, a, cosmo, hmc, k, prof, prof2, prof3, prof4, prof12_2pt, prof34_2pt)


def _trispectrum_1h(a, cosmo, hmc, k, prof, prof2, prof3, prof4, prof12_2pt, prof34_2pt):
    norm = 1.0
    for p in (prof, prof2, prof3, prof4):
        norm = norm * p.get_normalization(cosmo, a, hmc)
    return hmc.I_0_22(cosmo, k, a, prof, prof2, prof3, prof4, prof12_2pt, prof34_2pt) / norm


@ccl_shape(1)
def halomod_ssc_response(cosmo, hmc, k, a, prof, *, prof2=None, prof_2pt=None, p_of_k_a=None):
    r"""The super-sample response of the halo-model spectrum, $dP/d\delta_b$: shape (n_a, n_k).

    Notes:
        $$
        \frac{dP}{d\delta_b} = \frac{1}{\rho_1 \rho_2}\left[\left(\frac{47}{21} - \frac{1}{3}
        \frac{d\ln P}{d\ln k}\right) I_{1,1}^{(1)} I_{1,1}^{(2)} P_\mathrm{lin} + I_{1,2}\right].
        $$

        For number-count profiles (the HOD), CCL's counterterm $-(b_1 + b_2) P$, with $b$ the profile's large-scale
        bias $I_{1,1}/n$, accounts for the response of the mean number density.
    """
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    prof2 = prof if prof2 is None else prof2
    spectrum = _spectrum(p_of_k_a)
    return _each_a(_ssc_response, a, cosmo, hmc, k, prof, prof2, prof_2pt, spectrum)


def _ssc_response(a, cosmo, hmc, k, prof, prof2, prof_2pt, spectrum):
    norm = prof.get_normalization(cosmo, a, hmc) * prof2.get_normalization(cosmo, a, hmc)
    i11 = hmc.I_1_1(cosmo, k, a, prof)
    i11_2 = i11 if prof2 is prof else hmc.I_1_1(cosmo, k, a, prof2)
    ln_k = jnp.log(k)
    ln_p, slope = jax.jvp(lambda x: jnp.log(spectrum(cosmo, jnp.exp(x), a)), (ln_k,), (jnp.ones_like(ln_k),))
    p = jnp.exp(ln_p)
    response = ((47 / 21 - slope / 3) * i11 * i11_2 * p + hmc.I_1_2(cosmo, k, a, prof, prof2, prof_2pt)) / norm
    if prof.is_number_counts or prof2.is_number_counts:
        n1, n2 = prof.get_normalization(cosmo, a, hmc), prof2.get_normalization(cosmo, a, hmc)
        b1 = i11 / n1 if prof.is_number_counts else 0.0
        b2 = i11_2 / n2 if prof2.is_number_counts else 0.0
        spectrum_12 = (p * i11 * i11_2 + hmc.I_0_2(cosmo, k, a, prof, prof2, prof_2pt)) / (n1 * n2)
        response = response - (b1 + b2) * spectrum_12
    return response


def _tk3d_grids(lk_arr, a_arr):
    """Default grids of the Tk3D tables (COVARIANCES.tk3d_*: 64 scale factors 0.1 <= a <= 1, 160 wavenumbers
    1e-4 <= k <= 1e2 1/Mpc; covariances within 0.5% of CCL's with finer grids)."""
    a = (
        np.linspace(COVARIANCES.tk3d_a_min, 1.0, COVARIANCES.tk3d_n_a)
        if a_arr is None
        else np.sort(np.asarray(a_arr, dtype=float))
    )
    if lk_arr is None:
        return a, np.log(
            np.logspace(np.log10(COVARIANCES.tk3d_k_min), np.log10(COVARIANCES.tk3d_k_max), COVARIANCES.tk3d_n_k)
        )
    return a, np.asarray(lk_arr, dtype=float)


def halomod_Tk3D_1h(
    cosmo,
    hmc,
    prof,
    *,
    prof2=None,
    prof3=None,
    prof4=None,
    prof12_2pt=None,
    prof34_2pt=None,
    lk_arr=None,
    a_arr=None,
    extrap_order_lok=1,
    extrap_order_hik=1,
    use_log=None,
):
    r"""The one-halo trispectrum as a `Tk3D` (for `angular_cl_cov_cNG`).

    Interpolated in $\ln T$ by default (`use_log=None`; the one-halo trispectrum is positive), or as `use_log` says.
    The table takes the nearest value beyond its wavenumbers, whatever `extrap_order_lok` and `extrap_order_hik`.
    """
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    table = halomod_trispectrum_1h(
        cosmo,
        hmc,
        np.exp(ln_k),
        a,
        prof,
        prof2=prof2,
        prof3=prof3,
        prof4=prof4,
        prof12_2pt=prof12_2pt,
        prof34_2pt=prof34_2pt,
    )
    use_log = True if use_log is None else bool(use_log)
    table = jnp.swapaxes(table, 1, 2)
    return covariances.Tk3D(
        a=jnp.asarray(a), ln_k=jnp.asarray(ln_k), table=jnp.log(table) if use_log else table, is_log=use_log
    )


def halomod_Tk3D_SSC(
    cosmo,
    hmc,
    prof,
    *,
    prof2=None,
    prof3=None,
    prof4=None,
    prof12_2pt=None,
    prof34_2pt=None,
    p_of_k_a=None,
    lk_arr=None,
    a_arr=None,
    extrap_order_lok=1,
    extrap_order_hik=1,
    use_log=None,
    extrap_pk=False,
):
    r"""The product of super-sample responses, $\frac{dP_{12}}{d\delta_b} \frac{dP_{34}}{d\delta_b}$, as a factorised
    `Tk3D`.

    For `angular_cl_cov_SSC`. Interpolated in $\ln(dP/d\delta_b)$ for matter profiles, whose response is positive;
    linearly when a profile counts galaxies (with the counterterm the response changes sign). That is the default,
    `use_log=None`; True or False chooses. The table takes the nearest value beyond its wavenumbers, whatever
    `extrap_order_lok` and `extrap_order_hik`; `extrap_pk` has no effect (boltzemu's spectra hold at every k).
    """
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    k = np.exp(ln_k)
    response12 = halomod_ssc_response(cosmo, hmc, k, a, prof, prof2=prof2, prof_2pt=prof12_2pt, p_of_k_a=p_of_k_a)
    prof3 = prof if prof3 is None else prof3
    prof4 = (prof2 if prof2 is not None else prof3) if prof4 is None else prof4
    same = prof3 is prof and prof4 is (prof if prof2 is None else prof2)
    two34 = prof12_2pt if prof34_2pt is None else prof34_2pt
    response34 = (
        response12
        if same and prof34_2pt is None
        else halomod_ssc_response(cosmo, hmc, k, a, prof3, prof2=prof4, prof_2pt=two34, p_of_k_a=p_of_k_a)
    )
    counts = any(p is not None and p.is_number_counts for p in (prof, prof2, prof3, prof4))
    if counts if use_log is None else not use_log:
        return covariances.Tk3D(a=jnp.asarray(a), ln_k=jnp.asarray(ln_k), pk1=response12, pk2=response34)
    return covariances.Tk3D(
        a=jnp.asarray(a), ln_k=jnp.asarray(ln_k), pk1=jnp.log(response12), pk2=jnp.log(response34), is_log=True
    )


class HaloModelPk2D(Pk2D):
    r"""A halo-model $P(k, a)$: a `Pk2D` for `angular_cl(..., p_of_k_a=)` and CCL's `pk(k, a)`.

    A positive spectrum is interpolated in $\ln P$, which suits spectra spanning many decades, and continues as a
    power law beyond the table (orders 1, 1). One that changes sign (the shear of satellites) is interpolated in $P$
    itself with CCL's orders (1, 2), as CCL's `halomod_Pk2D` does. Which applies is decided when the spectrum is
    evaluated, so that the table may come from inside `jit` or `grad`.

    Attributes:
        direct: The same table as a `Pk2D` of $P$ itself, used if $P$ changes sign.
        positive: Whether $P > 0$ everywhere on the table.
    """

    direct: Pk2D
    positive: jax.Array

    def __init__(self, *, a_arr, lk_arr, pk_arr, extrap_order_lok=1, extrap_order_hik=1, direct_orders=(1, 2)):
        r"""Build the table from $P$ (not $\ln P$), (n_a, n_k), with the orders of the logarithmic one and those of
        the table of $P$ (`direct_orders`)."""
        p = jnp.asarray(pk_arr, dtype=float)
        super().__init__(
            a_arr=a_arr,
            lk_arr=lk_arr,
            pk_arr=jnp.log(jnp.abs(p)),
            is_logp=True,
            extrap_order_lok=extrap_order_lok,
            extrap_order_hik=extrap_order_hik,
        )
        self.direct = Pk2D(
            a_arr=a_arr,
            lk_arr=lk_arr,
            pk_arr=p,
            is_logp=False,
            extrap_order_lok=direct_orders[0],
            extrap_order_hik=direct_orders[1],
        )
        self.positive = jnp.all(p > 0)

    def _power(self, ln_k, a, cosmo):
        return jnp.where(self.positive, super()._power(ln_k, a, cosmo), self.direct._power(ln_k, a, cosmo))

    def get_spline_arrays(self):
        r"""CCL's: (a, $\ln k$, $P$), $P$ with its sign (the logarithmic table holds $\ln|P|$)."""
        return self.direct.get_spline_arrays()


def halomod_Pk2D(
    cosmo,
    hmc,
    prof,
    *,
    prof2=None,
    prof_2pt=None,
    p_of_k_a=None,
    get_1h=True,
    get_2h=True,
    lk_arr=None,
    a_arr=None,
    smooth_transition=None,
    suppress_1h=None,
    extrap_order_lok=1,
    extrap_order_hik=2,
    extrap_pk=False,
):
    r"""The halo-model $P(k, a)$ of `halomod_power_spectrum` as a `HaloModelPk2D` (CCL's `halomod_Pk2D`).

    On the grids of the `Tk3D` tables unless given. `extrap_order_lok` and `extrap_order_hik` are the orders of a
    spectrum that changes sign, interpolated in $P$ as CCL's; a positive one continues as a power law. `extrap_pk` has
    no effect.
    """
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    p = halomod_power_spectrum(
        cosmo,
        hmc,
        np.exp(ln_k),
        a,
        prof,
        prof2=prof2,
        prof_2pt=prof_2pt,
        p_of_k_a=p_of_k_a,
        get_1h=get_1h,
        get_2h=get_2h,
        smooth_transition=smooth_transition,
        suppress_1h=suppress_1h,
    )
    return HaloModelPk2D(a_arr=a, lk_arr=ln_k, pk_arr=p, direct_orders=(extrap_order_lok, extrap_order_hik))
