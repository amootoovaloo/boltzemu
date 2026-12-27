r"""The halo-model trispectrum of two, three and four halos (the one-halo term is in `pk`), for the connected
non-Gaussian covariance, and the super-sample response with linear bias. See the `halos` package docstring.

The trispectrum $T(\mathbf{k}_1, -\mathbf{k}_1, \mathbf{k}_2, -\mathbf{k}_2)$ is averaged over the angle between
$\mathbf{k}_1$ and $\mathbf{k}_2$, for profiles 1 and 2 at $k_1$ and 3 and 4 at $k_2$ (Takada & Hu 2013; CCL's
`halomod_trispectrum_*`). With $J_{ab} = \int n\, b\, u_a u_b\, dM$ over one halo, $I_a = \int n\, b\, u_a\, dM$,
$P$ the linear spectrum, $\langle\,\rangle$ the average over the angle and $k = |\mathbf{k}_1 + \mathbf{k}_2|$:

$$
T_{2h} = \langle P(k)\rangle (J_{13} J_{24} + J_{14} J_{23}) + P(k_1) (I_1 J_{234} + I_2 J_{134})
+ P(k_2) (I_3 J_{124} + I_4 J_{123}),
$$

$$
T_{3h} = \langle B(k_1, k_2, k)\rangle (I_1 I_3 J_{24} + I_1 I_4 J_{23} + I_2 I_3 J_{14} + I_2 I_4 J_{13}),
$$

$$
T_{4h} = \langle T_\mathrm{PT}(\mathbf{k}_1, -\mathbf{k}_1, \mathbf{k}_2, -\mathbf{k}_2)\rangle\, I_1 I_2 I_3 I_4,
$$

divided by the normalisations of the profiles, with $B$ and $T_\mathrm{PT}$ those of tree-level perturbation theory.
Shapes are (n_a, n_k2, n_k1), as in CCL; the `Tk3D` tables are indexed [a, k1, k2].

When $\mathbf{k}_1$ and $\mathbf{k}_2$ nearly cancel, $k$ is small and $P(k)$ can be far above $P(k_1)$: the average
is taken over the angle $\phi$ between $\mathbf{k}_1$ and $-\mathbf{k}_2$, with nodes uniform in $\ln\phi$ for small
angles.

Two of CCL's branches (v3.3.6) are not reproduced: in the $P(k_2)$ terms it uses profile 3 for $I_4$ when the four
profiles differ, and exchanges $k_1$ and $k_2$ in $I_4$ when profiles 3 and 4 are equal but differ from 1 and 2.
"""

import jax
import jax.numpy as jnp
import numpy as np

from boltzemu import compiled, shapes
from boltzemu.constants import PERTURBATION, TRISPECTRUM
from boltzemu.jaxccl import covariances
from boltzemu.jaxccl.halos.pk import _spectrum, _tk3d_grids
from boltzemu.jaxccl.halos.profiles import Profile2pt

# ------------------------------------------------------------------------------------------------------------
# averages over the angle


def _angles():
    """Angles phi between k1 and -k2 and their weights in the average int dphi / pi."""
    x, w = np.polynomial.legendre.leggauss(TRISPECTRUM.n_small)
    low, high = np.log(TRISPECTRUM.angle_min), np.log(TRISPECTRUM.angle_split)
    small = np.exp(low + 0.5 * (x + 1) * (high - low))
    y, v = np.polynomial.legendre.leggauss(TRISPECTRUM.n_large)
    width = np.pi - TRISPECTRUM.angle_split
    phi = np.concatenate([[0.5 * TRISPECTRUM.angle_min], small, TRISPECTRUM.angle_split + 0.5 * (y + 1) * width])
    return phi, np.concatenate([[TRISPECTRUM.angle_min], 0.5 * w * (high - low) * small, 0.5 * v * width]) / np.pi


_PHI, _WEIGHT = _angles()
_LN_K = np.linspace(np.log(PERTURBATION.k_min / 100), np.log(PERTURBATION.k_max), TRISPECTRUM.n_k)


class _Triangles:
    """The sum k = |k1 + k2| for every pair of k and every angle, (n_k2, n_k1, n_angles), and its F2 kernels."""

    def __init__(self, k):
        k1, k2 = k[None, :, None], k[:, None, None]
        half = 2 * jnp.sin(0.5 * _PHI) ** 2  # 1 - cos(phi)
        self.k = jnp.sqrt((k1 - k2) ** 2 + 2 * k1 * k2 * half)

        def f2(one, two):
            """F2 of -one and the sum: (one . sum) = one^2 - one two cos(phi)."""
            along = one * ((one - two) + two * half) / self.k**2  # one . sum / sum^2
            across = 1 + two / one * (half - 1)  # one . sum / one^2
            return 5 / 7 - 0.5 * (across + along) + 2 / 7 * along * across

        self.f2_1, self.f2_2 = f2(k1, k2), f2(k2, k1)

    def spectrum(self, p_table):
        """P at the sums, from ln P on _LN_K."""
        return _spectrum_at(jnp.log(self.k), p_table)


def _spectrum_at(ln_k, p_table):
    """P from ln P on _LN_K: cubic, because linear interpolation's kinks are amplified by (k2 / k1)^2 in the
    trispectrum of four halos."""
    x = (ln_k - _LN_K[0]) / (_LN_K[1] - _LN_K[0])
    i = jnp.clip(jnp.floor(x).astype(int), 1, len(_LN_K) - 3)
    t = x - i
    y0, y1, y2, y3 = (p_table[i + n] for n in (-1, 0, 1, 2))
    return jnp.exp(y1 + 0.5 * t * (y2 - y0 + t * (2 * y0 - 5 * y1 + 4 * y2 - y3 + t * (3 * (y1 - y2) + y3 - y0))))


def _average(values):
    return jnp.sum(values * _WEIGHT, axis=-1)


def _t1113_t1122(k, p, p_sum, triangles):
    """The part of the angle-averaged tree-level trispectrum T(k1, -k1, k2, -k2) proportional to P(k1)^2: from F3,
    12 <F3(k1, -k1, k2)> P(k2), and from F2, 8 <P(k) F2(-k1, k)^2>. Shape (n_k2, n_k1).

    With r = k2 / k1, each grows as r^2 for r >> 1 and the sum does not: the averages of the kernels are taken in
    closed form and added first, which leaves the average of P(k) - P(k2) to the quadrature."""
    r2 = (k[:, None] / k[None, :]) ** 2
    p2 = p[:, None]
    squeezed = r2 > TRISPECTRUM.squeezed**2
    safe = jnp.where(squeezed, r2, 2.0)
    f3 = jnp.where(r2 < 1, 2 * r2 * (r2 - 9) / 21, -r2 + 4 / 7 - 1 / (3 * r2))
    kernels = jnp.where(squeezed, 152 / 49 + 1 / (safe - 1) - 1 / (3 * safe), f3)
    spectrum = p_sum - jnp.where(squeezed, p2, 0.0)[..., None]
    return p2 * kernels + 8 * _average(spectrum * triangles.f2_1**2)


# ------------------------------------------------------------------------------------------------------------
# trispectra


def _four(prof, prof2, prof3, prof4):
    prof2 = prof if prof2 is None else prof2
    return prof, prof2, prof if prof3 is None else prof3, prof2 if prof4 is None else prof4


class _HaloIntegrals:
    """The integrals over mass at one scale factor. Everything that the terms share (the mass function, each
    profile's transform, each integral) is computed once, which matters for the compilation time.

    I(p) = int n b u_p dM, shape (n_k,); J(p, q) = int n b u_p(k1) u_q(k2) dM, shape (n_k2, n_k1), where p and q are
    profiles, or pairs of profiles at the same wavenumber as given by pair()."""

    def __init__(self, cosmo, hmc, k, a):
        self.cosmo, self.hmc, self.k, self.a = cosmo, hmc, k, a
        mf, mf0, bf, mbf0 = hmc.ingredients(cosmo, a)
        self.number = (hmc._weights() * mf).at[0].add(mf0)
        self.biased = (hmc._weights() * mf * bf).at[0].add(mbf0)
        self.known = {}

    def _once(self, key, value):
        if key not in self.known:
            self.known[key] = value()
        return self.known[key]

    def transform(self, prof):
        """u(k|M), shape (n_k, n_M)."""
        if isinstance(prof, tuple):
            one, two, prof_2pt = prof
            if prof_2pt is None and one is not two:
                return self._once(tuple(map(id, prof)), lambda: self.transform(one) * self.transform(two))
            return self._once(
                tuple(map(id, prof)), lambda: self.hmc._product(self.cosmo, self.k, self.a, one, two, prof_2pt)
            )
        return self._once(id(prof), lambda: prof.fourier(self.cosmo, self.k, self.hmc.mass, self.a).T)

    def I(self, prof):  # noqa: E743
        return self._once(("I", id(prof)), lambda: self.transform(prof) @ self.biased)

    def J(self, one, two):
        key = ("J", *(tuple(map(id, p)) if isinstance(p, tuple) else id(p) for p in (one, two)))
        return self._once(key, lambda: (self.transform(two) * self.biased) @ self.transform(one).T)

    def norm(self, profiles):
        total = 1.0
        for p in profiles:
            total = total * self._once(("norm", id(p)), lambda: p.get_normalization(self.cosmo, self.a, self.hmc))
        return total


def _across(halo, profiles, correlations):
    """J_ab(k1, k2) for a in (1, 2) at k1 and b in (3, 4) at k2: (J_13, J_14, J_23, J_24)."""
    one, two, three, four = profiles
    pairs = ((one, three), (one, four), (two, three), (two, four))
    return [halo.J(*pair) * (1 + (0.0 if c is None else c.r_corr)) for pair, c in zip(pairs, correlations)]


def _correlations(prof13_2pt, prof14_2pt, prof24_2pt, prof32_2pt):
    """The two-point profiles of (13, 14, 23, 24). The two profiles are at different k, where every two-point profile
    of CCL's (`Profile2ptHOD`, `Profile2ptCIB`) is the product (1 + r_corr) u_a(k1) u_b(k2), as CCL's diag=False."""
    given = (prof13_2pt, prof14_2pt, prof32_2pt, prof24_2pt)
    given = tuple(prof13_2pt if p is None else p for p in given)
    for p in given:
        if p is not None and not isinstance(p, Profile2pt):
            raise TypeError("the two-point profiles must be Profile2pt objects")
    return given


def _evaluate(terms, cosmo, hmc, k, a, profiles, p_of_k_a):
    """The sum of the terms over the norm at each scale factor. Each term is (function, operands), the function
    called as function(halo integrals, P, P at the sums, triangles, *operands): functions of the module and their
    operands rather than closures, so that `compiled.each_a` finds the compiled sum again."""
    k = jnp.atleast_1d(jnp.asarray(k, dtype=float))
    return compiled.each_a(_terms_at, a, cosmo, hmc, k, profiles, _spectrum(p_of_k_a), terms)


def _terms_at(a, cosmo, hmc, k, profiles, linear, terms):
    halo, triangles = _HaloIntegrals(cosmo, hmc, k, a), _Triangles(k)
    ln_p = jnp.log(linear(cosmo, jnp.exp(jnp.asarray(_LN_K)), a))
    p, p_sum = _spectrum_at(jnp.log(k), ln_p), triangles.spectrum(ln_p)
    return sum(term(halo, p, p_sum, triangles, *operands) for term, operands in terms) / halo.norm(profiles)


def _one_halo(halo, p, p_sum, triangles, profiles, prof12_2pt, prof34_2pt):
    one, two, three, four = profiles
    return (halo.transform((three, four, prof34_2pt)) * halo.number) @ halo.transform((one, two, prof12_2pt)).T


def _term_1h(profiles, prof12_2pt, prof34_2pt):
    return _one_halo, (profiles, prof12_2pt, prof34_2pt)


def _two_halo_22(halo, p, p_sum, triangles, profiles, correlations):
    j13, j14, j23, j24 = _across(halo, profiles, correlations)
    return _average(p_sum) * (j13 * j24 + j14 * j23)


def _term_2h_22(profiles, correlations):
    return _two_halo_22, (profiles, correlations)


@shapes.of_k(2)
def halomod_trispectrum_2h_22(
    cosmo,
    hmc,
    k,
    a,
    prof,
    *,
    prof2=None,
    prof3=None,
    prof4=None,
    prof13_2pt=None,
    prof14_2pt=None,
    prof24_2pt=None,
    prof32_2pt=None,
    p_of_k_a=None,
    separable_growth=False,
):
    r"""The two-halo trispectrum with two points in each halo: shape (n_a, n_k2, n_k1).

    `separable_growth` is CCL's shortcut, $P(k, a) = D^2(a) P(k, 1)$: boltzemu evaluates $P$ at every $a$ in one
    call, so it is accepted and has no effect.
    """
    profiles = _four(prof, prof2, prof3, prof4)
    correlations = _correlations(prof13_2pt, prof14_2pt, prof24_2pt, prof32_2pt)
    return _evaluate([_term_2h_22(profiles, correlations)], cosmo, hmc, k, a, profiles, p_of_k_a)


def _two_halo_13(halo, p, p_sum, triangles, profiles, prof12_2pt, prof34_2pt):
    one, two, three, four = profiles
    at_k1, at_k2 = (one, two, prof12_2pt), (three, four, prof34_2pt)
    first = halo.I(one) * halo.J(two, at_k2) + halo.I(two) * halo.J(one, at_k2)
    second = halo.I(three)[:, None] * halo.J(at_k1, four) + halo.I(four)[:, None] * halo.J(at_k1, three)
    return p * first + p[:, None] * second


def _term_2h_13(profiles, prof12_2pt, prof34_2pt):
    return _two_halo_13, (profiles, prof12_2pt, prof34_2pt)


@shapes.of_k(2)
def halomod_trispectrum_2h_13(
    cosmo, hmc, k, a, prof, *, prof2=None, prof3=None, prof4=None, prof12_2pt=None, prof34_2pt=None, p_of_k_a=None
):
    r"""The two-halo trispectrum with one point in a halo and three in the other: shape (n_a, n_k2, n_k1)."""
    profiles = _four(prof, prof2, prof3, prof4)
    prof34_2pt = prof12_2pt if prof34_2pt is None else prof34_2pt
    return _evaluate([_term_2h_13(profiles, prof12_2pt, prof34_2pt)], cosmo, hmc, k, a, profiles, p_of_k_a)


def _three_halo(halo, p, p_sum, triangles, profiles, correlations):
    p1, p2 = p[None, :], p[:, None]
    bispectrum = (
        12 / 7 * p1 * p2 + 2 * p1 * _average(p_sum * triangles.f2_1) + 2 * p2 * _average(p_sum * triangles.f2_2)
    )
    j13, j14, j23, j24 = _across(halo, profiles, correlations)
    i1, i2 = (halo.I(q)[None, :] for q in profiles[:2])
    i3, i4 = (halo.I(q)[:, None] for q in profiles[2:])
    return bispectrum * (i1 * i3 * j24 + i1 * i4 * j23 + i2 * i3 * j14 + i2 * i4 * j13)


def _term_3h(profiles, correlations):
    return _three_halo, (profiles, correlations)


@shapes.of_k(2)
def halomod_trispectrum_3h(
    cosmo,
    hmc,
    k,
    a,
    prof,
    *,
    prof2=None,
    prof3=None,
    prof4=None,
    prof13_2pt=None,
    prof14_2pt=None,
    prof24_2pt=None,
    prof32_2pt=None,
    p_of_k_a=None,
    separable_growth=False,
):
    r"""The three-halo trispectrum, with the tree-level bispectrum: shape (n_a, n_k2, n_k1).

    `separable_growth` is CCL's shortcut, $P(k, a) = D^2(a) P(k, 1)$: boltzemu evaluates $P$ at every $a$ in one
    call, so it is accepted and has no effect.
    """
    profiles = _four(prof, prof2, prof3, prof4)
    correlations = _correlations(prof13_2pt, prof14_2pt, prof24_2pt, prof32_2pt)
    return _evaluate([_term_3h(profiles, correlations)], cosmo, hmc, k, a, profiles, p_of_k_a)


def _four_halo(halo, p, p_sum, triangles, profiles):
    p1, p2 = p[None, :], p[:, None]
    own = _t1113_t1122(halo.k, p, p_sum, triangles)  # its transpose: k1 <-> k2
    tree = p1**2 * own + p2**2 * own.T + 16 * p1 * p2 * _average(p_sum * triangles.f2_1 * triangles.f2_2)
    i1, i2, i3, i4 = (halo.I(q) for q in profiles)
    return tree * (i1 * i2)[None, :] * (i3 * i4)[:, None]


def _term_4h(profiles):
    return _four_halo, (profiles,)


@shapes.of_k(2)
def halomod_trispectrum_4h(
    cosmo, hmc, k, a, prof, *, prof2=None, prof3=None, prof4=None, p_of_k_a=None, separable_growth=False
):
    r"""The four-halo trispectrum, with the tree-level trispectrum: shape (n_a, n_k2, n_k1).

    `separable_growth` is CCL's shortcut, $P(k, a) = D^2(a) P(k, 1)$: boltzemu evaluates $P$ at every $a$ in one
    call, so it is accepted and has no effect.
    """
    profiles = _four(prof, prof2, prof3, prof4)
    return _evaluate([_term_4h(profiles)], cosmo, hmc, k, a, profiles, p_of_k_a)


# ------------------------------------------------------------------------------------------------------------
# tables


def _table(a, ln_k, trispectrum, use_log):
    table = jnp.swapaxes(trispectrum, 1, 2)  # [a, k1, k2]
    return covariances.Tk3D(
        a=jnp.asarray(a), ln_k=jnp.asarray(ln_k), table=jnp.log(table) if use_log else table, is_log=use_log
    )


def halomod_Tk3D_2h(
    cosmo,
    hmc,
    prof,
    *,
    prof2=None,
    prof3=None,
    prof4=None,
    prof12_2pt=None,
    prof13_2pt=None,
    prof14_2pt=None,
    prof24_2pt=None,
    prof32_2pt=None,
    prof34_2pt=None,
    p_of_k_a=None,
    lk_arr=None,
    a_arr=None,
    extrap_order_lok=1,
    extrap_order_hik=1,
    use_log=True,
    separable_growth=False,
):
    r"""The two-halo trispectrum as a `Tk3D`, interpolated in $\ln T$ by default (see `halomod_Tk3D_cNG`)."""
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    prof34_2pt = prof12_2pt if prof34_2pt is None else prof34_2pt
    profiles = _four(prof, prof2, prof3, prof4)
    terms = [
        _term_2h_22(profiles, _correlations(prof13_2pt, prof14_2pt, prof24_2pt, prof32_2pt)),
        _term_2h_13(profiles, prof12_2pt, prof34_2pt),
    ]
    total = _evaluate(terms, cosmo, hmc, np.exp(ln_k), a, profiles, p_of_k_a)
    return _table(a, ln_k, total, use_log)


def halomod_Tk3D_3h(
    cosmo,
    hmc,
    prof,
    *,
    prof2=None,
    prof3=None,
    prof4=None,
    prof13_2pt=None,
    prof14_2pt=None,
    prof24_2pt=None,
    prof32_2pt=None,
    p_of_k_a=None,
    lk_arr=None,
    a_arr=None,
    extrap_order_lok=1,
    extrap_order_hik=1,
    use_log=False,
    separable_growth=False,
):
    r"""The three-halo trispectrum as a `Tk3D`."""
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    return _table(
        a,
        ln_k,
        halomod_trispectrum_3h(
            cosmo,
            hmc,
            np.exp(ln_k),
            a,
            prof,
            prof2=prof2,
            prof3=prof3,
            prof4=prof4,
            prof13_2pt=prof13_2pt,
            prof14_2pt=prof14_2pt,
            prof24_2pt=prof24_2pt,
            prof32_2pt=prof32_2pt,
            p_of_k_a=p_of_k_a,
        ),
        use_log,
    )


def halomod_Tk3D_4h(
    cosmo,
    hmc,
    prof,
    *,
    prof2=None,
    prof3=None,
    prof4=None,
    p_of_k_a=None,
    lk_arr=None,
    a_arr=None,
    extrap_order_lok=1,
    extrap_order_hik=1,
    use_log=False,
    separable_growth=False,
):
    r"""The four-halo trispectrum as a `Tk3D`."""
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    return _table(
        a,
        ln_k,
        halomod_trispectrum_4h(
            cosmo, hmc, np.exp(ln_k), a, prof, prof2=prof2, prof3=prof3, prof4=prof4, p_of_k_a=p_of_k_a
        ),
        use_log,
    )


def halomod_Tk3D_cNG(
    cosmo,
    hmc,
    prof,
    *,
    prof2=None,
    prof3=None,
    prof4=None,
    prof12_2pt=None,
    prof13_2pt=None,
    prof14_2pt=None,
    prof24_2pt=None,
    prof32_2pt=None,
    prof34_2pt=None,
    p_of_k_a=None,
    lk_arr=None,
    a_arr=None,
    extrap_order_lok=1,
    extrap_order_hik=1,
    use_log=True,
    separable_growth=False,
):
    r"""The whole halo-model trispectrum, one to four halos, as a `Tk3D` for `angular_cl_cov_cNG`.

    With `use_log`, $\ln T$ is interpolated, which is more accurate where $T > 0$ everywhere (matter): on the default
    grids, the shear covariance is within 0.4% of the one from the exact trispectrum, against 1.1% when $T$ is
    interpolated. Hence boltzemu's default, True, where CCL's is False; pass False for profiles that make $T$
    negative. The `Tk3D` tables take the nearest value beyond their
    wavenumbers, whatever `extrap_order_lok` and `extrap_order_hik`; `separable_growth` has no effect (see
    `halomod_trispectrum_2h_22`).
    """
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    prof34_2pt = prof12_2pt if prof34_2pt is None else prof34_2pt
    profiles = _four(prof, prof2, prof3, prof4)
    correlations = _correlations(prof13_2pt, prof14_2pt, prof24_2pt, prof32_2pt)
    terms = [
        _term_1h(profiles, prof12_2pt, prof34_2pt),
        _term_2h_22(profiles, correlations),
        _term_2h_13(profiles, prof12_2pt, prof34_2pt),
        _term_3h(profiles, correlations),
        _term_4h(profiles),
    ]
    total = _evaluate(terms, cosmo, hmc, np.exp(ln_k), a, profiles, p_of_k_a)
    return _table(a, ln_k, total, use_log)


def _matter_response(value, cosmo, hmc, ln_k, prof, linear):
    """The matter response and spectrum at one scale factor, for halomod_Tk3D_SSC_linear_bias."""
    k = jnp.exp(ln_k)
    rho2 = prof.get_normalization(cosmo, value, hmc) ** 2
    ln_p, slope = jax.jvp(lambda x: jnp.log(linear(cosmo, jnp.exp(x), value)), (ln_k,), (jnp.ones_like(ln_k),))
    p = jnp.exp(ln_p)
    return (
        (47 / 21 - slope / 3) * p + hmc.I_1_2(cosmo, k, value, prof) / rho2,
        p + hmc.I_0_2(cosmo, k, value, prof) / rho2,
    )


def halomod_Tk3D_SSC_linear_bias(
    cosmo,
    hmc,
    *,
    prof,
    bias1=1.0,
    bias2=1.0,
    bias3=1.0,
    bias4=1.0,
    is_number_counts1=False,
    is_number_counts2=False,
    is_number_counts3=False,
    is_number_counts4=False,
    p_of_k_a=None,
    lk_arr=None,
    a_arr=None,
    extrap_order_lok=1,
    extrap_order_hik=1,
    use_log=False,
    extrap_pk=False,
):
    r"""The product of super-sample responses for four linearly biased tracers of matter (CCL's), as a factorised
    `Tk3D`.

    Args:
        cosmo: The cosmology.
        hmc: The `HMCalculator`.
        prof: The matter profile (`HaloProfileNFW`).
        bias1: Linear bias of the first tracer: a number, or an array on `a_arr`. Likewise `bias2` to `bias4`.

    Notes:
        For each pair,

        $$
        \frac{dP_{12}}{d\delta_b} = b_1 b_2 \left[\left(\frac{47}{21} - \frac{1}{3}\frac{d\ln P}{d\ln k}\right) P
        + \frac{I_{1,2}}{\rho^2}\right] - (b_1 + b_2)\, b_1 b_2 \left(P + \frac{I_{0,2}}{\rho^2}\right),
        $$

        the last term only for tracers that are number counts. With `use_log`, the logarithms of the two factors are
        interpolated (they must be positive). The table takes the nearest value beyond its wavenumbers, whatever
        `extrap_order_lok` and `extrap_order_hik`; `extrap_pk` has no effect. Faster than `halomod_Tk3D_SSC` with an
        HOD: the matter integrals are done once for every pair of tracers.
    """
    a, ln_k = _tk3d_grids(lk_arr, a_arr)
    ln_k_array = jnp.asarray(ln_k)
    response, spectrum = compiled.each_a(_matter_response, a, cosmo, hmc, ln_k_array, prof, _spectrum(p_of_k_a))
    biases = [jnp.asarray(b, dtype=float) * jnp.ones(len(a)) for b in (bias1, bias2, bias3, bias4)]
    counts = (is_number_counts1, is_number_counts2, is_number_counts3, is_number_counts4)

    def pair(i, j):
        correction = sum(biases[n] for n in (i, j) if counts[n])
        total = response - (0.0 if isinstance(correction, int) else correction[:, None]) * spectrum
        return (biases[i] * biases[j])[:, None] * total

    pk1, pk2 = pair(0, 1), pair(2, 3)
    if use_log:
        return covariances.Tk3D(a=jnp.asarray(a), ln_k=ln_k_array, pk1=jnp.log(pk1), pk2=jnp.log(pk2), is_log=True)
    return covariances.Tk3D(a=jnp.asarray(a), ln_k=ln_k_array, pk1=pk1, pk2=pk2)
