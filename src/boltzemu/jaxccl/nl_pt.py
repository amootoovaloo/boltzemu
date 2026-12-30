r"""One-loop perturbation theory for galaxy clustering and intrinsic alignments (CCL's `nl_pt`, Eulerian).

```python
ptc = bp.nl_pt.EulerianPTCalculator(with_NC=True, with_IA=True, cosmo=cosmo)
galaxies = bp.nl_pt.PTNumberCountsTracer(b1=1.8, b2=0.5, bs=-0.3)
shapes = bp.nl_pt.PTIntrinsicAlignmentTracer(
    c1=(z, c1), c2=(z, c2), cdelta=(z, cd)
)
# for bp.angular_cl(..., p_of_k_a=pk)
pk = ptc.get_biased_pk2d(galaxies, tracer2=shapes)
```

The expansions are CCL's. For galaxies,

$$
\delta_g = b_1 \delta + \frac{b_2}{2} \delta^2 + \frac{b_s}{2} s^2 + \frac{b_{3\mathrm{nl}}}{2} \psi_\mathrm{nl}
+ \frac{b_{k^2}}{2} \nabla^2 \delta,
$$

and for intrinsic alignments, the TATT model (Blazek et al. 2019),

$$
s^I_{ij} = c_1 s_{ij} + c_2 \left(s_{ik} s_{kj} - \tfrac{1}{3} s^2 \delta_{ij}\right) + c_\delta\, \delta\, s_{ij}.
$$

In `angular_cl` the biases are already in the spectrum: use tracers with unit bias, and for alignments
`WeakLensingTracer(..., has_shear=False, ia_bias=(z, 1), use_A_ia=False)`.

CCL computes the one-loop terms with FAST-PT. Here they are direct integrals, with $P$ the linear spectrum today:

$$
\begin{gathered}
P^{(22)}(k) = 2 \int \frac{d^3q}{(2\pi)^3}\, K(\mathbf{q}, \mathbf{k} - \mathbf{q})\, P(q)\, P(|\mathbf{k} -
\mathbf{q}|), \\
P^{(13)}(k) = P(k) \int \frac{d^3q}{(2\pi)^3}\, K(\mathbf{q}/k)\, P(q).
\end{gathered}
$$

The kernels $K$ are products of the second-order density kernel $F_2$, the tidal invariant $S_2 = \mu^2 - 1/3$ and
the E and B modes of the alignment tensors, for $\mathbf{k}$ perpendicular to the line of sight. They depend on
$q/k$ and one angle only, so they are tabulated once. The second-order integral runs over $q < |\mathbf{k} -
\mathbf{q}|$, twice: the soft region sits at $q \to 0$, where $\ln q$ resolves it, and it cancels between
$P^{(22)}$ and $P^{(13)}$ on the same nodes. The parts of the third-order alignment terms that only rescale $c_1$
(their limit $q \gg k$) are removed, as in FAST-PT. In redshift every term scales as $D^4(z)$.

Everything is differentiable in the cosmology and the biases. Calculators are immutable: `update_ingredients`
returns a new one (CCL's changes in place).
"""

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import PERTURBATION, PHYSICS
from boltzemu.jaxccl import power
from boltzemu.jaxccl.pk2d import Pk2D
from boltzemu.log import get

logger = get(__name__)

# ------------------------------------------------------------------------------------------------------------
# kernels (numpy, once)

SECOND_ORDER = (
    "P22",
    "d1d2",
    "d2d2",
    "d1s2",
    "d2s2",
    "s2s2",
    "a00e",
    "a0e0e",
    "a0b0b",
    "ae2e2",
    "ab2b2",
    "a0e2",
    "d0ee2",
    "d0bb2",
)
_AZIMUTHS = (np.arange(PERTURBATION.n_azimuths) + 0.5) * 2 * np.pi / PERTURBATION.n_azimuths


def _f2(mu, ratio):
    """The second-order density kernel for two wavevectors of cosine mu and length ratio."""
    return 5 / 7 + mu / 2 * (ratio + 1 / ratio) + 2 / 7 * mu**2


def _alignment_modes(cosine1, cosine2, side):
    """Products of the E and B modes (k along x, line of sight z) of the tensors delta s_ij and s_ik s_kj, for two
    wavevectors in one plane with k: cosines with k, side = -1 (opposite sides of k) or 1; averaged over the azimuth
    about k. Returns the averages of E, E', E^2, B^2, E'^2, B'^2, E E', B B' (primes: s_ik s_kj)."""
    sine1, sine2 = (np.sqrt(np.clip(1 - c**2, 0, None)) for c in (cosine1, cosine2))
    total = 0.0
    for phi in _AZIMUTHS:
        s = []
        for cosine, sine in ((cosine1, sine1), (cosine2, side * sine2)):
            n = (cosine, sine * np.cos(phi), sine * np.sin(phi))
            s.append([[n[i] * n[j] - (i == j) / 3 for j in range(3)] for i in range(3)])

        def product(i, j):
            return 0.5 * sum(s[0][i][m] * s[1][m][j] + s[1][i][m] * s[0][m][j] for m in range(3))

        e = 0.5 * (s[0][0][0] - s[0][1][1] + s[1][0][0] - s[1][1][1])
        b = s[0][0][1] + s[1][0][1]
        e2, b2 = product(0, 0) - product(1, 1), 2 * product(0, 1)
        total = total + np.array([e, e2, e * e, b * b, e2 * e2, b2 * b2, e * e2, b * b2]) / len(_AZIMUTHS)
    return total


@functools.lru_cache(maxsize=4)
def _second_order(n_mu, per_octave):
    """Nodes and weighted kernels of the second-order integral at q / k = 2^(j / per_octave) (r = 1/2, where the
    domain q < |k - q| starts to cut the angle, is a node). Returns r (n_r,), |k - q| / k (n_r, n_mu) and the
    kernels times the measure, (n_terms, n_r, n_mu)."""
    r, step = _ratios(per_octave)
    x, w = np.polynomial.legendre.leggauss(n_mu)
    extent = np.minimum(1.0, 0.5 / r) + 1
    mu = -1 + 0.5 * (x + 1) * extent[:, None]  # cosine between k and q
    ratio = r[:, None]
    other = np.sqrt(1 + ratio**2 - 2 * ratio * mu)
    between, with_k = (mu - ratio) / other, (1 - ratio * mu) / other
    f2, s2 = _f2(between, other / ratio), between**2 - 1 / 3
    e, e2, ee, bb, e2e2, b2b2, ee2, bb2 = _alignment_modes(mu, with_k, -1)
    kernels = np.stack([f2**2, f2, np.ones_like(f2), f2 * s2, s2, s2**2, f2 * e, ee, bb, e2e2, b2b2, f2 * e2, ee2, bb2])
    # the integrand has a kink at r = 1/2: Gregory's end corrections of the trapezoid rule on each side of it
    ends, half = np.ones_like(r), int(np.argmin(np.abs(r - 0.5)))
    ends[half] = 2 * 3 / 8
    for distance, correction in ((1, 7 / 6), (2, 23 / 24)):
        ends[[half - distance, half + distance]] = correction
    return r, other, kernels * 4 / (4 * np.pi**2) * ratio**3 * step * ends[:, None] * 0.5 * w * extent[:, None]


def _ratios(per_octave):
    step = np.log(2) / per_octave
    reach = int(np.ceil(np.log(PERTURBATION.k_max / PERTURBATION.k_min) / step))
    return np.exp(step * np.arange(-reach, reach + 1)), step


def _with_limits(kernel, r, at_zero, at_infinity):
    """kernel(r) with its analytic limits, at_zero + c r^2 and at_infinity + c / r^2, outside 0.02 < r < 50, where the
    closed forms cancel to rounding errors."""
    values = np.zeros_like(r)
    middle = (r > 0.02) & (r < 50)
    values[middle] = kernel(np.where(r == 1, 1 + 1e-9, r)[middle])
    low, high = r <= 0.02, r >= 50
    values[low] = at_zero + (kernel(np.array([0.02]))[0] - at_zero) * (r[low] / 0.02) ** 2
    values[high] = at_infinity + (kernel(np.array([50.0]))[0] - at_infinity) * (50 / r[high]) ** 2
    return values


@functools.lru_cache(maxsize=4)
def _third_order(per_octave):
    """The kernels of P13, psi_nl (Saito et al. 2014) and the third-order alignment terms (delta s and s s) at the
    same q / k, times the measure: (4, n_r)."""
    r, step = _ratios(per_octave)
    x, w = np.polynomial.legendre.leggauss(400)

    def logarithm(q):
        return np.log((1 + q) / np.abs(1 - q))

    def p13(q):
        return 12 / q**2 - 158 + 100 * q**2 - 42 * q**4 + 3 / q**3 * (q**2 - 1) ** 3 * (7 * q**2 + 2) * logarithm(q)

    def psi(q):
        return (-6 / q**2 + 22 + 22 * q**2 - 6 * q**4 + 3 / q**3 * (q**2 - 1) ** 4 * logarithm(q)) / 126

    def alignment(index):
        def kernel(q):
            q = q[:, None]
            total = np.sqrt(1 + q**2 + 2 * q * x)
            modes = _alignment_modes(np.broadcast_to(x, total.shape), (1 + q * x) / total, 1)[index]
            return np.sum(w * _f2(x, q) * modes, axis=1)

        return kernel

    tidal = 4 * _with_limits(alignment(0), r, 89 / 105, 29 / 105) - 58 / 105 * 2
    torque = 4 * (_with_limits(alignment(1), r, 29 / 315, 29 / 315) - 29 / 315)
    by_q = r * step / (4 * np.pi**2)  # dq / k; the others: q^2 dq / k^3
    return np.stack(
        [
            _with_limits(p13, r, -168.0, -488 / 5) / 252 * by_q,
            _with_limits(psi, r, 0.0, 256 / 630) * by_q,
            tidal * r**2 * by_q,
            torque * r**2 * by_q,
        ]
    )


# ------------------------------------------------------------------------------------------------------------
# the integrals


def one_loop_terms(k, linear, n_mu=PERTURBATION.n_mu, per_octave=PERTURBATION.nodes_per_octave):
    r"""The one-loop terms at $k$ (n_k,) for a linear spectrum, a function of $k$: {name: (n_k,)}, with FAST-PT's names.

    `one_loop` is $P^{(22)} + P^{(13)}$; `d1d2` to `s2s2` and `sig3nl` serve galaxy bias; `a00e`, `c00e`, `a0e0e` and
    `a0b0b` ($\delta s$), `ae2e2` and `ab2b2` ($s s$), and `a0e2`, `b0e2`, `d0ee2` and `d0bb2` (mixed) serve the
    alignments; and

    $$
    \sigma_4 = \int \frac{q^2 P^2(q)}{2\pi^2}\, dq.
    $$
    """
    r, other, kernels = _second_order(n_mu, per_octave)
    third = jnp.asarray(_third_order(per_octave))
    grid = jnp.linspace(np.log(PERTURBATION.k_min), np.log(PERTURBATION.k_max), PERTURBATION.n_k)
    table = jnp.log(linear(jnp.exp(grid)))
    spacing = grid[1] - grid[0]

    def spectrum(ln_q):
        r"""$P$, cubic in $\ln P$ against $\ln q$ on the uniform grid, zero outside it."""
        position = (ln_q - grid[0]) / spacing
        first = jnp.clip(position.astype(int) - 1, 0, PERTURBATION.n_k - 4)
        t = position - first
        ln_p = (
            -(t - 1) * (t - 2) * (t - 3) / 6 * table[first]
            + t * (t - 2) * (t - 3) / 2 * table[first + 1]
            - t * (t - 1) * (t - 3) / 2 * table[first + 2]
            + t * (t - 1) * (t - 2) / 6 * table[first + 3]
        )
        return jnp.where((ln_q >= grid[0]) & (ln_q <= grid[-1]), jnp.exp(ln_p), 0.0)

    ln_r, ln_other, kernels = jnp.log(r), jnp.log(other), jnp.asarray(kernels)

    @jax.checkpoint  # a derivative computes the integrand again, a few wavenumbers at a time: less memory
    def at(ln_k):
        soft = spectrum(ln_k + ln_r)
        second = jnp.einsum("trm,r,rm->t", kernels, soft, spectrum(ln_k + ln_other))
        return jnp.exp(3 * ln_k) * jnp.concatenate([second, spectrum(ln_k) * (third @ soft)])

    k = jnp.asarray(k, dtype=float)
    values = jax.lax.map(at, jnp.log(k), batch_size=16).T
    terms = dict(zip((*SECOND_ORDER, "P13", "sig3nl", "c00e", "b0e2"), values))
    terms["one_loop"] = terms.pop("P22") + terms.pop("P13")
    terms["sig4"] = jnp.trapezoid(jnp.exp(3 * grid + 2 * table), grid) / (2 * jnp.pi**2)
    return terms


# ------------------------------------------------------------------------------------------------------------
# tracers


class PTTracer(eqx.Module):
    r"""A tracer: its biases, each a number or a pair (z, values)."""

    biases: dict

    def get_bias(self, bias_name, z):
        """CCL's: one of the tracer's biases at redshifts z (zero for one not given); a KeyError for a name the tracer
        does not have."""
        if bias_name not in self.biases:
            raise KeyError(f"Bias {bias_name} not included in this tracer")
        return self.bias(bias_name, jnp.asarray(z, dtype=float))

    def __getattr__(self, name):
        """CCL's attributes `b1`, `c1`, ...: the bias as a function of the redshift."""
        biases = self.__dict__.get("biases") or {}
        if name in biases:
            return lambda z: self.get_bias(name, z)
        raise AttributeError(name)

    def bias(self, name, z):
        value = self.biases.get(name)
        if value is None:
            return jnp.zeros_like(z)
        if isinstance(value, tuple):
            return jnp.interp(z, jnp.asarray(value[0], dtype=float), jnp.asarray(value[1], dtype=float))
        return value * jnp.ones_like(z)


class PTMatterTracer(PTTracer):
    r"""The matter density."""

    type = "M"

    def __init__(self):
        self.biases = {}


class PTNumberCountsTracer(PTTracer):
    r"""Galaxies, with their linear, quadratic, tidal, third-order non-local and $k^2$ biases, $b_1$, $b_2$, $b_s$,
    $b_{3\mathrm{nl}}$ and $b_{k^2}$ (module docstring).
    """

    type = "NC"

    def __init__(self, b1, b2=None, bs=None, b3nl=None, bk2=None):
        self.biases = dict(b1=b1, b2=b2, bs=bs, b3nl=b3nl, bk2=bk2)


class PTIntrinsicAlignmentTracer(PTTracer):
    r"""Intrinsic alignments: tidal alignment $c_1$, tidal torquing $c_2$ and density weighting $c_\delta$ (from
    `translate_IA_norm` for the usual amplitudes $A_1$, $A_2$ and $A_{1\delta}$).
    """

    type = "IA"

    def __init__(self, c1, c2=None, cdelta=None):
        self.biases = dict(c1=c1, c2=c2, cdelta=cdelta)


def translate_IA_norm(cosmo, *, z, a1=1.0, a1delta=None, a2=None, Om_m2_for_c2=False, Om_m_fid=0.3):
    r"""The alignment biases $(c_1, c_{1\delta}, c_2)$ at redshifts $z$ from the amplitudes $A_1$, $A_{1\delta}$ and
    $A_2$
    (CCL's; None stays None).

    Notes:
        $$
        \begin{gathered}
        c_1 = -\frac{A_1 C_1 \rho_\mathrm{crit} \Omega_m}{D(z)}, \\
        c_2 = 5 \frac{A_2 C_1 \rho_\mathrm{crit} \Omega_m}{D^2(z)},
        \end{gathered}
        $$

        with $c_{1\delta}$ as $c_1$ for $A_{1\delta}$, and $\Omega_m$ replaced by $\Omega_m^2 / \Omega_m^\mathrm{fid}$
        in
        $c_2$ with `Om_m2_for_c2`.
    """
    omega_m = cosmo.omega_m + (cosmo.expansion.omega_nu(1.0) if cosmo.n_massive_nu else 0.0)
    growth = power.growth_factor(cosmo, 1 / (1 + jnp.asarray(z, dtype=float)))
    scale = PHYSICS.ia_c1_rho_crit * omega_m
    c1, c1delta = (None if a is None else -a * scale / growth for a in (a1, a1delta))
    c2 = None if a2 is None else 5 * a2 * scale / growth**2 * (omega_m / Om_m_fid if Om_m2_for_c2 else 1.0)
    return c1, c1delta, c2


# ------------------------------------------------------------------------------------------------------------
# the calculator


def _updated(calculator, names, values, cosmo):
    """CCL's update_ingredients: the calculator itself, updated, for a concrete cosmology; under jit or grad, where it
    cannot change (it would keep traced arrays), a new calculator. Either way the calculator to use is returned."""
    if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(cosmo)):
        return eqx.tree_at(
            lambda c: tuple(getattr(c, n) for n in names), calculator, values, is_leaf=lambda x: x is None
        )
    for name, value in zip(names, values):
        object.__setattr__(calculator, name, value)
    return calculator


class PTPk2D(Pk2D):
    r"""A perturbation-theory $P(k, a)$: a `Pk2D` of $P$ itself (it may change sign), with CCL's extrapolation
    orders, as CCL's `get_biased_pk2d` builds it."""


_TEMPLATES = {
    **{f"{a}:{b}": "m:m" for a in ("m", "b1", "c1") for b in ("m", "b1", "c1")},
    **{f"{a}:{b}": f"m:{b}" for a in ("m", "b1") for b in ("b2", "bs", "b3nl", "bk2")},
    **{f"{a}:{b}": f"m:{b}" for a in ("m", "b1", "c1") for b in ("c2", "cdelta")},
    **{name: name for name in ("b2:b2", "b2:bs", "bs:bs", "c2:c2", "c2:cdelta", "cdelta:cdelta")},
}
_KINDS = ("linear", "nonlinear", "pt")


class EulerianPTCalculator(eqx.Module):
    r"""One-loop spectra of galaxies, alignments and matter for a cosmology (module docstring), as CCL's
    `EulerianPTCalculator`.

    `b1_pk_kind` and `bk2_pk_kind` choose the spectrum of the leading terms: `"nonlinear"` (halofit), `"linear"` or
    `"pt"` (linear and one loop). `k_cutoff` multiplies every spectrum by $\exp[-(k/k_\mathrm{cutoff})^{n}]$, $n$ =
    `n_exp_cutoff`. `sub_lowk` subtracts the white noise $b_2$ and $b_s$ create on large scales. The $k$ grid has 50
    points per decade by default (CCL: 20), to resolve the acoustic oscillations.

    CCL's settings of FAST-PT (`pad_factor`, `low_extrap`, `high_extrap`, `P_window`, `C_window`) and
    `with_matter_1loop` are accepted and have no effect: boltzemu computes the loops with its own transforms (module
    docstring), the matter loop always.
    """

    with_NC: bool = eqx.field(static=True)  # noqa: N815 (CCL's names)
    with_IA: bool = eqx.field(static=True)  # noqa: N815
    k_s: np.ndarray
    a_s: np.ndarray
    k_cutoff: float
    n_exp_cutoff: float
    b1_pk_kind: str = eqx.field(static=True)
    bk2_pk_kind: str = eqx.field(static=True)
    sub_lowk: bool = eqx.field(static=True)
    terms: dict  # one_loop_terms at z = 0
    growth4: jax.Array  # (D(a) / D(1))^4
    leading: dict  # {kind: P(k, a)}

    def __init__(
        self,
        *,
        with_NC=False,
        with_IA=False,
        cosmo=None,
        log10k_min=-4,
        log10k_max=2,
        nk_per_decade=50,
        a_arr=None,
        k_cutoff=None,
        n_exp_cutoff=4,
        b1_pk_kind="nonlinear",
        bk2_pk_kind="nonlinear",
        sub_lowk=False,
        with_matter_1loop=True,
        pad_factor=1.0,
        low_extrap=-5.0,
        high_extrap=3.0,
        P_window=None,
        C_window=0.75,
    ):
        for kind in (b1_pk_kind, bk2_pk_kind):
            if kind not in _KINDS:
                raise ValueError(f"Unknown P(k) prescription {kind}: one of {_KINDS}")
        self.with_NC, self.with_IA, self.sub_lowk = with_NC, with_IA, sub_lowk
        self.k_s = np.logspace(log10k_min, log10k_max, int((log10k_max - log10k_min) * nk_per_decade))
        self.a_s = (
            np.linspace(PERTURBATION.a_min, 1.0, PERTURBATION.n_a) if a_arr is None else np.asarray(a_arr, dtype=float)
        )
        self.k_cutoff, self.n_exp_cutoff = k_cutoff, n_exp_cutoff
        self.b1_pk_kind, self.bk2_pk_kind = b1_pk_kind, bk2_pk_kind
        self.terms, self.growth4, self.leading = {}, None, {}
        if cosmo is not None:
            self.terms, self.growth4, self.leading = self._ingredients(cosmo)

    def _ingredients(self, cosmo):
        z = 1 / self.a_s - 1
        terms = one_loop_terms(self.k_s, lambda k: cosmo.linear_matter_power(k, 1.0))
        growth4 = power.growth_factor(cosmo, self.a_s) ** 4
        leading = {}
        for kind in {self.b1_pk_kind, self.bk2_pk_kind}:
            leading[kind] = (cosmo._nonlinear_power if kind == "nonlinear" else cosmo._linear_power)(self.k_s, z)
            if kind == "pt":
                leading[kind] = leading[kind] + growth4[:, None] * terms["one_loop"]
        return terms, growth4, leading

    def update_ingredients(self, cosmo):
        r"""The calculator for another cosmology, as CCL's: updated in place and returned (under jit or grad, a new
        calculator is returned instead; use the returned one)."""
        return _updated(self, ("terms", "growth4", "leading"), self._ingredients(cosmo), cosmo)

    def _loop(self, *names):
        return self.growth4[:, None] * sum(self.terms[name] for name in names)

    def _templates(self, bb=False):
        """The spectrum multiplying each pair of biases, factors of 1/2 included (CCL's templates)."""
        noise = self._loop("sig4") if self.sub_lowk else 0.0
        t = {"m:m": self.leading[self.b1_pk_kind]}
        if self.with_NC:
            t.update(
                {
                    "m:b2": 0.5 * self._loop("d1d2"),
                    "m:bs": 0.5 * self._loop("d1s2"),
                    "m:b3nl": 0.5 * self._loop("sig3nl"),
                    "m:bk2": 0.5 * self.leading[self.bk2_pk_kind] * self.k_s**2,
                    "b2:b2": 0.25 * (self._loop("d2d2") - 2 * noise),
                    "b2:bs": 0.25 * (self._loop("d2s2") - 4 / 3 * noise),
                    "bs:bs": 0.25 * (self._loop("s2s2") - 8 / 9 * noise),
                }
            )
        if self.with_IA:
            t.update(
                {
                    "m:c2": self._loop("a0e2", "b0e2"),
                    "m:cdelta": self._loop("a00e", "c00e"),
                    "c2:c2": self._loop("ab2b2" if bb else "ae2e2"),
                    "c2:cdelta": self._loop("d0bb2" if bb else "d0ee2"),
                    "cdelta:cdelta": self._loop("a0b0b" if bb else "a0e0e"),
                }
            )
        return t

    def _pk2d(self, p, extrap_order_lok=1, extrap_order_hik=2):
        if self.k_cutoff is not None:
            p = p * jnp.exp(-((self.k_s / self.k_cutoff) ** self.n_exp_cutoff))
        return PTPk2D(
            a_arr=self.a_s,
            lk_arr=jnp.log(self.k_s),
            pk_arr=jnp.broadcast_to(p, (len(self.a_s), len(self.k_s))),
            is_logp=False,
            extrap_order_lok=extrap_order_lok,
            extrap_order_hik=extrap_order_hik,
        )

    def _check(self, *tracers):
        if self.growth4 is None:
            raise ValueError("no cosmology yet: give cosmo=, or use update_ingredients(cosmo)")
        types = {t.type for t in tracers}
        if "NC" in types and not self.with_NC:
            raise ValueError("a number-counts tracer needs a calculator with with_NC=True")
        if "IA" in types and not self.with_IA:
            raise ValueError("an intrinsic-alignment tracer needs a calculator with with_IA=True")

    def get_biased_pk2d(self, tracer1, *, tracer2=None, return_ia_bb=False, extrap_order_lok=1, extrap_order_hik=2):
        r"""$P(k, a)$ of two tracers as a `PTPk2D`, with CCL's orders of extrapolation in $\ln k$; with
        `return_ia_bb`, the B modes, for two alignment tracers.

        As in CCL, galaxies are linearly biased ($b_1$ only) in their spectrum with alignments.
        """
        tracer2 = tracer1 if tracer2 is None else tracer2
        self._check(tracer1, tracer2)
        z, both = jnp.asarray(1 / self.a_s - 1), {tracer1.type, tracer2.type}
        if both == {"M"} and self.b1_pk_kind == "linear":
            return self._pk2d(self.leading["linear"] + self._loop("one_loop"), extrap_order_lok, extrap_order_hik)
        if both == {"NC", "IA"}:
            galaxies = tracer1 if tracer1.type == "NC" else tracer2
            if any(galaxies.biases[name] is not None for name in ("b2", "bs", "b3nl", "bk2")):
                logger.warning("galaxies x alignments: only the linear bias b1 is used, as in CCL")
        templates = self._templates(return_ia_bb)
        names = {"M": ("m",), "NC": ("b1", "b2", "bs", "b3nl", "bk2"), "IA": ("c1", "c2", "cdelta")}
        used = [names[t.type] for t in (tracer1, tracer2)]
        if both == {"NC", "IA"}:
            used = [("b1",) if t.type == "NC" else names["IA"] for t in (tracer1, tracer2)]
        if return_ia_bb:
            if both != {"IA"}:
                raise ValueError("B modes are defined for two intrinsic-alignment tracers")
            used = [("c2", "cdelta")] * 2  # c1 creates E modes only
        total = 0.0
        for one in used[0]:
            for two in used[1]:
                name = _TEMPLATES.get(f"{one}:{two}", _TEMPLATES.get(f"{two}:{one}"))
                if name is None:  # neglected, as in CCL
                    continue
                biases = [jnp.ones_like(z) if b == "m" else t.bias(b, z) for t, b in ((tracer1, one), (tracer2, two))]
                total = total + (biases[0] * biases[1])[:, None] * templates[name]
        return self._pk2d(total, extrap_order_lok, extrap_order_hik)

    def get_pk2d_template(self, kind, *, return_ia_bb=False, extrap_order_lok=1, extrap_order_hik=2):
        r"""The spectrum multiplying a pair of biases, such as "b1:b2" or "c1:cdelta", as a `PTPk2D` (CCL's templates);
        None
        for a pair that is neglected.
        """
        reverse = ":".join(kind.split(":")[::-1])
        known = {"m", "b1", "b2", "bs", "b3nl", "bk2", "c1", "c2", "cdelta"}
        if set(kind.split(":")) - known or kind.count(":") != 1:
            raise ValueError(f"Pk template {kind} not valid")
        name = _TEMPLATES.get(kind, _TEMPLATES.get(reverse))
        self._check()
        if name is None:
            return None
        templates = self._templates(return_ia_bb)
        if name not in templates:
            raise ValueError(f"template {kind} needs a calculator with with_NC=True or with_IA=True")
        return self._pk2d(templates[name], extrap_order_lok, extrap_order_hik)


from boltzemu.jaxccl.baccoemu import BaccoLbiasCalculator  # noqa: E402, F401 (as in CCL's nl_pt)
from boltzemu.jaxccl.lpt import LagrangianPTCalculator  # noqa: E402, F401 (CCL keeps both calculators in nl_pt)

__all__ = [  # CCL's names in pyccl.nl_pt, and the one-loop terms boltzemu computes
    "BaccoLbiasCalculator",
    "EulerianPTCalculator",
    "LagrangianPTCalculator",
    "PTIntrinsicAlignmentTracer",
    "PTMatterTracer",
    "PTNumberCountsTracer",
    "PTPk2D",
    "PTTracer",
    "one_loop_terms",
    "translate_IA_norm",
]
