r"""A power spectrum tabulated on a grid of scale factors and wavenumbers (CCL's `Pk2D`).

```python
pk = bp.Pk2D(a_arr=a, lk_arr=np.log(k), pk_arr=np.log(p))     # (1)!
cl = bp.angular_cl(cosmo, shear, shear, ell, p_of_k_a=pk)
pk(k, a, cosmo)                                                # (2)!
```

1. CCL's signature: `pk_arr` of shape (n_a, n_k) holds $\ln P$ when `is_logp` (the default), $P$ otherwise.
2. CCL's call, with the shapes of `ccl.Pk2D`: shaped like `k` for a number `a`, (n_a, *k.shape) for an array;
   the cosmology is optional. A spectrum of one's own passed as `p_of_k_a` (or `power=`) may also be any function
   of the same form, `(k, a, cosmo) -> P(k, a)`.

Within the table the interpolation is a natural cubic spline in $a$ and then in $\ln k$, close to CCL's bicubic
spline (GSL's): accurate between the nodes of a coarse table, around the baryon oscillations. Beyond its
wavenumbers, $\ln P$ (or $P$, if not `is_logp`) continues as a polynomial in $\ln k$ of order `extrap_order_lok`
below and `extrap_order_hik` above, 0, 1 or 2, from the derivatives at the end of a natural cubic spline, as CCL's
(GSL's) spline does: order 1 in $\ln P$ is a power law. A natural spline has no curvature at its ends, so order 2 is
order 1, in CCL as here. Before the earliest scale factor the spectrum is scaled with the square of
the growth factor of the cosmology it is called with, as CCL does when given one; without a cosmology such a scale
factor is refused. Everything is JAX: derivatives reach the values of the table.
"""

import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from boltzemu.cosmology import of_scale_factors  # noqa: F401 (the CCL port imports it from here)
from boltzemu.interpolation import cubic
from boltzemu.jaxccl.compat import get_pk_spline_a, get_pk_spline_lk

ORDERS = (0, 1, 2)


def _natural_second(x, y):
    """The second derivatives of the natural cubic splines through y (n, ...) along its first axis, at the nodes x
    (n,): zero at both ends."""
    h = jnp.diff(x)
    delta = jnp.diff(y, axis=0) / h.reshape((-1,) + (1,) * (y.ndim - 1))
    lower = jnp.concatenate([jnp.zeros(1), h[1:-1]])
    diagonal = 2 * (h[:-1] + h[1:])
    upper = jnp.concatenate([h[1:-1], jnp.zeros(1)])
    right = 6 * jnp.diff(delta, axis=0).reshape(len(x) - 2, -1)
    inner = jax.lax.linalg.tridiagonal_solve(lower, diagonal, upper, right).reshape((len(x) - 2,) + y.shape[1:])
    zero = jnp.zeros((1,) + y.shape[1:])
    return jnp.concatenate([zero, inner, zero])


def _spline_along(x, y, x_new):
    """The natural cubic splines through y (n, ...) along its first axis at x_new (n_new,), within [x[0], x[-1]];
    the cubic through the nearest points for fewer than three nodes."""
    if len(x) < 3:
        return cubic(x_new, x, y)
    m = _natural_second(x, y)
    j = jnp.clip(jnp.searchsorted(x, x_new) - 1, 0, len(x) - 2)
    shape = (-1,) + (1,) * (y.ndim - 1)
    h, left, right = (v.reshape(shape) for v in (x[j + 1] - x[j], x[j + 1] - x_new, x_new - x[j]))
    return (
        (m[j] * left**3 + m[j + 1] * right**3) / (6 * h)
        + (y[j] / h - m[j] * h / 6) * left
        + (y[j + 1] / h - m[j + 1] * h / 6) * right
    )


def _natural_end_slopes(xp, rows):
    """The slopes at both ends of the natural cubic spline through rows (n, n_xp) at xp: what CCL's spline (GSL)
    extrapolates with. Shape (2, n): at xp[0], at xp[-1]."""
    h = jnp.diff(xp)
    delta = jnp.diff(rows, axis=1) / h  # (n, n_xp - 1)
    if len(xp) < 3:
        return jnp.stack([delta[:, 0], delta[:, -1]])
    # second derivatives M at the interior nodes; M = 0 at both ends (natural)
    lower = jnp.concatenate([jnp.zeros(1), h[1:-1]])
    diagonal = 2 * (h[:-1] + h[1:])
    upper = jnp.concatenate([h[1:-1], jnp.zeros(1)])
    right = 6 * jnp.diff(delta, axis=1).T  # (n_xp - 2, n)
    m = jax.lax.linalg.tridiagonal_solve(lower, diagonal, upper, right)  # (n_xp - 2, n)
    low = delta[:, 0] - h[0] * m[0] / 6
    high = delta[:, -1] + h[-1] * m[-1] / 6
    return jnp.stack([low, high])


class Pk2D(eqx.Module):
    r"""A power spectrum $P(k, a)$ tabulated on scale factors and wavenumbers (CCL's `Pk2D`); module docstring.

    Called as CCL's, `pk(k, a, cosmo=None)`, the same as `eval`.

    Attributes:
        a: Scale factors of the table, increasing.
        ln_k: $\ln k$ of the table, $k$ in $\mathrm{Mpc}^{-1}$, increasing.
        values: $\ln P$ if `is_logp`, else $P$; shape (n_a, n_k), $P$ in $\mathrm{Mpc}^3$.
        is_logp: Whether `values` hold $\ln P$ (and the interpolation is in $\ln P$).
        extrap_order_lok: Order of the polynomial in $\ln k$ below the table: 0, 1 or 2.
        extrap_order_hik: Order above the table: 0, 1 or 2.

    Examples:
        >>> import boltzemu as bp
        >>> import numpy as np
        >>> cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81)
        >>> a, k = np.linspace(0.5, 1.0, 6), np.geomspace(1e-3, 10, 400)
        >>> table = np.log(np.asarray(cosmo.linear_matter_power(k, a)))
        >>> pk = bp.Pk2D(a_arr=a, lk_arr=np.log(k), pk_arr=table, is_logp=True)
        >>> print(f"{float(pk(0.1, 1.0)):.0f}")  # interpolated
        10496
    """

    a: jax.Array
    ln_k: jax.Array
    values: jax.Array
    is_logp: bool = eqx.field(static=True)
    extrap_order_lok: int = eqx.field(static=True)
    extrap_order_hik: int = eqx.field(static=True)

    def __init__(self, *, a_arr, lk_arr, pk_arr, is_logp=True, extrap_order_lok=1, extrap_order_hik=2):
        r"""Build the table, with CCL's arguments.

        Args:
            a_arr: Scale factors, increasing, (n_a,).
            lk_arr: $\ln k$, $k$ in $\mathrm{Mpc}^{-1}$, increasing, (n_k,).
            pk_arr: $\ln P$ if `is_logp`, else $P$, (n_a, n_k).
            is_logp: Whether `pk_arr` holds $\ln P$.
            extrap_order_lok: Order of the extrapolation in $\ln k$ below the table: 0, 1 or 2.
            extrap_order_hik: Order above it: 0, 1 or 2.
        """
        if extrap_order_lok not in ORDERS or extrap_order_hik not in ORDERS:
            raise ValueError("extrap_order_lok and extrap_order_hik must be 0, 1 or 2")
        self.a = jnp.asarray(a_arr, dtype=float)
        self.ln_k = jnp.asarray(lk_arr, dtype=float)
        self.values = jnp.asarray(pk_arr, dtype=float)
        self.is_logp, self.extrap_order_lok, self.extrap_order_hik = bool(is_logp), extrap_order_lok, extrap_order_hik

    def __check_init__(self):
        if self.values.shape != (len(self.a), len(self.ln_k)):
            raise ValueError(
                f"pk_arr must have shape (n_a, n_k) = ({len(self.a)}, {len(self.ln_k)}), not {self.values.shape}"
            )
        for name, grid in (("a_arr", self.a), ("lk_arr", self.ln_k)):
            if not isinstance(grid, jax.core.Tracer) and len(grid) > 1 and np.any(np.diff(np.asarray(grid)) <= 0):
                raise ValueError(f"{name} must be increasing")

    def _at(self, ln_k, a):
        """The table at a (n_a,) and ln k (n,), shape (n_a, n): interpolated, extrapolated in ln k."""
        rows = _spline_along(self.a, self.values, jnp.clip(a, self.a[0], self.a[-1]))  # (n_a, n_k_table)
        result = _spline_along(self.ln_k, rows.T, jnp.clip(ln_k, self.ln_k[0], self.ln_k[-1])).T
        slopes = _natural_end_slopes(self.ln_k, rows)
        for end, order in ((0, self.extrap_order_lok), (-1, self.extrap_order_hik)):
            beyond = ln_k < self.ln_k[0] if end == 0 else ln_k > self.ln_k[-1]
            step = jnp.where(beyond, ln_k - self.ln_k[end], 0.0)[None, :]
            # orders 1 and 2 alike: the natural spline's curvature at its ends is zero, as in CCL
            series = rows[:, end, None] + (slopes[0 if end == 0 else 1][:, None] * step if order >= 1 else 0.0)
            result = jnp.where(beyond[None, :], series, result)
        return result

    def _power(self, ln_k, a, cosmo):
        values = self._at(ln_k, a)
        p = jnp.exp(values) if self.is_logp else values
        if cosmo is None:
            return p
        early = a < self.a[0]
        growth = cosmo._growth(1 / a - 1) / cosmo._growth(jnp.atleast_1d(1 / self.a[0] - 1))[0]  # CCL's
        return p * jnp.where(early, growth**2, 1.0)[:, None]

    @classmethod
    def from_function(cls, pkfunc, *, is_logp=True, spline_params=None, extrap_order_lok=1, extrap_order_hik=2):
        r"""CCL's: a table of `pkfunc(k, a)` (k in $\mathrm{Mpc}^{-1}$, a number a, $\mathrm{Mpc}^3$) on CCL's
        sampling of $a$ and $\ln k$ (`get_pk_spline_a`, `get_pk_spline_lk`)."""

        a, lk = get_pk_spline_a(spline_params=spline_params), get_pk_spline_lk(spline_params=spline_params)
        p = jnp.stack([jnp.asarray(pkfunc(k=np.exp(lk), a=x), dtype=float) for x in a])  # by keyword, as CCL
        return cls(
            a_arr=a,
            lk_arr=lk,
            pk_arr=jnp.log(p) if is_logp else p,
            is_logp=is_logp,
            extrap_order_lok=extrap_order_lok,
            extrap_order_hik=extrap_order_hik,
        )

    @classmethod
    def from_model(cls, cosmo, model):
        r"""CCL's: the linear spectrum of `cosmo` with the transfer function `model` (`"bbks"`, `"eisenstein_hu"`,
        `"eisenstein_hu_nowiggles"`, `"emulator"`), as a table on CCL's sampling."""
        from boltzemu.cosmology import Cosmology  # noqa: PLC0415

        other = Cosmology(**{**cosmo.to_dict(), "transfer_function": model})
        return cls.from_function(lambda k, a: other.linear_matter_power(k, a))

    def get_spline_arrays(self):
        r"""CCL's: (a, $\ln k$, $P$), the spectrum itself (not its logarithm)."""
        return self.a, self.ln_k, jnp.exp(self.values) if self.is_logp else self.values

    def copy(self):
        """CCL's: a copy (tables are immutable here: the same object serves)."""
        return self

    # CCL's arithmetic: the result on the first operand's grid, interpolated in ln P where it is positive. A second
    # table must cover the first's range (CCL forbids extrapolating it); on another grid it is evaluated on the
    # first's.

    def _operands(self, other):
        a, ln_k, p = self.get_spline_arrays()
        if isinstance(other, Pk2D):
            if (
                other.a[0] > self.a[0]
                or other.a[-1] < self.a[-1]
                or other.ln_k[0] > self.ln_k[0]
                or other.ln_k[-1] < self.ln_k[-1]
            ):
                raise ValueError(
                    "The 2nd operand has its data defined over a smaller range than the 1st operand. "
                    "To avoid extrapolation, this operation is forbidden (as in CCL): swap the operands."
                )
            same = (
                other.a.shape == a.shape
                and other.ln_k.shape == ln_k.shape
                and bool(jnp.allclose(other.a, a))
                and bool(jnp.allclose(other.ln_k, ln_k))
            )
            return a, ln_k, p, other.get_spline_arrays()[2] if same else other.eval(jnp.exp(ln_k), a)
        if np.ndim(other) == 0:
            return a, ln_k, p, other
        return None

    def _table(self, a, ln_k, p):
        try:
            logp = bool(jnp.all(p > 0))
        except (jax.errors.ConcretizationTypeError, jax.errors.TracerBoolConversionError):
            logp = False  # traced: interpolated in P
        return Pk2D(
            a_arr=a,
            lk_arr=ln_k,
            pk_arr=jnp.log(p) if logp else p,
            is_logp=logp,
            extrap_order_lok=self.extrap_order_lok,
            extrap_order_hik=self.extrap_order_hik,
        )

    def __add__(self, other):
        """CCL's: the sum with a number or another `Pk2D`, on this table's grid."""
        operands = self._operands(other)
        if operands is None:
            return NotImplemented
        a, ln_k, p, q = operands
        return self._table(a, ln_k, p + q)

    def __mul__(self, other):
        """CCL's: the product with a number or another `Pk2D`, on this table's grid."""
        operands = self._operands(other)
        if operands is None:
            return NotImplemented
        a, ln_k, p, q = operands
        return self._table(a, ln_k, p * q)

    def __pow__(self, exponent):
        """CCL's: the table to a power (a number)."""
        if np.ndim(exponent) != 0 or isinstance(exponent, Pk2D):
            raise TypeError("Exponentiation of Pk2D is only defined for floats and ints.")
        a, ln_k, p = self.get_spline_arrays()
        return self._table(a, ln_k, p**exponent)

    __radd__ = __add__
    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-1) * other

    def __rsub__(self, other):
        return other + (-1) * self

    def __truediv__(self, other):
        return self * other ** (-1)

    def __rtruediv__(self, other):
        return other * self ** (-1)

    def apply_halofit(self, cosmo):
        r"""CCL's: halofit applied to this table as the linear spectrum of `cosmo`, on the same grid."""

        from boltzemu.backends.nonlinear import halofit  # noqa: PLC0415
        from boltzemu.jaxccl.calculator import TabulatedPower  # noqa: PLC0415

        with warnings.catch_warnings():  # the table in a static field: fine (jaxccl.calculator)
            warnings.filterwarnings("ignore", message="A JAX array is being set as static")
            linear = cosmo._with(transfer_function=TabulatedPower(self), matter="total")
        z = 1 / self.a - 1
        k = jnp.exp(self.ln_k)
        one = jax.jit(lambda zz: halofit.nonlinear_power(linear, k, zz[None])[0])  # one redshift, compiled once
        p = jnp.stack([one(zz) for zz in jnp.asarray(z)])
        return Pk2D(
            a_arr=self.a,
            lk_arr=self.ln_k,
            pk_arr=jnp.log(p),
            is_logp=True,
            extrap_order_lok=self.extrap_order_lok,
            extrap_order_hik=self.extrap_order_hik,
        )

    def eval(self, k: ArrayLike, a: ArrayLike, cosmo=None):
        r"""$P(k, a)$ in $\mathrm{Mpc}^3$, CCL's way round; shape (n_a, *k.shape) for arrays.

        Args:
            k: Wavenumbers, $\mathrm{Mpc}^{-1}$ (a number or an array).
            a: Scale factors (a number or an array).
            cosmo: The cosmology whose growth factor scales the spectrum before the earliest scale factor; without
                it, such a scale factor is refused.

        Returns:
            $P(k, a)$, shaped as CCL's: (n_a, n_k) for arrays, without the axis of a number.
        """
        k_in, a_in = jnp.asarray(k, dtype=float), jnp.asarray(a, dtype=float)
        a_flat = jnp.atleast_1d(a_in)
        if (
            cosmo is None
            and not isinstance(a_flat, jax.core.Tracer)
            and np.any(np.asarray(a_flat) < np.asarray(self.a[0]) * (1 - 1e-12))
        ):
            raise ValueError(
                f"a = {float(np.min(np.asarray(a_flat))):g} is before the table (a >= "
                f"{float(self.a[0]):g}): pass a cosmology to scale it with the growth factor"
            )
        p = self._power(jnp.log(k_in).ravel(), a_flat, cosmo).reshape(a_flat.shape + k_in.shape)
        return p[0] if a_in.ndim == 0 else p

    def __call__(self, k: ArrayLike, a: ArrayLike, cosmo=None):
        r"""$P(k, a)$ as CCL's `pk(k, a, cosmo=None)`: `eval`."""
        return self.eval(k, a, cosmo)
