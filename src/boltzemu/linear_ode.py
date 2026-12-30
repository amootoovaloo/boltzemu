r"""Linear differential equations of two variables, solved without stepping through them one step at a time.

The growth equations have the form $y' = A(x)\, y$, with $y$ of two components. A Runge-Kutta step of such an equation
multiplies $y$ by a $2 \times 2$ matrix,

$$
y_{i+1} = M_i\, y_i, \qquad y_{i+1} = M_i M_{i-1} \cdots M_0\, y_0,
$$

so the matrices of all the steps are computed at once, and then their products, of two, of four, of eight: about
$\log_2 n$ rounds for $n$ steps. The result is that of the steps taken in order, to rounding. A GPU, which is fast at
many operations at once and slow at many in a row, needs this; a CPU is as fast either way.
"""

import jax
import jax.numpy as jnp
import numpy as np


def _product(p, q):
    """The product p q of 2x2 matrices, each a tuple of its elements by rows (arrays of any one shape)."""
    a, b, c, d = p
    e, f, g, h = q
    return a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h


def _identity_plus(factor, p):
    """1 + factor p."""
    a, b, c, d = p
    return 1 + factor * a, factor * b, factor * c, 1 + factor * d


def _matrix(rhs, x):
    """The elements of A(x) at each x, from the right-hand side of y' = A(x) y."""
    columns = jax.vmap(lambda at: (rhs(at, jnp.array([1.0, 0.0])), rhs(at, jnp.array([0.0, 1.0]))))(x)
    return columns[0][:, 0], columns[1][:, 0], columns[0][:, 1], columns[1][:, 1]


def _cumulative(steps):
    """The products M_i ... M_0 of the matrices of the steps, for every i.

    Each round doubles how many matrices the product at i holds: it takes that of the last 2^r and multiplies it by
    the one 2^r places before. One loop over the rounds, all of the same shape, is quick to compile.
    """
    n = len(steps[0])
    place = jnp.arange(n)

    def double(products, shift):
        inside = place >= shift  # the others already hold every matrix from the first one
        before = jnp.maximum(place - shift, 0)
        earlier = tuple(jnp.where(inside, p[before], one) for p, one in zip(products, (1.0, 0.0, 0.0, 1.0)))
        return _product(products, earlier), None

    shifts = 2 ** np.arange(int(np.ceil(np.log2(n))))
    return jax.lax.scan(double, steps, jnp.asarray(shifts))[0]


def trajectory(rhs, y0, x):
    """The solution of y' = rhs(x, y), linear in y, by fourth-order Runge-Kutta steps.

    Args:
        rhs: The right-hand side, a function of a number x and of y, (2,).
        y0: y at the first x, (2,).
        x: The points, uniformly spaced.

    Returns:
        y at every x, (len(x), 2).
    """
    step = x[1] - x[0]
    begin, middle, end = (_matrix(rhs, x[:-1] + shift) for shift in (0.0, step / 2, step))
    k1 = begin
    k2 = _product(middle, _identity_plus(step / 2, k1))
    k3 = _product(middle, _identity_plus(step / 2, k2))
    k4 = _product(end, _identity_plus(step, k3))
    steps = _identity_plus(step / 6, tuple(p + 2 * q + 2 * r + s for p, q, r, s in zip(k1, k2, k3, k4)))
    a, b, c, d = _cumulative(steps)
    ys = jnp.stack([a * y0[0] + b * y0[1], c * y0[0] + d * y0[1]], axis=-1)
    return jnp.concatenate([y0[None], ys])
