"""Interpolation on grids of any spacing, in JAX: shared by the backends, the emulators and the CCL port."""

import jax
import jax.numpy as jnp
import numpy as np


def trapezoid_weights(x):
    """The weights w of the trapezoid rule on a fixed grid x (NumPy): the integral of f is the sum of w f(x)."""
    steps = np.diff(np.asarray(x))
    return 0.5 * (np.pad(steps, (0, 1)) + np.pad(steps, (1, 0)))


def cubic(x, xp, table):
    """table (n_xp, ...) interpolated along its first axis at x (n_x,): the cubic through the four nearest points
    (linear with fewer than four), constant beyond the ends."""
    x = jnp.clip(x, xp[0], xp[-1])
    order = 4 if len(xp) >= 4 else min(2, len(xp))
    first = jnp.clip(jnp.searchsorted(xp, x, side="right") - order // 2, 0, len(xp) - order)
    nodes = first[:, None] + jnp.arange(order)[None, :]
    points = xp[nodes]  # (n_x, order)
    total = 0.0
    for i in range(order):
        weight = jnp.ones_like(x)
        for j in range(order):
            if j != i:
                weight = weight * (x - points[:, j]) / (points[:, i] - points[:, j])
        total = total + weight.reshape((-1,) + (1,) * (table.ndim - 1)) * table[nodes[:, i]]
    return total


def linear_extrapolated(x, xp, fp):
    """Linear interpolation of fp(xp) at x, continued linearly beyond both ends."""
    inside = jnp.interp(x, xp, fp)
    low = fp[0] + (x - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0])
    high = fp[-1] + (x - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
    return jnp.where(x < xp[0], low, jnp.where(x > xp[-1], high, inside))


def second_derivatives(x, y, ends):
    """The second derivatives of the cubic spline through (x, y): ends "natural" or "not-a-knot"."""
    n = len(x)
    h = jnp.diff(x)
    rows = jnp.zeros((n, n))
    rhs = jnp.zeros(n)
    i = jnp.arange(1, n - 1)
    rows = rows.at[i, i - 1].set(h[:-1]).at[i, i].set(2 * (h[:-1] + h[1:])).at[i, i + 1].set(h[1:])
    slopes = jnp.diff(y) / h
    rhs = rhs.at[i].set(6 * (slopes[1:] - slopes[:-1]))
    if ends == "natural":
        rows = rows.at[0, 0].set(1.0).at[-1, -1].set(1.0)
    else:  # the third derivative continuous at the second and last-but-one nodes
        rows = rows.at[0, 0].set(-h[1]).at[0, 1].set(h[0] + h[1]).at[0, 2].set(-h[0])
        rows = rows.at[-1, -3].set(-h[-1]).at[-1, -2].set(h[-2] + h[-1]).at[-1, -1].set(-h[-2])
    return jnp.linalg.solve(rows, rhs)


def spline(x, y, m, x_new, derivative=False):
    """The cubic spline of second derivatives m through (x, y) at x_new (its end polynomials beyond the ends)."""
    j = jnp.clip(jnp.searchsorted(x, x_new) - 1, 0, len(x) - 2)
    h = x[j + 1] - x[j]
    a, b = x[j + 1] - x_new, x_new - x[j]
    if derivative:
        return (
            -m[j] * a**2 / (2 * h)
            + m[j + 1] * b**2 / (2 * h)
            - (y[j] / h - m[j] * h / 6)
            + (y[j + 1] / h - m[j + 1] * h / 6)
        )
    return (
        m[j] * a**3 / (6 * h)
        + m[j + 1] * b**3 / (6 * h)
        + (y[j] / h - m[j] * h / 6) * a
        + (y[j + 1] / h - m[j + 1] * h / 6) * b
    )


def akima(x, y, x_new):
    """Akima's interpolation through (x, y) at x_new (inside [x[0], x[-1]]), as GSL's `akima` (CCL's splines of
    tabulated backgrounds and growth) and scipy's `Akima1DInterpolator`: a cubic Hermite interpolant whose slope at
    each node weighs the two neighbouring secants by the change of the secants beyond them."""
    x, y, x_new = (jnp.asarray(v, dtype=float) for v in (x, y, x_new))
    h = jnp.diff(x)
    m = jnp.diff(y) / h
    m = jnp.concatenate(
        [jnp.stack([3 * m[0] - 2 * m[1], 2 * m[0] - m[1]]), m, jnp.stack([2 * m[-1] - m[-2], 3 * m[-1] - 2 * m[-2]])]
    )  # two more at each end
    w_left, w_right = jnp.abs(m[3:] - m[2:-1]), jnp.abs(m[1:-2] - m[:-3])
    total = w_left + w_right
    safe = jnp.where(total > 0, total, 1.0)
    slopes = jnp.where(total > 0, (w_left * m[1:-2] + w_right * m[2:-1]) / safe, 0.5 * (m[1:-2] + m[2:-1]))
    j = jnp.clip(jnp.searchsorted(x, x_new) - 1, 0, len(x) - 2)
    t = (x_new - x[j]) / h[j]
    return (
        (2 * t**3 - 3 * t**2 + 1) * y[j]
        + (t**3 - 2 * t**2 + t) * h[j] * slopes[j]
        + (-2 * t**3 + 3 * t**2) * y[j + 1]
        + (t**3 - t**2) * h[j] * slopes[j + 1]
    )


def natural_end_slopes(xp, rows):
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
