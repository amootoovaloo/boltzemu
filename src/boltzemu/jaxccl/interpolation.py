"""Cubic interpolation on a grid of any spacing, in JAX."""

import jax.numpy as jnp


def cubic(x, xp, table):
    """table (n_xp, ...) interpolated along its first axis at x (n_x,): the cubic through the four nearest points
    (linear with fewer than four), constant beyond the ends."""
    x = jnp.clip(x, xp[0], xp[-1])
    order = 4 if len(xp) >= 4 else min(2, len(xp))
    first = jnp.clip(jnp.searchsorted(xp, x, side="right") - order // 2, 0, len(xp) - order)
    nodes = first[:, None] + jnp.arange(order)[None, :]
    points = xp[nodes]                                                              # (n_x, order)
    total = 0.0
    for i in range(order):
        weight = jnp.ones_like(x)
        for j in range(order):
            if j != i:
                weight = weight * (x - points[:, j]) / (points[:, i] - points[:, j])
        total = total + weight.reshape((-1,) + (1,) * (table.ndim - 1)) * table[nodes[:, i]]
    return total
