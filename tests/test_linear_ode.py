"""The solution of linear equations by products of matrices is that of the Runge-Kutta steps taken in order."""

import jax
import jax.numpy as jnp
import numpy as np

from boltzemu import linear_ode


def in_order(rhs, y0, x):
    """The reference: fourth-order Runge-Kutta, one step after another."""
    step = x[1] - x[0]

    def one(y, at):
        k1 = rhs(at, y)
        k2 = rhs(at + step / 2, y + step / 2 * k1)
        k3 = rhs(at + step / 2, y + step / 2 * k2)
        k4 = rhs(at + step, y + step * k3)
        new = y + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return new, new

    return jnp.concatenate([y0[None], jax.lax.scan(one, y0, x[:-1])[1]])


def growth(solver, omega_m, steps=1001):
    """The growth of matter with a cosmological constant and radiation, from a = 1e-6 to 1."""

    def rhs(x, y):
        a = jnp.exp(x)
        matter, radiation, dark = omega_m * a**-3, 1e-4 * a**-4, 1 - omega_m
        e2 = matter + radiation + dark
        return jnp.stack([y[1], (-2 + (1.5 * matter + 2 * radiation) / e2) * y[1] + 1.5 * matter / e2 * y[0]])

    a_eq = 1e-4 / omega_m
    return solver(rhs, jnp.stack([1e-6 + 2 * a_eq / 3, jnp.asarray(1e-6)]), jnp.linspace(np.log(1e-6), 0.0, steps))


def test_the_steps_taken_in_order():
    for steps in (2, 3, 1000, 1001):
        found, expected = growth(linear_ode.trajectory, 0.3, steps), growth(in_order, 0.3, steps)
        assert found.shape == (steps, 2)
        assert np.allclose(found, expected, rtol=1e-11, atol=0)


def test_derivatives():
    for derivative in (jax.jacfwd, jax.jacrev):
        found, expected = (derivative(lambda m: growth(s, m)[-1])(0.3) for s in (linear_ode.trajectory, in_order))
        assert np.allclose(found, expected, rtol=1e-10, atol=0)


def test_an_exact_solution():
    """y'' = -y from (0, 1): the sine and the cosine."""
    x = jnp.linspace(0.0, 3.0, 301)
    ys = linear_ode.trajectory(lambda _, y: jnp.stack([y[1], -y[0]]), jnp.array([0.0, 1.0]), x)
    assert np.allclose(ys, jnp.stack([jnp.sin(x), jnp.cos(x)], axis=1), rtol=0, atol=1e-9)
