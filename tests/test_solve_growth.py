"""The growth equation is solved once for the spectra of a cosmology, and never reused where it does not hold."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.constants import GROWTH

K = np.geomspace(1e-3, 5.0, 12)
A = np.array([0.4, 0.7, 1.0])
PARAMETERS = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965)
Z = np.linspace(0.0, 2.0, 50)


def cosmology(**changes):
    return bp.Cosmology(**{**PARAMETERS, "sigma8": 0.81, "transfer_function": "eisenstein_hu", **changes})


def scans(jaxpr, length):
    """How many loops of this many steps a function runs, those of the functions it calls included."""
    count = 0
    for equation in jaxpr.eqns:
        count += equation.primitive.name == "scan" and equation.params["length"] == length
        for inner in jax.tree_util.tree_leaves(
            list(equation.params.values()), is_leaf=lambda x: hasattr(x, "eqns") or hasattr(x, "jaxpr")
        ):
            inner = getattr(inner, "jaxpr", inner)
            if hasattr(inner, "eqns"):
                count += scans(inner, length)
    return count


def shear(cosmo):
    tracer = bp.WeakLensingTracer(cosmo, dndz=(Z, np.exp(-(((Z - 0.8) / 0.3) ** 2))), ia_bias=(Z, np.ones_like(Z)))
    return bp.angular_cl(cosmo, tracer, tracer, np.array([100.0, 1000.0]))


@pytest.mark.parametrize(
    "function",
    [
        lambda cosmo: cosmo.linear_matter_power(K, A),
        lambda cosmo: cosmo.nonlin_matter_power(K, A),
        shear,
    ],
    ids=["linear", "nonlinear", "shear"],
)
@pytest.mark.parametrize("settings", [{}, {"m_nu": 0.06}, {"m_nu": 0.06, "matter_power_spectrum": "hmcode2020"}])
def test_one_solution_for_each_call(function, settings):
    jaxpr = jax.make_jaxpr(lambda h: function(cosmology(h=h, **settings)))(0.67).jaxpr
    assert scans(jaxpr, GROWTH.ode_steps) == 1


def test_the_same_spectra_from_a_shared_solution():
    cosmo = cosmology(m_nu=0.06)
    shared = cosmo.solve_growth()
    assert cosmo._solved is None  # the original is left alone
    assert shared.solve_growth() is shared
    for matter in ("cb", "total"):
        for name in ("linear_matter_power", "nonlin_matter_power"):
            expected = getattr(cosmo.with_matter(matter), name)(K, A)
            assert np.allclose(getattr(shared.with_matter(matter), name)(K, A), expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize("changes", [{"h": 0.7}, {"Omega_k": 0.05}, {"w0": -0.9}, {"m_nu": 0.1}])
def test_a_changed_background_is_solved_again(changes):
    changed = cosmology(m_nu=0.06).solve_growth()._with(**changes)
    expected = cosmology(**{"m_nu": 0.06, **changes})
    assert changed._solved is None
    assert np.allclose(changed.growth_factor_unnorm(A), expected.growth_factor_unnorm(A), rtol=1e-13, atol=0)


def test_jax_does_not_carry_the_solution():
    """Derivatives in a solved cosmology, and changes of its parameters by JAX, count the growth."""
    cosmo = cosmology()
    shared = cosmo.solve_growth()

    def amplitude(c):
        return jnp.sum(jnp.log(c.linear_matter_power(K, A)))

    for expected, found in zip(
        jax.tree.leaves(jax.grad(amplitude)(cosmo)), jax.tree.leaves(jax.grad(amplitude)(shared))
    ):
        assert np.allclose(found, expected, rtol=1e-12, atol=0)
    doubled = jax.tree.map(lambda x: 1.1 * x, shared)
    assert doubled._solved is None
    assert jax.jit(lambda c: c._solved is None)(shared)

    def of_h(h):
        return amplitude(cosmology(h=h).solve_growth())

    h = jnp.array([0.6, 0.67, 0.74])
    each = jnp.stack([jax.grad(of_h)(x) for x in h])
    assert np.allclose(jax.vmap(jax.grad(of_h))(h), each, rtol=1e-10, atol=0)
    step = 1e-4
    difference = (of_h(0.67 + step) - of_h(0.67 - step)) / (2 * step)
    assert np.allclose(each[1], difference, rtol=1e-5, atol=0)
