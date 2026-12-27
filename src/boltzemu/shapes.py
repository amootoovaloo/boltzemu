"""CCL's array shapes: an axis whose argument is a number is dropped from the result.

boltzemu computes on arrays of at least one dimension; CCL returns a number for a number. These helpers give back
CCL's shapes at the public boundary: `squeeze_numbers` for a result already computed, and three decorators for the
three kinds of public functions (of the scale factor, of the halo model's wavenumbers, of a profile's radii and
masses).
"""

import functools
import inspect

import jax.numpy as jnp
import numpy as np


def squeeze_numbers(values, *axes):
    """values with each axis whose argument is a number taken at index 0.

    Args:
        values: The result, with an axis for each argument.
        *axes: Pairs (argument, axis), the axis counted from the front (0, 1, ...) or from the back (-1, ...); the
            pairs are applied in order, so give the later axes first when counting from the front.
    """
    for argument, axis in axes:
        if np.ndim(argument) == 0:
            index = [slice(None)] * np.ndim(values)
            index[axis] = 0
            values = values[tuple(index)]
    return values


def of_a(values, a):
    """CCL's shape for a function of the scale factor: without the leading axis of a when a is a number."""
    return squeeze_numbers(values, (a, 0))


def of_k(k_axes):
    """Decorator for a function of (cosmo, hmc, k, a, ...) whose last k_axes axes are wavenumbers: those axes
    dropped when k is a number."""

    def wrap(function):
        @functools.wraps(function)
        def shaped(cosmo, hmc, k, a, *args, **kwargs):
            values = function(cosmo, hmc, k, a, *args, **kwargs)
            return squeeze_numbers(values, *[(k, -1)] * k_axes)

        return shaped

    return wrap


def of_profile(values, x, m):
    """CCL's shape for a profile's result of shape (n_M, n_x): the axis of a number (radius or mass) dropped."""
    return squeeze_numbers(values, (x, 1), (m, 0))


def profile_method(method):
    """Decorator for a profile's method(cosmo, x, M, ...), x the radii or wavenumbers: CCL's shapes, (n_M, n_x)
    with the axis of a number dropped (both for two numbers)."""
    signature = inspect.signature(method)
    x_name = list(signature.parameters)[2]

    @functools.wraps(method)
    def shaped(self, *args, **kwargs):
        # the method is given arrays, so that the shaped methods it calls keep both axes; the axes are dropped here
        bound = signature.bind(self, *args, **kwargs)
        x, mass = bound.arguments[x_name], bound.arguments["M"]
        bound.arguments[x_name], bound.arguments["M"] = (jnp.atleast_1d(jnp.asarray(v)) for v in (x, mass))
        return of_profile(method(*bound.args, **bound.kwargs), x, mass)

    return shaped
