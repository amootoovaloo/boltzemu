"""Compiled functions that are found again: what a call outside `jax.jit` needs so as not to compile anew each time.

`eqx.filter_jit` traces arrays and keys its cache on everything else by value. A cosmology keeps its parameters as
Python floats (`jax.jit` traces them, so derivatives in them work): keyed by value, a new value would compile the
function again. `traced_floats` turns those floats into arrays, so that one compiled function serves every value.
"""

import equinox as eqx
import jax
import jax.numpy as jnp


def traced_floats(tree):
    """tree with its Python floats (not bools, not static fields) as arrays."""
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x) if type(x) is float else x, tree)


def jit(function):
    """`eqx.filter_jit` of function, its arguments' Python floats traced (`traced_floats`)."""
    compiled = eqx.filter_jit(function)

    def call(*args, **kwargs):
        return compiled(*traced_floats(args), **traced_floats(kwargs))

    call.__wrapped__ = function
    call.__doc__ = function.__doc__
    call.__name__ = function.__name__
    return call
