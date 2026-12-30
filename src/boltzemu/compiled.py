"""Compiled functions that are found again: what a call outside `jax.jit` needs so as not to compile anew each time.

`eqx.filter_jit` traces arrays and keys its cache on everything else by value. A cosmology keeps its parameters as
Python floats (`jax.jit` traces them, so derivatives in them work): keyed by value, a new value would compile the
function again. `traced_floats` turns those floats into arrays, so that one compiled function serves every value.

`jit` compiles a function so; `each_a` runs a kernel at each scale factor of an array, compiled once, with the
objects it is given shared by identity (the halo model's integrals rely on it).
"""

import dataclasses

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


@dataclasses.dataclass(frozen=True)
class _Ref:
    """The place of an object in the pool of `each_a`."""

    index: int


def _share(tree, pool, seen):
    """tree with each object (anything but containers, None and Python numbers and strings) replaced by its _Ref
    in pool, the same object by the same _Ref."""
    if isinstance(tree, (tuple, list)):
        return type(tree)(_share(x, pool, seen) for x in tree)
    if tree is None or isinstance(tree, (bool, int, float, str)):
        return tree
    if id(tree) not in seen:
        seen[id(tree)] = len(pool)
        pool.append(tree)
    return _Ref(seen[id(tree)])


def _unshare(tree, pool):
    if isinstance(tree, (tuple, list)):
        return type(tree)(_unshare(x, pool) for x in tree)
    return pool[tree.index] if isinstance(tree, _Ref) else tree


@eqx.filter_jit
def _mapped(kernel, a, layout, pool, batch):
    # a cosmology solves its growth and its amplitude here, once for every scale factor of the loop
    pool = tuple(value.solve_growth() if hasattr(value, "solve_growth") else value for value in pool)
    operands = _unshare(layout, pool)
    if a.ndim == 0:
        return kernel(a, *operands)
    batch = min(batch, max(a.shape[0], 1))
    return jax.lax.map(lambda value: kernel(value, *operands), a, batch_size=batch)


def each_a(kernel, a, *operands, batch=1):
    """kernel(a, *operands) for a number a, or for each a of an array (stacked along a first axis), run as a loop
    (jax.lax.map) over batches of `batch` scale factors, which keeps the memory of a few at a time. A light
    kernel runs faster in batches (`HALOS.a_batch`); a heavy one, such as the 2- and 3-halo trispectra, is
    fastest one scale factor at a time.

    kernel is a function of the module (not a closure) and the operands are passed to it: their arrays and Python
    floats are traced and the rest compared by value (`traced_floats`), so that a second call, with a new
    cosmology or new profiles of the same kinds, reuses the compiled function. An object given twice is the same
    object inside (the halo integrals are shared by identity, `pk_4pt._HaloIntegrals`).
    """
    pool = []
    layout = _share(operands, pool, {})
    return _mapped(kernel, jnp.asarray(a, dtype=float), layout, traced_floats(tuple(pool)), batch)
