"""Network architectures (Equinox): MLPs taking coordinates and cosmological parameters."""

import equinox as eqx
import jax


def mlp(in_size, width, depth, key):
    """A tanh MLP with a scalar output; inputs are expected to lie in [-1, 1]."""
    return eqx.nn.MLP(in_size=in_size, out_size="scalar", width_size=width, depth=depth,
                      activation=jax.nn.tanh, key=key)
