"""Loading the networks of an emulator set (built by `emulator.build`): a table emulator (core.table) per model and
per correction, on the (species, z, k) table of y = ln[T / T_EH] - ln[D / D0], with D CCL's growth.

A component is one folder of its set, <set>/transfer/<model>/ or <set>/corrections/<name>/: network.eqx, pca.npz
(with the k and z grids) and description.json (core.description: its parameters, the box it was trained on, the
species of the table, the network's shape, the conventions, the growth and the configuration of the run). Evaluation
takes its box from the description.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.emulator.core import description as descriptions, table


def predict_at(description, network, pca_arrays, params, species, k, z):
    """Emulated y of one species (its index) for one parameter set (n_inputs,), linear in ln k and in z between the
    points of the table, at k (n_k,) and z (n_z,): (n_z, n_k).

    The table is a sum over the PCA components, and the interpolation can be done on the components: for a few
    redshifts, only their rows of the table are ever computed, by far the largest part of the work.
    """
    grid_k, grid_z = pca_arrays["k"], pca_arrays["z"]
    weights = table.coefficients(description["parameters"], description["ranges"], network, pca_arrays, params)[0]
    shape = (-1, len(grid_z), len(grid_k))  # the first axis: the species
    mean = pca_arrays["mean"].reshape(shape)[species]
    components = pca_arrays["components"].reshape((len(weights), *shape))[:, species]

    def in_k(rows):
        return jax.vmap(lambda row: jnp.interp(jnp.log(k), jnp.log(grid_k), row))(rows)

    if 2 * len(z) >= len(grid_z):
        rows = in_k(mean + jnp.tensordot(weights, components, axes=1))
        return jax.vmap(lambda column: jnp.interp(z, grid_z, column), in_axes=1, out_axes=1)(rows)
    below = jnp.clip(jnp.searchsorted(grid_z, z, side="right") - 1, 0, len(grid_z) - 2)
    above = (jnp.clip((z - grid_z[below]) / (grid_z[below + 1] - grid_z[below]), 0.0, 1.0))[:, None]

    def at_z(values):
        return (1 - above) * values[..., below, :] + above * values[..., below + 1, :]

    return in_k(at_z(mean) + jnp.tensordot(weights, at_z(components), axes=1))


def load(folder):
    """The network, the PCA arrays (with the k and z grids) and the description of the model in folder;
    refuses one trained with other conventions than boltzemu's now."""
    folder = Path(folder)
    description = descriptions.read(folder)
    if description["kind"] != "transfer":
        raise ValueError(f"{folder} holds a {description['kind']} emulator, not a transfer emulator")
    descriptions.check_conventions(description, folder)
    arrays = {name: jnp.asarray(v, dtype=float) for name, v in np.load(folder / "pca.npz").items()}
    skeleton = table.make_network(
        len(description["parameters"]),
        description["n_components"],
        description["width"],
        description["depth"],
        jax.random.PRNGKey(0),
    )
    return eqx.tree_deserialise_leaves(folder / "network.eqx", skeleton), arrays, description


def load_correction(folder):
    """The network, the PCA arrays (with the grids) and the description of a correction of a set (emulator.build)
    in folder; refuses one trained with other conventions than boltzemu's now."""
    folder = Path(folder)
    description = descriptions.read(folder)
    if description["kind"] != "correction":
        raise ValueError(f"{folder} holds a {description['kind']} emulator, not a correction")
    descriptions.check_conventions(description, folder)
    arrays = {key: jnp.asarray(v, dtype=float) for key, v in np.load(folder / "pca.npz").items()}
    skeleton = table.make_network(
        len(description["parameters"]),
        description["n_components"],
        description["width"],
        description["depth"],
        jax.random.PRNGKey(0),
    )
    return eqx.tree_deserialise_leaves(folder / "network.eqx", skeleton), arrays, description
