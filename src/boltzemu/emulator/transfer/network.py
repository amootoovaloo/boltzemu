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


def predict(description, network, pca_arrays, params):
    """Emulated y, flattened over the (species, z, k) table, for an array of parameter sets (n, n_inputs), with
    the inputs and box of the emulator's description."""
    return table.predict(description["parameters"], description["ranges"], network, pca_arrays, params)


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
