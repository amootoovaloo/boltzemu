"""The transfer emulators of CLASS: a table emulator (core.table) per model, on the (species, z, k) table of
y = ln[T / T_EH] - ln[D / D0] (transfer/data.py).

One network per model of priors.EMULATOR_MODELS ("lcdm": 3 inputs, "nu": 4, "nu_w": 5, "nu_w0wa": 6). A model
is stored as one folder of a family, <set>/transfer/<model>/: network.eqx, pca.npz (with the k and z grids) and
description.json (core.description: its parameters, the box it was trained on, the species of the table, the
network's shape, the conventions and the configuration of the run). Training takes its box from priors.py
(the recipe); evaluation takes it from the description.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.emulator.core import description as descriptions, table
from boltzemu.emulator.core.config import EmulatorConfig, EmulatorRun
from boltzemu.emulator.core.priors import EMULATOR_MODELS, EMULATOR_RANGES
from boltzemu.emulator.core.registry import guard


def box(model):
    """The recipe's inputs and training box of a model (priors.py)."""
    names = list(EMULATOR_MODELS[model])
    return names, {p: EMULATOR_RANGES[p] for p in names}


def scale_inputs(model, params):
    """Parameters scaled to [-1, 1] over the recipe's box of the model."""
    return table.scale(*box(model), params)


def make_network(model, n_components, width, depth, key):
    return table.make_network(len(EMULATOR_MODELS[model]), n_components, width, depth, key)


def predict(description, network, pca_arrays, params):
    """Emulated y, flattened over the (species, z, k) table, for an array of parameter sets (n, n_inputs), with
    the inputs and box of the emulator's description."""
    return table.predict(description["parameters"], description["ranges"], network, pca_arrays, params)


def train(model, params, coefficients, pca_arrays, params_val, y_val, config=EmulatorConfig()):
    """Fit the network of a model on the recipe's box (core.table.fit)."""
    return table.fit(*box(model), params, coefficients, pca_arrays, params_val, y_val, config)


def save(folder, model, network, pca_arrays, k, z, species, run=EmulatorRun(), overwrite_default=False):
    """Store a model in the family folder (folder / model): the network, the PCA arrays with the grids, and its
    description. The shipped default set is refused unless overwrite_default."""
    path = Path(folder) / model
    guard(path, overwrite_default)
    path.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(path / "network.eqx", network)
    np.savez(path / "pca.npz", k=k, z=z, **pca_arrays)
    names, ranges = box(model)
    descriptions.write(path, dict(
        kind="transfer", model=model, parameters=names, species=[str(name) for name in species], ranges=ranges,
        width=run.emulator.width, depth=run.emulator.depth, n_components=int(pca_arrays["components"].shape[0]),
        conventions=descriptions.conventions("transfer"), provenance=descriptions.provenance(uses_class=True),
        config=run.model_dump(mode="json")))


def load(folder):
    """The network, the PCA arrays (with the k and z grids) and the description of the model in folder;
    refuses one trained with other conventions than boltzemu's now."""
    folder = Path(folder)
    description = descriptions.read(folder)
    if description["kind"] != "transfer":
        raise ValueError(f"{folder} holds a {description['kind']} emulator, not a transfer emulator")
    descriptions.check_conventions(description, folder)
    arrays = {name: jnp.asarray(v) for name, v in np.load(folder / "pca.npz").items()}
    skeleton = table.make_network(len(description["parameters"]), description["n_components"], description["width"],
                                  description["depth"], jax.random.PRNGKey(0))
    return eqx.tree_deserialise_leaves(folder / "network.eqx", skeleton), arrays, description


def load_correction(folder):
    """The network, the PCA arrays (with the grids) and the description of a correction (transfer.corrections)
    in folder; refuses one trained with other conventions than boltzemu's now."""
    folder = Path(folder)
    description = descriptions.read(folder)
    if description["kind"] != "correction":
        raise ValueError(f"{folder} holds a {description['kind']} emulator, not a correction")
    descriptions.check_conventions(description, folder)
    arrays = {key: jnp.asarray(v, dtype=float) for key, v in np.load(folder / "pca.npz").items()}
    skeleton = table.make_network(len(description["parameters"]), description["n_components"], description["width"],
                                  description["depth"], jax.random.PRNGKey(0))
    return eqx.tree_deserialise_leaves(folder / "network.eqx", skeleton), arrays, description
