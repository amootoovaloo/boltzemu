"""An emulator's network: its input parameters -> standardised PCA coefficients of the target y.

One network per model of priors.EMULATOR_MODELS ("lcdm": 3 inputs, "nu": 4, "nu_w": 5, "nu_w0wa": 6),
stored in weights/emulator/<model>/.

The target (emulator/data.py) is a table over species (with massive neutrinos: cold dark matter and
baryons, and all matter), redshift and k, flattened for the PCA: each PCA basis vector is a whole
(species, z, k) table, so the network has one output per component. Inputs are scaled to [-1, 1] over
priors.EMULATOR_RANGES. The loss is the mean squared error of the reconstructed table, so every entry
counts equally; since the components are orthonormal, it equals the scale-weighted squared error of
the coefficients divided by the table size, plus the (constant) compression error, and is computed
that way: the training table itself is never needed, only its coefficients. Training: Adam (on
the full training set, or on random mini-batches of batch_size cosmologies), then L-BFGS on the full
training set (it needs the same loss from one step to the next), starting from the best Adam weights.
Each stage stops early once the validation error stops improving (training.EarlyStopping); the
network with the lowest validation error is returned. Settings: config.EmulatorConfig. The network,
the PCA arrays, the grids and the configuration of the run are stored together.
"""

import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from boltzemu.emulation.config import EmulatorConfig, EmulatorRun
from boltzemu.emulation.training import EarlyStopping
from boltzemu.paths import EMULATOR_WEIGHTS
from boltzemu.priors import EMULATOR_MODELS, EMULATOR_RANGES


def scale_inputs(model, params):
    names = EMULATOR_MODELS[model]
    lo = jnp.array([EMULATOR_RANGES[p][0] for p in names])
    hi = jnp.array([EMULATOR_RANGES[p][1] for p in names])
    return 2 * (params - lo) / (hi - lo) - 1


def make_network(model, n_components, width, depth, key):
    return eqx.nn.MLP(in_size=len(EMULATOR_MODELS[model]), out_size=n_components, width_size=width,
                      depth=depth, activation=jax.nn.tanh, key=key)


def predict(model, network, pca_arrays, params):
    """Emulated y, flattened over the (species, z, k) table, for an array of parameter sets (n, n_inputs)."""
    coefficients = jax.vmap(network)(scale_inputs(model, jnp.atleast_2d(params)))
    return pca_arrays["mean"] + (coefficients * pca_arrays["scale"]) @ pca_arrays["components"]


def train(model, params, coefficients, pca_arrays, params_val, y_val, config=EmulatorConfig()):
    """Fit the network to the standardised PCA coefficients of the training set (PCA.encode); returns
    the network with the lowest validation error (largest error over the validation table y_val), and
    the history. The training loss is the mean squared error of the reconstructed table, without the
    compression error.

    config.batch_size: None for full-batch Adam, or the number of cosmologies per Adam step (drawn at
    random without replacement at every step). The history records the full-batch training loss either
    way, every config.early_stopping.validation_every steps."""
    seed, log_every, every = config.seed, config.log_every, config.early_stopping.validation_every
    pca = {name: jnp.asarray(v) for name, v in pca_arrays.items()}
    params, y, params_val, y_val = (jnp.asarray(v) for v in (params, coefficients, params_val, y_val))
    network = make_network(model, pca["components"].shape[0], config.width, config.depth, jax.random.PRNGKey(seed))
    weights, static = eqx.partition(network, eqx.is_array)
    weight = pca["scale"] ** 2 / pca["components"].shape[1]         # coefficient error -> table error

    def batch_loss(weights, batch_params, batch_coefficients):
        predicted = jax.vmap(eqx.combine(weights, static))(scale_inputs(model, batch_params))
        return jnp.mean(jnp.sum(weight * (predicted - batch_coefficients) ** 2, axis=1))

    def loss(weights):
        return batch_loss(weights, params, y)

    full_loss = jax.jit(loss)

    @jax.jit
    def validation(weights):
        return jnp.max(jnp.abs(predict(model, eqx.combine(weights, static), pca, params_val) - y_val))

    history, stopper = [], EarlyStopping(config.early_stopping)

    def check(i, value, weights, stage):
        """Validate every `every` steps; returns True when the stage should stop."""
        if i % every:
            return False
        v = float(validation(weights))
        history.append((stage, i, float(value), v))
        stopper.update(v, weights)
        if log_every and i % log_every == 0:
            print(f"  {stage:5s} {i:6d}  train rms {np.sqrt(float(value)):.2e}  validation max {v:.2e}", flush=True)
        if stopper.should_stop():
            print(f"  {stage:5s} {i:6d}  early stop: no {100 * stopper.min_improvement:g}% improvement in "
                  f"{stopper.patience} checks "
                  f"(best validation max {stopper.best_error:.2e})", flush=True)
            return True
        return False

    adam_steps = config.adam_steps
    adam = optax.adam(optax.cosine_decay_schedule(config.learning_rate, max(adam_steps, 1),
                                                  alpha=config.final_learning_rate_fraction))
    state = adam.init(weights)
    n_train = params.shape[0]
    batch = n_train if config.batch_size is None else min(config.batch_size, n_train)

    @jax.jit
    def adam_step(weights, state, key):
        index = jax.random.choice(key, n_train, (batch,), replace=False) if batch < n_train else jnp.arange(n_train)
        value, grad = jax.value_and_grad(batch_loss)(weights, params[index], y[index])
        updates, state = adam.update(grad, state, weights)
        return optax.apply_updates(weights, updates), state, value

    keys = jax.random.split(jax.random.PRNGKey(seed + 1), adam_steps)
    for i in range(adam_steps):
        weights, state, value = adam_step(weights, state, keys[i])
        if i % every == 0 and batch < n_train:
            value = full_loss(weights)                  # report the full-batch loss, not the batch's
        if check(i, value, weights, "adam"):
            break

    # L-BFGS starts from the best weights so far
    weights = weights if stopper.best_weights is None else stopper.best_weights
    stopper.reset()
    lbfgs = optax.lbfgs(memory_size=config.lbfgs_memory)
    state = lbfgs.init(weights)
    value_and_grad = optax.value_and_grad_from_state(loss)

    @jax.jit
    def lbfgs_step(weights, state):
        value, grad = value_and_grad(weights, state=state)
        updates, state = lbfgs.update(grad, state, weights, value=value, grad=grad, value_fn=loss)
        return optax.apply_updates(weights, updates), state, value

    for i in range(config.lbfgs_steps):
        weights, state, value = lbfgs_step(weights, state)
        if check(i, value, weights, "lbfgs"):
            break
    best = weights if stopper.best_weights is None else stopper.best_weights
    return eqx.combine(best, static), history


def save(model, network, pca_arrays, k, z, species, run=EmulatorRun()):
    """Store the network, the PCA arrays with the grids, and the settings: the box, the species of the
    table, the network's shape, and the configuration of the run that produced it."""
    path = EMULATOR_WEIGHTS / model
    path.mkdir(parents=True, exist_ok=True)
    eqx.tree_serialise_leaves(path / "network.eqx", network)
    np.savez(path / "pca.npz", k=k, z=z, **pca_arrays)
    (path / "settings.json").write_text(json.dumps(dict(
        model=model, parameters=EMULATOR_MODELS[model], species=[str(name) for name in species],
        ranges={p: EMULATOR_RANGES[p] for p in EMULATOR_MODELS[model]},
        width=run.emulator.width, depth=run.emulator.depth, n_components=int(pca_arrays["components"].shape[0]),
        config=run.model_dump(mode="json")), indent=2))


def load(model):
    """The network, the PCA arrays (with the k and z grids) and the settings (with the species) of one emulator.

    Refuses an emulator trained on another box than priors.py now implies."""
    path = EMULATOR_WEIGHTS / model
    settings = json.loads((path / "settings.json").read_text())
    expected = {p: tuple(EMULATOR_RANGES[p]) for p in EMULATOR_MODELS[model]}
    if {p: tuple(r) for p, r in settings["ranges"].items()} != expected:
        raise ValueError(f"the stored '{model}' emulator was trained on {settings['ranges']}, but priors.py now "
                         f"implies {expected}: regenerate the data and retrain (scripts/)")
    arrays = {name: jnp.asarray(v) for name, v in np.load(path / "pca.npz").items()}
    network = eqx.tree_deserialise_leaves(path / "network.eqx",
                                          make_network(model, settings["n_components"], settings["width"],
                                                       settings["depth"], jax.random.PRNGKey(0)))
    return network, arrays, settings
