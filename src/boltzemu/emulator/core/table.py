"""A table emulator: input parameters -> standardised PCA coefficients of a target table y.

The machinery of every emulator that learns a table on a grid (boltzemu's transfer function on (species,
z, k); anyone's ln P(k, z)). Each PCA basis vector is a whole flattened table, so the network has one
output per component. Inputs are scaled to [-1, 1] over the ranges given (the emulator's description at
run time, the recipe's box when training). The loss is the mean squared error of the reconstructed table,
so every entry counts equally; since the components are orthonormal, it equals the scale-weighted squared
error of the coefficients divided by the table size, plus the (constant) compression error, and is computed
that way: the training table itself is never needed, only its coefficients. Training: Adam (on the full
training set, or on random mini-batches of batch_size rows), then L-BFGS on the full training set (it needs
the same loss from one step to the next), starting from the best Adam weights. Each stage stops early once
the validation error stops improving (training.EarlyStopping); the network with the lowest validation error
is returned. Settings: config.EmulatorConfig.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.emulator.core.config import EmulatorConfig
from boltzemu.emulator.core.training import EarlyStopping
from boltzemu.log import get

logger = get(__name__)


def scale(names, ranges, params):
    """Parameters (..., n_inputs), in the order of names, scaled to [-1, 1] over ranges[name]."""
    lo = jnp.array([ranges[p][0] for p in names])
    hi = jnp.array([ranges[p][1] for p in names])
    return 2 * (params - lo) / (hi - lo) - 1


def make_network(n_inputs, n_components, width, depth, key):
    return eqx.nn.MLP(
        in_size=n_inputs, out_size=n_components, width_size=width, depth=depth, activation=jax.nn.tanh, key=key
    )


def coefficients(names, ranges, network, pca_arrays, params):
    """The coefficients of the PCA components, (n, n_components), for an array of parameter sets (n, n_inputs)."""
    return jax.vmap(network)(scale(names, ranges, jnp.atleast_2d(params))) * pca_arrays["scale"]


def predict(names, ranges, network, pca_arrays, params):
    """The emulated table, flattened, for an array of parameter sets (n, n_inputs)."""
    return pca_arrays["mean"] + coefficients(names, ranges, network, pca_arrays, params) @ pca_arrays["components"]


class _Monitor:
    """Validation every `every` steps, the history, early stopping and the log of a fit."""

    def __init__(self, validation, config):
        self.validation, self.every, self.log_every = (
            validation,
            config.early_stopping.validation_every,
            config.log_every,
        )
        self.history, self.stopper = [], EarlyStopping(config.early_stopping)

    def check(self, i, value, weights, stage):
        """Validate at step i; returns True when the stage should stop."""
        if i % self.every:
            return False
        v = float(self.validation(weights))
        self.history.append((stage, i, float(value), v))
        self.stopper.update(v, weights)
        if self.log_every and i % self.log_every == 0:
            logger.info(
                "%-5s step %6d   train rms error %.2g %%   validation max error %.2g %%",
                stage,
                i,
                100 * np.sqrt(float(value)),
                100 * v,
            )
        if self.stopper.should_stop():
            logger.info(
                "%-5s step %6d   early stop: no %g%% improvement in %d checks (best validation max error %.2g %%)",
                stage,
                i,
                100 * self.stopper.min_improvement,
                self.stopper.patience,
                100 * self.stopper.best_error,
            )
            return True
        return False

    def best(self, weights):
        return weights if self.stopper.best_weights is None else self.stopper.best_weights


def _adam_stage(weights, batch_loss, full_loss, params, y, monitor, config):
    """Adam with a cosine-decaying learning rate, full-batch or on random batches; returns the last weights."""
    import optax  # noqa: PLC0415 (for training only)

    steps = config.adam_steps
    adam = optax.adam(
        optax.cosine_decay_schedule(config.learning_rate, max(steps, 1), alpha=config.final_learning_rate_fraction)
    )
    state = adam.init(weights)
    n_train = params.shape[0]
    batch = n_train if config.batch_size is None else min(config.batch_size, n_train)

    @jax.jit
    def step(weights, state, key):
        index = jax.random.choice(key, n_train, (batch,), replace=False) if batch < n_train else jnp.arange(n_train)
        value, grad = jax.value_and_grad(batch_loss)(weights, params[index], y[index])
        updates, state = adam.update(grad, state, weights)
        return optax.apply_updates(weights, updates), state, value

    keys = jax.random.split(jax.random.PRNGKey(config.seed + 1), steps)
    for i in range(steps):
        weights, state, value = step(weights, state, keys[i])
        if i % monitor.every == 0 and batch < n_train:
            value = full_loss(weights)  # report the full-batch loss, not the batch's
        if monitor.check(i, value, weights, "adam"):
            break
    return weights


def _lbfgs_stage(weights, loss, monitor, config):
    """L-BFGS on the full training set; returns the last weights."""
    import optax  # noqa: PLC0415 (for training only)

    lbfgs = optax.lbfgs(memory_size=config.lbfgs_memory)
    state = lbfgs.init(weights)
    value_and_grad = optax.value_and_grad_from_state(loss)

    @jax.jit
    def step(weights, state):
        value, grad = value_and_grad(weights, state=state)
        updates, state = lbfgs.update(grad, state, weights, value=value, grad=grad, value_fn=loss)
        return optax.apply_updates(weights, updates), state, value

    for i in range(config.lbfgs_steps):
        weights, state, value = step(weights, state)
        if monitor.check(i, value, weights, "lbfgs"):
            break
    return weights


def fit(names, ranges, params, coefficients, pca_arrays, params_val, y_val, config=EmulatorConfig()):
    """Fit the network to the standardised PCA coefficients of the training set (PCA.encode); returns
    the network with the lowest validation error (largest error over the validation table y_val), and
    the history. The training loss is the mean squared error of the reconstructed table, without the
    compression error.

    config.batch_size: None for full-batch Adam, or the number of rows per Adam step (drawn at random
    without replacement at every step). The history records the full-batch training loss either way, every
    config.early_stopping.validation_every steps."""
    pca = {name: jnp.asarray(v) for name, v in pca_arrays.items()}
    params, y, params_val, y_val = (jnp.asarray(v) for v in (params, coefficients, params_val, y_val))
    network = make_network(
        len(names), pca["components"].shape[0], config.width, config.depth, jax.random.PRNGKey(config.seed)
    )
    weights, static = eqx.partition(network, eqx.is_array)
    weight = pca["scale"] ** 2 / pca["components"].shape[1]  # coefficient error -> table error

    def batch_loss(weights, batch_params, batch_coefficients):
        predicted = jax.vmap(eqx.combine(weights, static))(scale(names, ranges, batch_params))
        return jnp.mean(jnp.sum(weight * (predicted - batch_coefficients) ** 2, axis=1))

    def loss(weights):
        return batch_loss(weights, params, y)

    @jax.jit
    def validation(weights):
        return jnp.max(jnp.abs(predict(names, ranges, eqx.combine(weights, static), pca, params_val) - y_val))

    monitor = _Monitor(validation, config)
    weights = _adam_stage(weights, batch_loss, jax.jit(loss), params, y, monitor, config)
    weights = monitor.best(weights)  # L-BFGS starts from the best weights so far
    monitor.stopper.reset()
    weights = _lbfgs_stage(weights, loss, monitor, config)
    return eqx.combine(monitor.best(weights), static), monitor.history
