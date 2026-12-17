"""Growth networks N(a, inputs): trial solution, training and storage, one network per model.

The growth equation (3) of plan.md, with the full background of background.Expansion (radiation,
massive neutrinos, CPL dark energy). With x = ln a and primes d/dx, write D = u g with
u = a + 2 a_eq / 3, a_eq = (relativistic density at a_initial) / Omega_cb: u is the growing mode of the
matter-radiation era (Meszaros), so g = 1 exactly early on, and stays between about 0.7 and 1. The
equation for g is

    g'' + (2 a / u + 2 + eps) g' + ((3 + eps) a / u - 3/2 Omega_cb(a)) g = 0,   eps = d ln H / d ln a.

On s = (x - x_i) / (-x_i), from 0 at a = a_initial to 1 today, the trial solution

    g_t(s, inputs) = 1 + s^2 N(s, inputs)

meets g = 1 and g' = 0 at the start whatever the network N (Lagaris et al. 1998). Before a_initial,
g = 1. The inputs of each model are priors.GROWTH_MODELS (Omega_cb, h, then m_nu, w0, wa), scaled to
[-1, 1] over priors.GROWTH_RANGES (m_nu as ln m_nu: the neutrinos turn non-relativistic at a ~ 1/m_nu,
so this moment moves linearly in s); with massive neutrinos a_initial is early enough (1e-5) that they
are still relativistic, so the growing mode is exact there.

Training minimises the squared residual at scrambled Sobol collocation points in (s, inputs), denser in
s near both ends, with
L-BFGS; the coefficients of the equation (a / u, eps, Omega_cb(a)) depend only on the points, so they
are computed once. Early stopping on the residual at random validation points (training.EarlyStopping);
settings: config.GrowthConfig. Each network is stored in paths.GROWTH_WEIGHTS / <model>.eqx with its
settings (a_initial, inputs, ranges, configuration), and refuses to load if priors.py now implies other
ranges.
"""

import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.stats import qmc

from boltzemu.background import Expansion, radiation_density
from boltzemu.constants import EMULATOR_N_MASSIVE_NU
from boltzemu.emulation.config import GrowthConfig
from boltzemu.emulation.networks import mlp
from boltzemu.emulation.training import EarlyStopping
from boltzemu.paths import GROWTH_WEIGHTS
from boltzemu.priors import GROWTH_MODELS, GROWTH_RANGES


def expansion(model, values):
    """The background for one point: values in the order of GROWTH_MODELS[model]."""
    named = dict(zip(GROWTH_MODELS[model], values))
    n_massive = EMULATOR_N_MASSIVE_NU if "m_nu" in named else 0
    return Expansion(omega_cb=named["omega_cb"], omega_r=radiation_density(named["h"], n_massive), h=named["h"],
                     m_nu=named.get("m_nu", 0.0), w0=named.get("w0", -1.0), wa=named.get("wa", 0.0),
                     n_massive=n_massive)


def s_of_a(a, a_initial):
    """Map the scale factor to s, 0 at a_initial and 1 today."""
    x_initial = np.log(a_initial)
    return (jnp.log(a) - x_initial) / (-x_initial)


def meszaros(a, background, a_initial):
    """u = a + 2 a_eq / 3, the growing mode of the matter-radiation era (all species relativistic at
    a_initial count as radiation)."""
    relativistic = background.omega_r + background.omega_nu(a_initial) * a_initial**4
    return a + 2 * relativistic / background.omega_cb / 3


LOG_INPUTS = ("m_nu",)     # neutrinos turn non-relativistic at a ~ 1/m_nu: linear in s for ln m_nu


def scale_inputs(model, values):
    """Inputs (..., n_inputs) scaled to [-1, 1] over the model's training ranges (m_nu in log)."""
    names = GROWTH_MODELS[model]
    log = jnp.array([p in LOG_INPUTS for p in names])

    def transform(v):
        return jnp.where(log, jnp.log(jnp.where(log, v, 1.0)), v)

    lo = transform(jnp.array([GROWTH_RANGES[p][0] for p in names]))
    hi = transform(jnp.array([GROWTH_RANGES[p][1] for p in names]))
    return 2 * (transform(jnp.asarray(values)) - lo) / (hi - lo) - 1


def growth_ratio(network, s, scaled):
    """g = D / u at one point (s, scaled inputs). Before the network's domain (s < 0) g = 1 exactly; the
    network is never evaluated outside the range it was trained on."""
    s = jnp.maximum(s, 0.0)
    return 1.0 + s**2 * network(jnp.concatenate([jnp.atleast_1d(2 * s - 1), scaled]))


def growth_of_a(network, model, a_initial, a, values):
    """D(a) for an array of scale factors and one set of inputs (in the order of GROWTH_MODELS[model])."""
    a = jnp.atleast_1d(jnp.asarray(a, dtype=float))
    values = jnp.asarray(values, dtype=float)
    g = jax.vmap(growth_ratio, in_axes=(None, 0, None))(network, s_of_a(a, a_initial), scale_inputs(model, values))
    return meszaros(a, expansion(model, values), a_initial) * g


def coefficients(model, a_initial, s, values):
    """a / u, eps = d ln H / d ln a and Omega_cb(a) at each point (s, values): the equation's coefficients."""
    def one(s_, values_):
        background = expansion(model, values_)
        a = jnp.exp(np.log(a_initial) * (1 - s_))
        return (a / meszaros(a, background, a_initial), background.dlnh_dlna(a), background.omega_cb_of_a(a))
    return jax.jit(jax.vmap(one))(s, values)


def residual(network, s, scaled, a_over_u, eps, omega_cb_a, a_initial):
    """Residual of the equation for g (module docstring) at one point."""
    scale = 1.0 / (-np.log(a_initial))                     # ds/dx

    def g(s_):
        return growth_ratio(network, s_, scaled)

    dg = jax.grad(g)
    g0, g1, g2 = g(s), dg(s) * scale, jax.grad(dg)(s) * scale**2
    return g2 + (2 * a_over_u + 2 + eps) * g1 + ((3 + eps) * a_over_u - 1.5 * omega_cb_a) * g0


def points(model, n, seed):
    """n scrambled Sobol points: s in [0, 1], denser near both ends (Chebyshev spacing,
    s = (1 - cos pi u) / 2), and the inputs uniform over their training ranges."""
    names = GROWTH_MODELS[model]
    unit = qmc.Sobol(d=1 + len(names), scramble=True, seed=seed).random(n)
    lo = np.array([GROWTH_RANGES[p][0] for p in names])
    hi = np.array([GROWTH_RANGES[p][1] for p in names])
    s = 0.5 * (1 - np.cos(np.pi * unit[:, 0]))
    return jnp.asarray(s), jnp.asarray(lo + unit[:, 1:] * (hi - lo))


def train_growth(config=GrowthConfig(), network=None):
    """Train the growth network of config.model with L-BFGS (from new weights, or from a given network
    of the same shape, to continue a training). Returns the network and the loss history.

    Every config.early_stopping.validation_every steps the mean squared residual at random validation
    points is checked; training stops early once it stops improving, and the network with the lowest
    validation residual is returned."""
    model, a_initial = config.model, config.a_initial
    if network is None:
        network = mlp(1 + len(GROWTH_MODELS[model]), config.width, config.depth, jax.random.PRNGKey(config.seed))
    params, static = eqx.partition(network, eqx.is_array)

    def prepare(n, seed):
        s, values = points(model, n, seed)
        return (s, scale_inputs(model, values)) + coefficients(model, a_initial, s, values)

    train_points = prepare(config.n_collocation, config.collocation_seed)
    validation_points = prepare(config.n_validation, config.validation_seed)
    every, log_every = config.early_stopping.validation_every, config.log_every

    def mean_square(params, data):
        net = eqx.combine(params, static)
        r = jax.vmap(residual, in_axes=(None, 0, 0, 0, 0, 0, None))(net, *data, a_initial)
        return jnp.mean(r**2)

    def loss(params):
        return mean_square(params, train_points)

    validation = jax.jit(lambda params: mean_square(params, validation_points))

    optimiser = optax.lbfgs(memory_size=config.lbfgs_memory)
    state = optimiser.init(params)
    value_and_grad = optax.value_and_grad_from_state(loss)

    @jax.jit
    def step(params, state):
        value, grad = value_and_grad(params, state=state)
        updates, state = optimiser.update(grad, state, params, value=value, grad=grad, value_fn=loss)
        return optax.apply_updates(params, updates), state, value

    history, stopper = [], EarlyStopping(config.early_stopping)
    for i in range(config.max_steps):
        params, state, value = step(params, state)
        history.append(float(value))
        if i % every == 0:
            stopper.update(float(validation(params)), params)
            if log_every and i % log_every == 0:
                print(f"  step {i:5d}  loss {value:.3e}  validation {stopper.best_error:.3e}", flush=True)
            if stopper.should_stop():
                print(f"  step {i:5d}  early stop: no {100 * stopper.min_improvement:g}% improvement in "
                      f"{stopper.patience} checks", flush=True)
                break
        if value < config.tolerance:
            break
    stopper.update(float(validation(params)), params)
    return eqx.combine(stopper.best_weights, static), history


def save_growth(network, config=GrowthConfig(), folder=GROWTH_WEIGHTS):
    """Store the network's weights, the settings needed to rebuild it and the training configuration."""
    folder.mkdir(parents=True, exist_ok=True)
    model = config.model
    eqx.tree_serialise_leaves(folder / f"{model}.eqx", network)
    (folder / f"{model}.json").write_text(json.dumps(dict(
        model=model, a_initial=config.a_initial, width=config.width, depth=config.depth,
        inputs=["s", *GROWTH_MODELS[model]], ranges={p: GROWTH_RANGES[p] for p in GROWTH_MODELS[model]},
        config=config.model_dump(mode="json")), indent=2))


def load_growth(model, folder=GROWTH_WEIGHTS):
    """The growth network of a model and its settings; refuses other ranges than priors.py implies."""
    settings = json.loads((folder / f"{model}.json").read_text())
    expected = {p: tuple(GROWTH_RANGES[p]) for p in GROWTH_MODELS[model]}
    if {p: tuple(r) for p, r in settings["ranges"].items()} != expected:
        raise ValueError(f"the stored '{model}' growth network was trained on {settings['ranges']}, but the "
                         f"priors now need {expected}: retrain it (experiments/01_growth.ipynb)")
    skeleton = mlp(1 + len(GROWTH_MODELS[model]), settings["width"], settings["depth"], jax.random.PRNGKey(0))
    return eqx.tree_deserialise_leaves(folder / f"{model}.eqx", skeleton), settings
