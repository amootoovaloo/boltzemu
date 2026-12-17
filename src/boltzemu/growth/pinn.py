"""Growth factor from the trained growth networks: D(a) = u(a) g_t(s(a), inputs).

One network per model (boltzemu.models.choose_model: "lcdm", "nu", "nu_w", "nu_w0wa"), with the inputs
of priors.GROWTH_MODELS: Omega_cb and h, then m_nu, w0 and wa. u is the matter-radiation growing mode
(see boltzemu.emulation.growth), so D has the same normalisation as the ODE backend. Each network is
loaded once from paths.GROWTH_WEIGHTS. Pure JAX, so jit and grad apply.
"""

from functools import cache

import jax
import jax.numpy as jnp

from boltzemu.emulation import growth as growth_network
from boltzemu.models import check_lambda, choose_model, concrete
from boltzemu.paths import GROWTH_WEIGHTS
from boltzemu.priors import GROWTH_MODELS, GROWTH_RANGES, check_range


@cache
def network(model="lcdm"):
    """The network of a model and its settings."""
    if not (GROWTH_WEIGHTS / f"{model}.json").exists():
        raise FileNotFoundError(f"the '{model}' growth network is not trained yet: run experiments/01_growth.ipynb")
    with jax.ensure_compile_time_eval():          # concrete weights in the cache, even if first called under jit
        return growth_network.load_growth(model)


def growth_of_a(a, *values, model="lcdm"):
    """D(a) for an array of scale factors; values in the order of GROWTH_MODELS[model]
    (for "lcdm": Omega_m, h)."""
    net, settings = network(model)
    return growth_network.growth_of_a(net, model, settings["a_initial"], a,
                                     jnp.stack([jnp.asarray(v, dtype=float) for v in values]))


def growth_rate(a, *values, model="lcdm"):
    """f = d ln D / d ln a for an array of scale factors, by automatic differentiation of the network."""

    def log_d(x):
        return jnp.log(growth_of_a(jnp.exp(x), *values, model=model)[0])

    return jax.vmap(jax.grad(log_d))(jnp.log(jnp.atleast_1d(jnp.asarray(a, dtype=float))))


def inputs(cosmo, model):
    """The network inputs of a Cosmology, checked against the training ranges where they are known."""
    fields = {"omega_cb": cosmo.omega_m, "h": cosmo.h, "m_nu": cosmo.m_nu, "w0": cosmo.w0, "wa": cosmo.wa}
    values = [fields[name] for name in GROWTH_MODELS[model]]
    for name, value in zip(GROWTH_MODELS[model], values):
        if concrete(value):                                      # values are unknown inside jit
            check_range("Omega_cb" if name == "omega_cb" else name, value, GROWTH_RANGES[name])
    return values


def growth(cosmo, z):
    """D(z) for a Cosmology; its parameters must lie in the training ranges."""
    model = choose_model(cosmo)
    d = growth_of_a(1.0 / (1.0 + jnp.asarray(z, dtype=float)), *inputs(cosmo, model), model=model)
    return check_lambda(cosmo, model, d)
