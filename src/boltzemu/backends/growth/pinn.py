"""Growth factor from the trained growth networks: D(a) = u(a) g_t(s(a), inputs).

A family of growth networks is a folder of models (GrowthNetworks); Cosmology(growth="pinn") uses the shipped
default set's, and any other family is passed as growth=bp.emulator.load(...). One network per model
(core.models.choose_model: "lcdm", "nu", "nu_w", "nu_w0wa", or the most specific more general one the family
has), with the inputs of its description: Omega_cb and h, then m_nu, w0 and wa. u is the matter-radiation
growing mode (see emulator.growth.network), so D has the same normalisation as the ODE backend. Pure JAX, so
jit and grad apply.
"""

from functools import cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.emulator.core.models import available_model, check_lambda, guard_box, standard_background
from boltzemu.emulator.core.paths import GROWTH_WEIGHTS
from boltzemu.emulator.growth import network as growth_network


@cache
def _load(folder):
    folder = Path(folder)
    with jax.ensure_compile_time_eval():          # concrete weights in the cache, even if first called under jit
        return growth_network.load_growth(folder.name, folder.parent)


@cache
def network(model="lcdm"):
    """The default set's network of a model, and its description."""
    if not (GROWTH_WEIGHTS / model / "description.json").exists():
        raise FileNotFoundError(f"the default set has no '{model}' growth network: train it "
                                f"(boltzemu-emulator growth train --model {model})")
    return _load(str(GROWTH_WEIGHTS / model))


def _models(folder):
    folder = Path(folder)
    if (folder / "description.json").exists():
        return {_load(str(folder))[1]["model"]: folder}
    return {path.name: path for path in sorted(folder.iterdir()) if (path / "description.json").exists()}


class GrowthNetworks:
    r"""A family of growth networks, one folder per model or one model's folder, as a `Cosmology` backend:
    `growth=GrowthNetworks(folder)`, or `growth=bp.emulator.load(name)`.

    Called as `networks(a, cosmo)`, as CCL's functions of time, it gives the growth factor $D(a)$, normalised to
    $D = a$ deep in matter domination and shaped like `a`; the parameters must lie in the training ranges. Two
    families are equal for the same folder and `outside_box`.

    Args:
        folder: The family's folder.
        outside_box: What a cosmology outside the training box gives: `"error"` (the default, also inside `jit`)
            or `"nan"`, for samplers (`core.models.guard_box`).
    """

    def __init__(self, folder, outside_box="error"):
        self.folder = Path(folder).resolve()
        self.outside_box = outside_box
        self.models = _models(self.folder) if self.folder.exists() else {}

    def __eq__(self, other):
        return (isinstance(other, GrowthNetworks) and other.folder == self.folder
                and other.outside_box == self.outside_box)

    def __hash__(self):
        return hash(("growth", self.folder, self.outside_box))

    def __repr__(self):
        return f"GrowthNetworks({str(self.folder)!r}, models={sorted(self.models)})"

    def model(self, name):
        if self.folder == GROWTH_WEIGHTS.resolve():
            return network(name)                      # one cache for the default set
        return _load(str(self.models[name]))

    def growth_of_a(self, a, values, name):
        net, description = self.model(name)
        return growth_network.growth_of_a(net, name, description["a_initial"], a,
                                          jnp.stack([jnp.asarray(v, dtype=float) for v in values]),
                                          description["parameters"], description["ranges"])

    def growth_rate(self, a, values, name):
        r"""The growth rate $f = d\ln D / d\ln a$ for an array of scale factors, by automatic differentiation of the
        network."""

        def log_d(x):
            return jnp.log(self.growth_of_a(jnp.exp(x), values, name)[0])

        return jax.vmap(jax.grad(log_d))(jnp.log(jnp.atleast_1d(jnp.asarray(a, dtype=float))))

    def inputs(self, cosmo, name):
        """The network inputs of a `Cosmology`, in the order of the model's description."""
        fields = {"omega_cb": cosmo.omega_m, "h": cosmo.h, "m_nu": cosmo.m_nu, "w0": cosmo.w0, "wa": cosmo.wa}
        return [fields[p] for p in self.model(name)[1]["parameters"]]

    def __call__(self, a, cosmo):
        r"""$D(a)$ as a `growth=` backend: shaped like `a`."""
        values = self._at_redshifts(cosmo, 1 / jnp.atleast_1d(jnp.asarray(a, dtype=float)) - 1)
        return values[0] if np.ndim(a) == 0 else values

    def _at_redshifts(self, cosmo, z):
        """D(z) for a Cosmology; its parameters must lie in the training ranges (outside_box otherwise)."""
        name = available_model(cosmo, self.models)
        description = self.model(name)[1]
        values = self.inputs(cosmo, name)
        d = check_lambda(cosmo, name, self.growth_of_a(1.0 / (1.0 + jnp.asarray(z, dtype=float)), values, name))
        checks = [("Omega_cb" if p == "omega_cb" else p, value, *description["ranges"][p])
                  for p, value in zip(description["parameters"], values)]
        return standard_background(cosmo, "the growth networks", guard_box(d, checks, self.outside_box))


DEFAULT = GrowthNetworks(GROWTH_WEIGHTS)


def growth_of_a(a, *values, model="lcdm"):
    """D(a) from the default set, for an array of scale factors; values in the order of the model's inputs
    (for "lcdm": Omega_m, h)."""
    return DEFAULT.growth_of_a(a, values, model)


def growth_rate(a, *values, model="lcdm"):
    """f = d ln D / d ln a from the default set, for an array of scale factors (automatic differentiation)."""
    return DEFAULT.growth_rate(a, values, model)


def inputs(cosmo, model):
    return DEFAULT.inputs(cosmo, model)


def growth(cosmo, z):
    """D(z) from the default set (Cosmology's growth="pinn")."""
    return DEFAULT._at_redshifts(cosmo, z)


def clear_cache():
    """Forget loaded networks (after retraining a set's networks in place)."""
    _load.cache_clear()
    network.cache_clear()
