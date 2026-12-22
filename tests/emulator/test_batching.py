"""Many cosmologies at once (jit + vmap), as on a GPU: the same numbers as one at a time, each model's own
networks, and a run-time error where the "lcdm" networks cannot apply."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.emulator.core.paths import EMULATOR_WEIGHTS, GROWTH_WEIGHTS
from boltzemu.emulator.core.priors import EMULATOR_MODELS

K, Z = jnp.logspace(-3, 0, 60), jnp.array([0.0, 1.0])
ROWS = {"lcdm": [[0.11, 0.022, 0.65], [0.13, 0.023, 0.70]],
        "nu": [[0.11, 0.022, 0.65, 0.1], [0.13, 0.023, 0.70, 0.2]],
        "nu_w": [[0.11, 0.022, 0.65, 0.1, -0.95], [0.13, 0.023, 0.70, 0.2, -0.85]],
        "nu_w0wa": [[0.11, 0.022, 0.65, 0.1, -0.95, -0.2], [0.13, 0.023, 0.70, 0.2, -0.85, 0.1]]}


def trained(model):
    return all((folder / model / "description.json").exists() for folder in (EMULATOR_WEIGHTS, GROWTH_WEIGHTS))


def cosmology(model, row):
    values = dict(zip(EMULATOR_MODELS[model], row))
    neutrinos = {} if model == "lcdm" else dict(n_massive_nu=3)
    return bp.Cosmology(n_s=0.965, sigma8=0.81, transfer_function="emulator", growth="pinn", **values, **neutrinos)


@pytest.mark.parametrize("model", list(ROWS))
def test_vmap_over_parameters(model):
    if not trained(model):
        pytest.skip(f"'{model}' networks not trained")
    rows = jnp.array(ROWS[model])
    batched = jax.jit(jax.vmap(lambda row: cosmology(model, row).linear_matter_power(K, 1 / (1 + Z))))(rows)
    one_by_one = np.array([cosmology(model, [float(v) for v in row]).linear_matter_power(K,
                                                                                         1 / (1 + Z)) for row in rows])
    assert np.allclose(batched, one_by_one, rtol=1e-10, atol=0)


def test_vmap_over_lcdm_cosmologies():
    # vmap over whole Cosmology objects: w0 and wa are traced too; without massive neutrinos "lcdm" is chosen
    cosmos = jax.vmap(lambda row: cosmology("lcdm", row))(jnp.array(ROWS["lcdm"]))
    batched = jax.jit(jax.vmap(lambda c: c.linear_matter_power(K, 1 / (1 + Z))))(cosmos)
    one_by_one = np.array([cosmology("lcdm", row).linear_matter_power(K, 1 / (1 + Z)) for row in ROWS["lcdm"]])
    assert np.allclose(batched, one_by_one, rtol=1e-10, atol=0)


def test_lcdm_networks_refuse_dark_energy_inside_jit():
    def power(w0):
        return bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81, w0=w0,
                            transfer_function="emulator", growth="pinn").linear_matter_power(K, 1.0)

    assert np.all(np.isfinite(jax.jit(power)(-1.0)))
    with pytest.raises(Exception, match="cosmological constant"):
        jax.block_until_ready(jax.jit(power)(-0.9))
