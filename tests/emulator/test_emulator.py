"""The LCDM emulator of CLASS (skipped until it is trained)."""

import jax
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.backends import class_runs
from boltzemu.backends.transfer import emulator
from boltzemu.emulator import build
from boltzemu.emulator.core.paths import EMULATOR_WEIGHTS as WEIGHTS
from boltzemu.emulator.core.setconfig import load_set_config

pytestmark = pytest.mark.skipif(not (WEIGHTS / "lcdm" / "description.json").exists(), reason="emulator not trained")


def cosmology(params, **kw):
    return bp.Cosmology(omega_cdm=params[0], omega_b=params[1], h=params[2], n_s=0.965, sigma8=0.8,
                        transfer_function="emulator", **kw)


def test_held_out_cosmologies():
    # T(k, z) D(z) / D(0) against CLASS's effective transfer function (which includes the growth from z
    # to 0), on the whole (z, k) grid, for cosmologies the emulator never saw
    if not build.model_data_path(load_set_config(), "lcdm", "test").exists():
        pytest.skip("the default set's CLASS runs are not here (boltzemu-emulator set build)")
    test = build.load_model_data("lcdm", "test")
    for params, t_class in zip(test["params"][:20], test["transfer"][:20, 0]):   # one species without neutrinos
        cosmo = cosmology(params)
        d = np.asarray(cosmo.growth_factor_unnorm(1 / (1 + (test["z"]))))
        t = np.asarray(cosmo.transfer(test["k"], 1 / (1 + (test["z"])))) * (d / d[0])[:, None]
        assert np.max(np.abs(t / t_class - 1)) < 2e-3


def test_largest_scales_at_high_redshift():
    # the horizon-scale growth that a single D(z) cannot represent is reproduced
    pytest.importorskip("classy")

    c = class_runs.run(0.12, 0.0224, 0.67, 0.965)
    cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=c.sigma8(),
                         transfer_function="emulator")
    k = np.logspace(-4, -2, 50)
    for z in (1.0, 4.0, 9.0):
        pk = np.asarray(cosmo.linear_matter_power(k, 1 / (1 + z)))
        assert np.max(np.abs(pk / class_runs.linear_power(c, k, z) - 1)) < 5e-4


def test_gradient():
    def pk(omega_cdm):
        return cosmology((omega_cdm, 0.0224, 0.67)).linear_matter_power(np.array([0.1]), 1 / 3)[0]
    assert np.isfinite(float(jax.grad(pk)(0.12)))


def test_outside_box():
    with pytest.raises(ValueError):
        cosmology((0.2, 0.0224, 0.67)).transfer(np.array([0.1]))
    with pytest.raises(ValueError):
        cosmology((0.12, 0.0224, 0.67)).transfer(np.array([0.1]), 1 / 12)


def test_first_call_under_jit():
    # the weights are loaded and cached on first use; inside jit they must still be concrete arrays

    emulator.clear_cache()
    power = jax.jit(lambda om: bp.Cosmology(omega_cdm=om, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.8,
                                            transfer_function="emulator").linear_matter_power(
                                                np.array([0.1]), 0.5))
    first = power(0.12)
    assert np.allclose(power(0.12), first) and np.isfinite(float(jax.grad(lambda om: power(om)[0])(0.12)))
