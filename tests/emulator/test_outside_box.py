"""A cosmology outside an emulator's training box: an error, also inside jit, vmap and grad, or NaN for samplers
(outside_box="nan"), only at the offending points."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp

K = np.array([0.01, 0.1])
INSIDE, OUTSIDE = 0.12, 0.15                       # omega_cdm: the transfer emulators' box is [0.096, 0.144]


def power(omega_cdm, transfer_function="emulator", growth="pinn", z=0.0):
    cosmo = bp.Cosmology(omega_cdm=omega_cdm, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81,
                         transfer_function=transfer_function,
                         growth=growth)
    return cosmo.linear_matter_power(K, 1 / (1 + z))


@pytest.mark.slow
def test_an_error_also_inside_jit_and_vmap():
    with pytest.raises(ValueError, match="omega_cdm = 0.15 is outside the training range"):
        power(OUTSIDE)
    with pytest.raises(Exception, match="outside the training box"):
        jax.block_until_ready(jax.jit(power)(OUTSIDE))
    with pytest.raises(Exception, match="outside the training box"):
        jax.block_until_ready(jax.jit(jax.vmap(power))(jnp.array([INSIDE, OUTSIDE])))
    with pytest.raises(Exception, match="outside the training box"):
        jax.block_until_ready(jax.jit(lambda z: power(INSIDE, z=z))(11.0))           # z beyond the emulator's 10
    with pytest.raises(ValueError, match="omega_cdm = 0.15"):                         # inside jit, but a known value
        jax.jit(lambda scale: scale * power(OUTSIDE))(1.0)
    looped = jax.lax.map(lambda scale: scale * power(INSIDE), jnp.array([1.0, 2.0]))   # known values in a loop
    assert np.allclose(looped[1], 2 * power(INSIDE), rtol=1e-12, atol=0)
    inside = np.asarray(jax.jit(power)(INSIDE))
    assert np.allclose(inside, power(INSIDE), rtol=1e-12, atol=0)                             # nothing changes inside
    assert np.isfinite(float(jax.grad(lambda oc: power(oc)[1])(INSIDE)))


def test_nan_for_samplers_only_where_outside():
    transfer = bp.emulator.load("default/transfer", outside_box="nan")
    growth = bp.emulator.load("default/growth", outside_box="nan")
    batch = np.asarray(jax.jit(jax.vmap(lambda oc: power(oc, transfer, growth)))(jnp.array([INSIDE, OUTSIDE, 0.11])))
    assert np.all(np.isnan(batch[1])) and np.all(np.isfinite(batch[[0, 2]]))
    assert np.allclose(batch[0], power(INSIDE), rtol=1e-12, atol=0)
    assert np.all(np.isnan(power(OUTSIDE, transfer, growth)))                         # also outside jit
    assert transfer != bp.emulator.load("default/transfer")                           # a different backend


def test_growth_networks_and_options():
    growth = bp.emulator.load("default/growth", outside_box="nan")
    cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.85, n_s=0.965, sigma8=0.81, growth=growth)
    assert np.all(np.isnan(cosmo.growth_factor_unnorm(1 / (1 + (np.array([0.0,
                                                                          1.0]))))))               # h = 0.85 > 0.82
    with pytest.raises(ValueError, match="h = 0.85"):
        bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.85, n_s=0.965, sigma8=0.81,
                     growth="pinn").growth_factor_unnorm(1.0)
    with pytest.raises(ValueError, match="outside_box"):
        power(INSIDE, bp.emulator.load("default/transfer", outside_box="clip"))
