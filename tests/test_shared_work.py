"""Work computed once and shared, or done in another order, leaves every result unchanged: the amplitude kept by
`solve_growth`, the ingredients of the halo model, the emulator's table at a few redshifts, the neutrino masses."""

import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.backends.transfer import emulator as transfer_emulator
from boltzemu.emulator.transfer import network
from boltzemu.jaxccl import correlations

PARAMS = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81)
K = np.logspace(-3, 1, 40)


def test_solve_growth_keeps_the_amplitude_of_its_spectrum_only():
    cosmo = bp.Cosmology(**PARAMS, m_nu=0.1)
    solved = cosmo.solve_growth()
    assert np.isclose(solved.amplitude(), cosmo.amplitude(), rtol=1e-12, atol=0)
    assert solved._with(matter_power_spectrum="hmcode2020")._solved.amplitude is not None
    for change in (dict(sigma8=0.7), dict(n_s=0.95), dict(h=0.7), dict(transfer_function="eisenstein_hu")):
        expected = bp.Cosmology(**{**PARAMS, "m_nu": 0.1, **change}).amplitude()
        assert np.isclose(solved._with(**change).amplitude(), expected, rtol=1e-12, atol=0), change


@pytest.mark.parametrize("species", [0, 1])
def test_a_few_redshifts_of_the_table(species):
    arrays_network, arrays, description = transfer_emulator.DEFAULT.model("nu_w0wa")
    ranges = np.array([description["ranges"][p] for p in description["parameters"]])
    params = jnp.asarray(ranges.mean(axis=1))
    grid_z = np.asarray(arrays["z"])
    # beyond half as many redshifts as the table has, the whole table is computed first: the reference
    few = np.array([grid_z[0], 0.37, grid_z[3], grid_z[-1]])
    many = np.concatenate([few, np.linspace(grid_z[0], grid_z[-1], len(grid_z))])
    k = np.geomspace(1.1 * arrays["k"][0], 0.9 * arrays["k"][-1], 30)

    def y(z, params):
        return network.predict_at(description, arrays_network, arrays, params[None], species, k, z)

    assert np.allclose(y(few, params), y(many, params)[: len(few)], rtol=1e-10, atol=1e-12)
    slopes = [jax.jacfwd(lambda q: y(z, q)[: len(few)])(params) for z in (few, many)]
    assert np.allclose(*slopes, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("split", ["normal", "inverted"])
def test_masses_of_an_unknown_sum(split):
    def masses(total):
        return bp.nu_masses(m_nu=total, mass_split=split)

    assert np.allclose(jax.jit(masses)(0.15), masses(0.15), rtol=1e-12, atol=0)
    assert np.isclose(jnp.sum(masses(0.15)), 0.15, rtol=1e-12, atol=0)
    step = 1e-4
    first = (masses(0.15 + step) - masses(0.15 - step)) / (2 * step)
    second = (masses(0.15 + step) - 2 * masses(0.15) + masses(0.15 - step)) / step**2
    assert np.allclose(jax.jacfwd(masses)(0.15), first, rtol=1e-6, atol=0)
    assert np.allclose(jax.jacrev(masses)(0.15), first, rtol=1e-6, atol=0)
    assert np.allclose(jax.jacfwd(jax.jacfwd(masses))(0.15), second, rtol=1e-3, atol=1e-4)


def test_shared_ingredients_belong_to_their_cosmology():
    cosmo, other = bp.Cosmology(**PARAMS), bp.Cosmology(**{**PARAMS, "sigma8": 0.7})
    mass_def = bp.halos.MassDef200m
    hmc = bp.halos.HMCalculator(
        mass_function=bp.halos.MassFuncTinker08(mass_def=mass_def),
        halo_bias=bp.halos.HaloBiasTinker10(mass_def=mass_def),
        mass_def=mass_def,
    )
    a = jnp.asarray(1.0)
    shared = hmc.sharing_ingredients(cosmo, a)
    assert shared.ingredients(cosmo, a) is shared.ingredients(cosmo, a)
    for new, old in zip(shared.ingredients(other, a), hmc.ingredients(other, a)):
        assert np.allclose(new, old, rtol=1e-12, atol=0)


def test_the_three_multipoles_share_a_spectrum(monkeypatch):
    calls = []
    power = correlations._power
    monkeypatch.setattr(correlations, "_power", lambda *args: calls.append(1) or power(*args))
    cosmo, r, mu, beta = bp.Cosmology(**PARAMS), np.array([5.0, 20.0, 80.0]), 0.4, 0.5
    xi = bp.correlation_3dRsd(cosmo, r=r, a=1.0, mu=mu, beta=beta)
    assert len(calls) == 1
    legendre = {0: 1.0, 2: (3 * mu**2 - 1) / 2, 4: (35 * mu**4 - 30 * mu**2 + 3) / 8}
    expected = sum(p * correlations.correlation_multipole(cosmo, r, 1.0, beta, ell)[0] for ell, p in legendre.items())
    assert np.allclose(np.ravel(xi), expected, rtol=1e-12, atol=0)


def test_import_leaves_the_slow_modules_out():
    slow = ("scipy.signal", "scipy.integrate", "scipy.stats", "optax")
    code = f"import sys, boltzemu; print([m for m in {slow} if m in sys.modules])"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip().endswith("[]")
