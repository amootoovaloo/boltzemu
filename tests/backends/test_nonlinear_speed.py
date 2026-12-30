"""What makes the nonlinear spectra fast leaves them unchanged: the nonlinear scales found by Newton's method, and
HMcode's one-halo terms interpolated in k."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.backends.nonlinear import halofit, hmcode
from boltzemu.constants import HMCODE

PARAMS = dict(omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81)
FEEDBACK = {"hmcode2020": {"halofit_version": "mead2020_feedback"}}


def delta2(omega_cdm, z):
    power = bp.Cosmology(omega_cdm=omega_cdm, **PARAMS).linear_matter_power(halofit.K_GRID, 1 / (1 + z))
    return halofit.K_GRID**3 * power / (2 * jnp.pi**2)


@pytest.mark.parametrize("z", [0.0, 2.0, 9.9])
def test_halofit_scale_is_the_root(z):
    ln_r, found = halofit.nonlinear_scale(delta2(0.12, z))
    assert found and np.isclose(halofit._integrals(delta2(0.12, z), ln_r)[0], 1.0, rtol=1e-12, atol=0)
    slope = jax.jit(jax.grad(lambda omega_cdm: halofit.nonlinear_scale(delta2(omega_cdm, z))[0]))(0.12)
    step = 1e-4
    difference = halofit.nonlinear_scale(delta2(0.12 + step, z))[0] - halofit.nonlinear_scale(delta2(0.12 - step, z))[0]
    assert np.isclose(slope, difference / (2 * step), rtol=1e-3, atol=0)


def test_halofit_scale_out_of_reach():
    # a spectrum too low to be nonlinear anywhere: not found, and no NaN in the derivatives
    def scale(amplitude):
        return halofit.nonlinear_scale(amplitude * delta2(0.12, 0.0))[0]

    assert not halofit.nonlinear_scale(1e-12 * delta2(0.12, 0.0))[1]
    assert np.isfinite(scale(1e-12)) and np.isfinite(jax.grad(scale)(1e-12))


def test_hmcode_radius_is_the_root():
    k = hmcode.K_GRID
    power = bp.Cosmology(omega_cdm=0.12, **PARAMS).linear_matter_power(k * 0.67, 1.0) * 0.67**3
    radii = jnp.logspace(-4, 3, 256)
    sigmas = hmcode.sigma_r(radii, power)
    for target in (0.5, 1.686, 5.0):
        radius = hmcode._nonlinear_radius(target, power, radii, sigmas)
        assert np.isclose(hmcode.sigma_r(radius, power), target, rtol=1e-12, atol=0)
    assert np.isclose(hmcode._nonlinear_radius(1e3, power, radii, sigmas), radii[0])  # no root: the nearest end


@pytest.mark.parametrize("neutrinos", [{}, {"m_nu": 0.1}])
def test_one_halo_terms_interpolated_in_k(neutrinos):
    cosmo = bp.Cosmology(
        omega_cdm=0.12, **PARAMS, matter_power_spectrum="hmcode2020", extra_parameters=FEEDBACK, **neutrinos
    )
    k, a = np.logspace(-5, 3, 800), np.array([1.0, 0.5, 0.2])
    pieces = np.split(k, 8)  # few enough wavenumbers that every term is computed at each
    assert len(pieces[0]) <= HMCODE.direct_wavenumbers < len(k)
    direct = np.concatenate([cosmo.nonlin_matter_power(piece, a) for piece in pieces], axis=1)
    interpolated = cosmo.nonlin_matter_power(k, a)
    smooth = k <= 10  # beyond, the integral over the masses itself varies by 0.1% between neighbouring k
    assert np.allclose(interpolated[:, smooth], direct[:, smooth], rtol=5e-5, atol=0)
    assert np.allclose(interpolated, direct, rtol=4e-3, atol=0)


def test_wavenumbers_that_are_zero_or_equal():
    cosmo = bp.Cosmology(omega_cdm=0.12, **PARAMS, matter_power_spectrum="hmcode2020")
    k = np.logspace(-3, 1, 300)
    with_zero = cosmo.nonlin_matter_power(np.concatenate([[0.0], k]), 1.0)
    assert np.allclose(with_zero[1:], cosmo.nonlin_matter_power(k, 1.0), rtol=1e-12, atol=0)
    assert np.allclose(
        cosmo.nonlin_matter_power(np.full(300, 0.3), 1.0), cosmo.nonlin_matter_power(0.3, 1.0), rtol=1e-6
    )
