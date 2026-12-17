"""Step 1: analytic pieces and equation (1)."""

import numpy as np
import pytest

import boltzemu as bp
from boltzemu.growth.exact import growth_of_a
from boltzemu.transfer.eisenstein_hu import transfer_no_wiggle_of_k, transfer_of_k

PARAMS = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965)


def test_growth_einstein_de_sitter():
    # Omega_m = 1: D(a) = a exactly
    a = np.array([0.01, 0.3, 1.0])
    assert np.allclose(growth_of_a(a, 1.0), a, rtol=1e-10)


def test_growth_early_times():
    # D -> a deep in matter domination, for any Omega_m
    assert np.allclose(growth_of_a(np.array([1e-4]), 0.3), 1e-4, rtol=1e-6)


def test_ode_without_radiation():
    # the ODE solver reproduces the exact integral when Omega_r = 0
    from boltzemu.growth import ode
    a = np.array([1e-3, 0.1, 0.5, 1.0])
    assert np.allclose(ode.growth_of_a(a, 0.3, 1e-12), growth_of_a(a, 0.3), rtol=1e-7)


def test_ode_against_class():
    # with radiation, the growth factor's redshift dependence matches CLASS
    pytest.importorskip("classy")
    from boltzemu import class_runs
    from boltzemu.background import radiation_density
    from boltzemu.growth import ode

    c = class_runs.run(**PARAMS)
    z = np.array([0.5, 1.0, 2.0, 3.0])
    d = np.asarray(ode.growth_of_a(1 / (1 + z), c.Omega_m(), radiation_density(0.67)))
    d0 = float(ode.growth_of_a(1.0, c.Omega_m(), radiation_density(0.67))[0])
    assert np.allclose(d / d0, [c.scale_independent_growth_factor(zi) for zi in z], rtol=1e-5)


def test_transfer_large_scales():
    k = np.array([1e-6])
    assert np.allclose(transfer_of_k(k, 0.12, 0.0224), 1, atol=1e-5)
    assert np.allclose(transfer_no_wiggle_of_k(k, 0.12, 0.0224), 1, atol=1e-5)


def test_sigma8_normalisation():
    cosmo = bp.Cosmology(**PARAMS, sigma8=0.81)
    assert float(cosmo.sigma_r(8 / cosmo.h, cosmo.amplitude())) == pytest.approx(0.81, rel=1e-10)


def test_against_class():
    pytest.importorskip("classy")
    from boltzemu import class_runs

    c = class_runs.run(**PARAMS)
    k = np.logspace(-3, 0, 50)
    pk_class = np.array([c.pk_lin(ki, 0.0) for ki in k])
    # our equation (1) with CLASS's T and D reproduces CLASS
    cc = bp.Cosmology(**PARAMS, sigma8=c.sigma8(), transfer="class", growth="class")
    assert np.allclose(np.asarray(cc.linear_power(k, 0.0))[0], pk_class, rtol=1e-4)
    # Eisenstein-Hu is within its known accuracy, a few percent
    eh = bp.Cosmology(**PARAMS, sigma8=c.sigma8())
    assert np.max(np.abs(np.asarray(eh.linear_power(k, 0.0))[0] / pk_class - 1)) < 0.05
