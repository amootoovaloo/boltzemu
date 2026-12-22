"""The growth networks against the integration of the growth equation (skipped until trained)."""

import numpy as np
import pytest

import boltzemu as bp
from boltzemu.backends import class_runs
from boltzemu.backends.growth import ode, pinn
from boltzemu.background import radiation_density
from boltzemu.emulator.core.paths import GROWTH_WEIGHTS
from boltzemu.emulator.core.priors import GROWTH_OMEGA_M_RANGE, omega_m_bounds
from boltzemu.emulator.growth import network as growth_network


def trained(model):
    return (GROWTH_WEIGHTS / model / "description.json").exists()


lcdm_only = pytest.mark.skipif(not trained("lcdm"), reason="growth network not trained")


@lcdm_only
@pytest.mark.parametrize("omega_m, h", [(0.15, 0.58), (0.3, 0.67), (0.5, 0.82)])
def test_matches_ode(omega_m, h):
    a = np.logspace(-3, 0, 100)
    assert np.allclose(pinn.growth_of_a(a, omega_m, h), ode.growth_of_a(a, omega_m, radiation_density(h)),
                       rtol=2e-4, atol=0)


@pytest.mark.parametrize("model, values", [
    ("nu", (0.3, 0.67, 0.3)),
    ("nu_w", (0.3, 0.67, 0.1, -0.85)),
    ("nu_w0wa", (0.3, 0.67, 0.1, -0.85, -0.6)),
    ("nu_w0wa", (0.18, 0.78, 0.5, -1.25, 0.25)),
])
def test_models_match_ode(model, values):
    if not trained(model):
        pytest.skip(f"'{model}' growth network not trained")
    a = np.logspace(-5, 0, 100)
    reference = ode.growth_of_a(a, None, None, growth_network.expansion(model, np.array(values)))
    assert np.allclose(pinn.growth_of_a(a, *values, model=model), reference, rtol=5e-4, atol=0)


@pytest.mark.skipif(not trained("nu_w0wa"), reason="growth network not trained")
def test_backend_chooses_model():
    base = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.8, m_nu=0.15, n_massive_nu=3,
                w0=-0.9, wa=-0.5)
    z = np.array([0.0, 1.0, 3.0])
    d_net = np.asarray(bp.Cosmology(**base, growth="pinn").growth_factor_unnorm(1 / (1 + z)))
    d_ode = np.asarray(bp.Cosmology(**base, growth="ode").growth_factor_unnorm(1 / (1 + z)))
    assert np.allclose(d_net, d_ode, rtol=5e-4, atol=0)


@lcdm_only
def test_growth_rate_against_class():
    pytest.importorskip("classy")

    c = class_runs.run(0.12, 0.0224, 0.67, 0.965)
    z = np.array([0.0, 0.5, 1.0, 2.0, 3.0])
    f = np.asarray(pinn.growth_rate(1 / (1 + z), c.Omega_m(), 0.67))
    assert np.allclose(f, [c.scale_independent_growth_factor_f(zi) for zi in z], rtol=5e-4, atol=0)


@lcdm_only
def test_before_network_domain():
    # before the network's domain the growth factor is the matter-radiation growing mode
    a = np.array([1e-5, 1e-4, 5e-4])
    assert np.allclose(pinn.growth_of_a(a, 0.3, 0.67), ode.growth_of_a(a, 0.3, radiation_density(0.67)),
                       rtol=1e-6, atol=0)


@lcdm_only
def test_outside_range():
    cosmo = bp.Cosmology(omega_cdm=0.3, omega_b=0.05, h=0.6, n_s=0.96, sigma8=0.8, growth="pinn")
    with pytest.raises(ValueError):
        cosmo.growth_factor_unnorm(1.0)


def test_priors_inside_training_range():
    lo, hi = omega_m_bounds()
    assert GROWTH_OMEGA_M_RANGE[0] <= lo and hi <= GROWTH_OMEGA_M_RANGE[1]
