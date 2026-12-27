"""The background expansion beyond LCDM: massive neutrinos and dark energy, against CLASS."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.backends import class_runs
from boltzemu.backends.growth import ode as growth_ode
from boltzemu.background import Expansion, fermi_dirac_ratio, hubble_ratio, radiation_density

BASE = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.8)
CASES = [{}, dict(m_nu=0.06, mass_split="single"), dict(m_nu=0.3), dict(w0=-0.9, wa=0.1),
         dict(m_nu=0.1, mass_split="single", w0=-0.95, wa=-0.2)]


def test_fermi_dirac_limits():
    assert float(fermi_dirac_ratio(0.0)) == pytest.approx(1.0, rel=1e-12)
    y = 1e4                                   # non-relativistic: F -> y * 3 zeta(3) / 2
    assert float(fermi_dirac_ratio(y)) == pytest.approx(y * 1.5 * 1.2020569031595942 / (7 * np.pi**4 / 120), rel=1e-6)


def test_lcdm_limit():
    a = np.array([1e-5, 1e-3, 0.5, 1.0])
    e = Expansion(omega_cb=0.3, omega_r=radiation_density(0.67), h=0.67)
    assert np.allclose(e.hubble_ratio(a), hubble_ratio(a, 0.3, radiation_density(0.67)), rtol=1e-14, atol=0)


@pytest.mark.parametrize("extra", CASES)
def test_expansion_against_class(extra):
    pytest.importorskip("classy")

    cosmo = bp.Cosmology(**BASE, **extra)
    c = class_runs.for_cosmology(cosmo)
    z = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0, 1000.0, 1e4])
    e_class = np.array([c.Hubble(zi) for zi in z]) / c.Hubble(0.0)
    assert np.allclose(cosmo.expansion.hubble_ratio(1 / (1 + z)), e_class, rtol=2e-6, atol=0)


@pytest.mark.parametrize("extra", CASES)
def test_growth_against_class(extra):
    pytest.importorskip("classy")

    cosmo = bp.Cosmology(**BASE, **extra)
    c = class_runs.for_cosmology(cosmo)
    z = np.array([0.5, 1.0, 2.0, 3.0, 5.0])
    # CLASS's scale-independent growth is that of cold dark matter and baryons: the growth equation's cb mode
    d = np.asarray(growth_ode.growth(cosmo, z, clustering="cb")) / float(growth_ode.growth(cosmo, 0.0, "cb")[0])
    assert np.allclose(d, [c.scale_independent_growth_factor(zi) for zi in z], rtol=1e-5, atol=0)


def test_differentiable_in_new_parameters():
    def e_half(m_nu, w0):
        return bp.Cosmology(**BASE, m_nu=m_nu, mass_split="single", w0=w0).expansion.hubble_ratio(0.5)
    grads = jax.grad(e_half, argnums=(0, 1))(0.06, -1.0)
    assert all(np.isfinite(float(g)) and float(g) != 0 for g in grads)


def test_analytic_backend_beyond_lcdm():
    # as in CCL, the fits take any cosmology, the massive neutrinos counted in Omega_m (tests/test_ccl_backends.py)
    cosmo = bp.Cosmology(**BASE, m_nu=0.06, mass_split="single", transfer_function="eisenstein_hu")
    assert np.all(np.isfinite(np.asarray(cosmo.transfer(np.array([0.1])))))


def test_massive_species_as_ccl_counts_them():
    """Not an argument: none without mass, one for "single", three otherwise; nonzero masses under jit."""
    assert bp.Cosmology(**BASE).n_massive_nu == 0
    assert bp.Cosmology(**BASE, m_nu=0.06).n_massive_nu == 3
    assert bp.Cosmology(**BASE, m_nu=0.06, mass_split="single").n_massive_nu == 1
    assert bp.Cosmology(**BASE, m_nu=0.07, mass_split="normal").n_massive_nu == 3
    assert jax.jit(lambda m: bp.Cosmology(**BASE, m_nu=m).n_massive_nu * jnp.ones(()))(0.06) == 3
