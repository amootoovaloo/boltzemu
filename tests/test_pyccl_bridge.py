"""bp.to_ccl and bp.ccl_calculator: the same universe in pyccl, and pyccl running on boltzemu's P(k, z)."""

import importlib.util

import numpy as np
import pytest

import boltzemu as bp
import boltzemu.pyccl_bridge as bridge
from boltzemu.constants import PHYSICS

ccl = pytest.importorskip("pyccl")
H = 0.67
A = np.linspace(0.2, 0.95, 20)
BASE = dict(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81)


def test_parameters_are_set_explicitly():
    cosmo = bp.Cosmology(**BASE, m_nu=0.15, Neff=3.3)
    p = bp.ccl_parameters(cosmo)
    assert p["mass_split"] == "normal"                      # both codes' default
    assert p["T_ncdm"] == PHYSICS.neutrino_temperature_ratio                   # boltzemu's default, not CCL's
    assert bp.ccl_parameters(bp.Cosmology(**BASE, m_nu=0.15, Neff=3.3, T_ncdm=0.72))["T_ncdm"] == 0.72
    assert np.isclose(p["Omega_c"], 0.12 / H**2, rtol=1e-12, atol=0) and p["Neff"] == 3.3
    assert bp.ccl_parameters(bp.Cosmology(**BASE, m_nu=0.06, mass_split="single"))["mass_split"] == "single"
    listed = bp.ccl_parameters(bp.Cosmology(**BASE, m_nu=[0.02, 0.03, 0.05]))
    assert listed["mass_split"] == "list" and listed["m_nu"] == [0.02, 0.03, 0.05]


@pytest.mark.parametrize("extension", [dict(), dict(m_nu=0.15, w0=-0.9, wa=-0.5),
                                       dict(m_nu=0.12, mass_split="normal", Neff=3.3, T_CMB=2.73, Omega_k=0.02),
                                       dict(m_nu=0.12, mass_split="inverted", Omega_k=-0.02),
                                       dict(m_nu=0.06, mass_split="single")])
def test_the_background_is_ccls(extension):
    ours = bp.Cosmology(**BASE, **extension)
    theirs = bp.to_ccl(ours)
    assert np.allclose(ccl.h_over_h0(theirs, A), bp.h_over_h0(ours, A), rtol=1e-5, atol=0)
    assert np.allclose(ccl.comoving_angular_distance(theirs, A), bp.comoving_angular_distance(ours, A),
                       rtol=1e-5, atol=0)


def test_modified_gravity_is_passed():
    ours = bp.Cosmology(**BASE, mg_parametrization=bp.MuSigmaMG(mu_0=0.1, sigma_0=0.05))
    mg = bp.to_ccl(ours).mg_parametrization
    assert (mg.mu_0, mg.sigma_0) == (0.1, 0.05)


@pytest.mark.slow
def test_ccl_on_boltzemus_spectra():
    ours = bp.Cosmology(**BASE, m_nu=0.15, transfer_function="emulator", matter="total")
    theirs = bp.ccl_calculator(ours, k=np.geomspace(1e-5, 1e3, 400))
    k = np.geomspace(1e-3, 5, 50)
    assert np.allclose(ccl.nonlin_matter_power(theirs, k, 0.6), bp.nonlin_matter_power(ours, k, 0.6),
                       rtol=1e-4, atol=0)
    z = np.linspace(0, 3, 600)
    dndz = (z, np.exp(-0.5 * ((z - 0.8) / 0.15) ** 2))
    ell = np.geomspace(10, 3000, 30)
    shear = ccl.WeakLensingTracer(theirs, dndz=dndz)
    mine = bp.WeakLensingTracer(ours, dndz=dndz)
    assert np.allclose(ccl.angular_cl(theirs, shear, shear, ell), bp.angular_cl(ours, mine, mine, ell),
                       rtol=1e-3, atol=0)
    with pytest.raises(ValueError, match="nonlinear"):
        bp.ccl_calculator(ours, nonlinear="takahashi")


def test_class_needed(monkeypatch):
    """Without classy, CCL's CLASS is refused with a clear message; another transfer function is not."""
    real = importlib.util.find_spec
    monkeypatch.setattr(bridge.importlib.util, "find_spec", lambda name: None if name == "classy" else real(name))
    cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81, transfer_function="emulator")
    with pytest.raises(ImportError, match="classy"):
        bp.to_ccl(cosmo)
    assert bp.to_ccl(cosmo, transfer_function="eisenstein_hu") is not None
