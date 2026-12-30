"""Spectra called without jax.jit (`cosmology._power_without_jit`): compiled once for all the cosmologies of the same
options, with the values and the errors of the uncompiled calculation."""

import jax
import numpy as np
import pytest

import boltzemu as bp
from boltzemu import constants
from boltzemu.backends.nonlinear import hmcode

PARAMS = dict(omega_b=0.0224, h=0.67, n_s=0.965)
K, A = np.logspace(-3, 1, 60), np.array([1.0, 0.5])
HMCODE = {"matter_power_spectrum": "hmcode2020"}
OPTIONS = {
    "lcdm": {},
    "A_s": dict(sigma8=None, A_s=2.1e-9),
    "neutrinos": dict(m_nu=0.1),
    "cb": dict(m_nu=0.1, matter="cb"),
    "one mass": dict(m_nu=0.1, mass_split="single"),
    "dark energy": dict(m_nu=0.1, w0=-0.9, wa=0.1),
    "hmcode": HMCODE,
    "curved": dict(Omega_k=0.01),
    "neff": dict(Neff=3.2),
    "neff and neutrinos": dict(m_nu=0.1, Neff=3.2),
    "temperature": dict(T_CMB=2.7),
    "neutrino temperature": dict(m_nu=0.1, T_ncdm=0.71),  # computed piece by piece
    "masses": dict(m_nu=[0.05, 0.01]),
    "masses, one zero": dict(m_nu=[0.05, 0.01, 0.0]),  # the zero is dropped, also inside jit
    "one mass and zeros": dict(m_nu=[0.06, 0.0, 0.0]),
    "equal masses": dict(m_nu=[0.03, 0.03, 0.03]),
    "a hierarchy": dict(m_nu=np.asarray(bp.nu_masses(m_nu=0.1, mass_split="normal"))),
}


def cosmology(omega_cdm=0.12, **options):
    return bp.Cosmology(**{"omega_cdm": omega_cdm, "sigma8": 0.81, **PARAMS, **options})


@pytest.mark.parametrize("options", OPTIONS.values(), ids=OPTIONS)
@pytest.mark.parametrize("name", ["linear_matter_power", "nonlin_matter_power"])
def test_the_same_as_with_jit(name, options):
    def power(omega_cdm):
        return getattr(cosmology(omega_cdm, **options), name)(K, A)

    assert np.allclose(power(0.12), jax.jit(power)(0.12), rtol=1e-10, atol=0)


def test_hmcode_at_many_redshifts_keeps_its_nodes():
    # the nodes of the interpolated boost are counted from the redshifts before these become unknown
    z = np.linspace(0, 1, 40)
    cosmo = cosmology(**HMCODE)
    n_nodes = hmcode.redshift_nodes(z)
    assert n_nodes < constants.HMCODE.redshift_nodes
    expected = jax.jit(lambda: hmcode.nonlinear_power(cosmo, K, z, n_nodes=n_nodes))()
    assert np.allclose(cosmo.nonlin_matter_power(K, 1 / (1 + z)), expected, rtol=1e-10, atol=0)


def test_a_new_cosmology_does_not_compile_again(monkeypatch):
    calls = []
    original = hmcode.nonlinear_power
    monkeypatch.setattr(hmcode, "nonlinear_power", lambda *args: calls.append(1) or original(*args))
    k = np.logspace(-2, 0, 17)
    for omega_cdm in (0.11, 0.12, 0.13):
        cosmology(omega_cdm, m_nu=omega_cdm, **HMCODE).nonlin_matter_power(k, 1.0)
    assert len(calls) == 1  # Python runs the function once, to compile it


@pytest.mark.parametrize("name, values", [("Omega_k", (0.01, -0.02)), ("Neff", (3.2, 2.9)), ("T_CMB", (2.7, 2.75))])
def test_nor_does_another_curvature_or_radiation(monkeypatch, name, values):
    calls = []
    original = bp.Cosmology._power
    monkeypatch.setattr(bp.Cosmology, "_power", lambda *args: calls.append(1) or original(*args))
    k = np.logspace(-2, 0, 19)
    cosmology(**{name: values[0]}).linear_matter_power(k, 1.0)
    compiled = len(calls)
    cosmology(**{name: values[1]}).linear_matter_power(k, 1.0)
    assert compiled and len(calls) == compiled


def test_the_errors_name_the_value():
    with pytest.raises(ValueError, match="omega_cdm = 0.15 is outside the training range"):
        cosmology(0.15).nonlin_matter_power(K, 1.0)
    with pytest.raises(ValueError, match="z = 19 is outside the training range"):
        cosmology().linear_matter_power(K, 0.05)
    with pytest.raises(NotImplementedError, match="only with massive neutrinos"):
        cosmology(w0=-0.9).linear_matter_power(K, 1.0)
