"""CCL's arguments of Cosmology that boltzemu takes as CCL does: T_ncdm, Omega_g, baryonic_effects and extra_parameters;
and the physics an emulator of P(k) itself records and checks."""

import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.constants import PHYSICS

PARAMS = dict(Omega_c=0.27, Omega_b=0.049, h=0.67, n_s=0.965, A_s=2.1e-9)
A = np.linspace(0.1, 0.99, 30)


@pytest.mark.parametrize("neutrinos", [dict(m_nu=0.1), dict(m_nu=0.1, T_ncdm=0.71611),
                                       dict(m_nu=0.1, Neff=3.5, T_ncdm=0.70),
                                       dict(m_nu=0.3, mass_split="single", T_ncdm=0.74)])
def test_neutrino_temperature_as_ccl(neutrinos):
    ccl = pytest.importorskip("pyccl")
    mine, theirs = bp.Cosmology(**PARAMS, **neutrinos), ccl.Cosmology(**PARAMS, **neutrinos)
    if "T_ncdm" in neutrinos:                                           # the same temperature: the same universe
        assert np.isclose(float(mine.expansion.omega_nu(1.0)), theirs["Omega_nu_mass"], rtol=2e-5, atol=0)
        assert np.allclose(bp.h_over_h0(mine, A), ccl.h_over_h0(theirs, A), rtol=5e-6, atol=0)
        assert np.allclose(bp.growth_factor(mine, A), ccl.growth_factor(theirs, A), rtol=2e-6, atol=0)
    assert float(mine.T_ncdm) == neutrinos.get("T_ncdm", PHYSICS.neutrino_temperature_ratio)


def test_neutrino_temperature_refuses_what_ccl_refuses():
    with pytest.raises(ValueError, match="unphysical Neff and m_nu"):
        bp.Cosmology(**PARAMS, m_nu=0.1, Neff=2.5)                     # three massive species carry more than 2.5
    assert bp.Cosmology(**PARAMS, m_nu=0.1, Neff=2.5, T_ncdm=0.66).n_massive_nu == 3
    assert bp.Cosmology(**PARAMS, Neff=2.5).n_massive_nu == 0            # without massive neutrinos: no constraint


def test_photon_density_as_ccl():
    ccl = pytest.importorskip("pyccl")
    mine = bp.Cosmology(**PARAMS, Omega_g=1e-4, transfer_function="eisenstein_hu")
    theirs = ccl.Cosmology(**PARAMS, Omega_g=1e-4)
    assert np.allclose(bp.h_over_h0(mine, A), ccl.h_over_h0(theirs, A), rtol=5e-6, atol=0)
    with pytest.raises(ValueError, match="early universe of T_CMB"):
        bp.Cosmology(**PARAMS, Omega_g=1e-4, transfer_function="emulator").linear_matter_power(0.1, 1.0)


def test_baryonic_effects_as_ccl():
    ccl = pytest.importorskip("pyccl")
    k = np.geomspace(0.05, 5, 30)
    models = ((bp.baryons.Schneider15(log10_mc=14.0), ccl.baryons.BaryonsSchneider15(log10Mc=14.0)),
              (bp.baryons.VanDaalen19(fbar=0.6), ccl.baryons.BaryonsvanDaalen19(fbar=0.6)))
    without = np.asarray(bp.Cosmology(**PARAMS).nonlin_matter_power(k, 1.0))
    for mine_model, their_model in models:
        with_baryons = bp.Cosmology(**PARAMS, baryonic_effects=mine_model)
        ratio = np.asarray(with_baryons.nonlin_matter_power(k, 1.0)) / without
        theirs = ccl.Cosmology(**PARAMS, transfer_function="eisenstein_hu")
        assert np.allclose(ratio, their_model.boost_factor(theirs, k, 1.0), rtol=1e-8, atol=0)
        # a boost used as a spectrum of one's own is not applied twice
        boosted = mine_model(k, 1.0, with_baryons)
        assert np.allclose(boosted, with_baryons.nonlin_matter_power(k, 1.0), rtol=1e-12, atol=0)


def test_extra_parameters_as_ccl():
    # CCL's keys, under boltzemu's name for HMcode-2020: CCL's "camb" would say that CAMB runs, and is refused
    extra = {"hmcode2020": {"halofit_version": "mead2020_feedback", "HMCode_logT_AGN": 7.6}}
    cosmo = bp.Cosmology(**PARAMS, matter_power_spectrum="hmcode2020", extra_parameters=extra)
    assert cosmo.hmcode_version == "mead2020_feedback" and float(cosmo.HMCode_logT_AGN) == 7.6
    with pytest.raises(ValueError, match="does not read"):
        bp.Cosmology(**PARAMS, extra_parameters={"hmcode2020": {"kmax": 10}})
    with pytest.raises(ValueError, match="does not read"):
        bp.Cosmology(**PARAMS, extra_parameters={"class": {}})
    with pytest.raises(ValueError, match="halofit_version"):
        bp.Cosmology(**PARAMS, matter_power_spectrum="hmcode2020",
                     extra_parameters={"hmcode2020": {"halofit_version": "takahashi"}})
    with pytest.raises(ValueError, match="does not run CAMB"):
        bp.Cosmology(**PARAMS, matter_power_spectrum="camb")
    with pytest.raises(ValueError, match="does not run CAMB"):
        bp.Cosmology(**PARAMS, matter_power_spectrum="hmcode2020", extra_parameters={"camb": {}})


def test_power_emulators_record_their_physics():
    rng = np.random.default_rng(1)
    k = np.geomspace(1e-3, 1.0, 40)
    omega_cdm = rng.uniform(0.11, 0.13, 40)
    values = np.exp(-np.outer(omega_cdm, np.ones_like(k))) * k ** -1.0
    emulator = bp.emulator.train("linear_power", {"omega_cdm": omega_cdm}, k, values,
                                 physics={"mass_split": "equal"})
    assert emulator.description["physics"]["mass_split"] == "equal"
    base = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, A_s=2.1e-9, transfer_function=emulator)
    equal = bp.Cosmology(**base, m_nu=0.1, mass_split="equal")
    assert np.all(np.isfinite(np.asarray(equal.linear_matter_power(k, 1.0))))
    with pytest.raises(ValueError, match="learnt other physics"):
        bp.Cosmology(**base, m_nu=0.1).linear_matter_power(k, 1.0)             # the normal hierarchy: not its runs
    with pytest.raises(ValueError, match="learnt other physics"):
        bp.Cosmology(**base, Neff=3.5).linear_matter_power(k, 1.0)
    unrecorded = dict(emulator.description)
    unrecorded.pop("physics")
    old = bp.emulator.PowerEmulator(emulator.network, emulator.arrays, unrecorded)
    with pytest.raises(ValueError, match="does not record the physics"):
        bp.Cosmology(**dict(base, transfer_function=old)).linear_matter_power(k, 1.0)
    assert jnp.isfinite(bp.Cosmology(**base).linear_matter_power(0.1, 1.0))
