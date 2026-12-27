"""HMcode-2020 in JAX (backends.nonlinear.hmcode): against CLASS's own HMcode-2020, its feedback, its derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.backends import class_runs
from boltzemu.backends.nonlinear import hmcode

PARAMS = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, A_s=2.1e-9)
K = np.geomspace(1e-3, 10, 120)
Z = np.array([0.0, 1.0, 2.0])
HMCODE_RTOL = 1e-3  # against CLASS's HMcode-2020, without feedback (measured: 0.05%)
FEEDBACK_RTOL = 2e-3  # the feedback suppression against CLASS's, k >= 0.1 1/Mpc, z <= 1 (measured: 0.11%)


def class_hmcode(version, log10_t_agn=None, **neutrinos):
    classy = pytest.importorskip("classy")
    cosmo = bp.Cosmology(**PARAMS, **neutrinos)
    settings = class_runs.settings(
        0.12,
        0.0224,
        0.67,
        0.965,
        A_s=2.1e-9,
        m_nu=float(cosmo.m_nu),
        n_massive=cosmo.n_massive_nu,
        mass_split=cosmo.mass_split,
    )
    settings.update({"non linear": "hmcode", "hmcode_version": version})
    if log10_t_agn is not None:
        settings["log10T_heat_hmcode"] = log10_t_agn
    run = classy.Class()
    run.set(settings)
    run.compute()
    return np.array([class_runs.nonlinear_power(run, K, z) for z in Z])


def ours(version="mead2020", log10_t_agn=None, **neutrinos):
    extra = {"hmcode2020": {"halofit_version": version}}
    if log10_t_agn is not None:
        extra["hmcode2020"]["HMCode_logT_AGN"] = log10_t_agn
    cosmo = bp.Cosmology(**PARAMS, matter_power_spectrum="hmcode2020", extra_parameters=extra, **neutrinos)
    return np.asarray(cosmo.nonlin_matter_power(K, 1 / (1 + Z)))


def test_hmcode_against_class():
    assert np.allclose(ours(), class_hmcode("2020"), rtol=HMCODE_RTOL, atol=0)


@pytest.mark.parametrize("log10_t_agn", [7.6, 8.0])
def test_feedback_against_class(log10_t_agn):
    # the suppression by feedback, on the scales where it acts (CLASS's departs from one at k -> 0, Mead's does not),
    # at z <= 1: at z = 2 the two implementations evolve the feedback differently (0.7% at k = 10 1/Mpc)
    mine = ours("mead2020_feedback", log10_t_agn) / ours()
    theirs = class_hmcode("2020_baryonic_feedback", log10_t_agn) / class_hmcode("2020")
    acting = K >= 0.1
    assert np.allclose(mine[:2, acting], theirs[:2, acting], rtol=FEEDBACK_RTOL, atol=0)
    assert np.allclose(mine[:, K < 1e-2], 1.0, rtol=1e-4, atol=0)


def test_hmcode_is_linear_on_large_scales_and_refuses_cb():
    cosmo = bp.Cosmology(**PARAMS, matter_power_spectrum="hmcode2020")
    assert np.allclose(cosmo.nonlin_matter_power(1e-3, 1.0), cosmo.linear_matter_power(1e-3, 1.0), rtol=1e-3, atol=0)
    with pytest.raises(NotImplementedError, match="all matter"):
        bp.Cosmology(**PARAMS, matter="cb", matter_power_spectrum="hmcode2020").nonlin_matter_power(0.1, 1.0)


def test_hmcode_derivatives():
    k = np.geomspace(0.05, 5, 8)

    def ln_power(theta):
        cosmo = bp.Cosmology(
            omega_cdm=theta[0],
            omega_b=0.0224,
            h=0.67,
            n_s=0.965,
            sigma8=theta[1],
            matter_power_spectrum="hmcode2020",
            extra_parameters={"hmcode2020": {"halofit_version": "mead2020_feedback"}},
            HMCode_logT_AGN=theta[2],
        )
        return jnp.log(cosmo.nonlin_matter_power(k, 0.8))

    point = jnp.array([0.12, 0.8, 7.8])
    exact = np.asarray(jax.jacfwd(ln_power)(point))
    for i, step in enumerate((1e-4, 1e-4, 1e-3)):
        shift = jnp.zeros(3).at[i].set(step)
        finite = np.asarray(ln_power(point + shift) - ln_power(point - shift)) / (2 * step)
        assert np.allclose(exact[:, i], finite, rtol=0, atol=1e-3 * np.abs(finite).max())


@pytest.mark.parametrize(
    "version, log10_t_agn, neutrinos, rtol",
    [
        ("mead2020", None, {}, 2e-3),
        ("mead2020_feedback", 7.8, {}, 2e-3),
        ("mead2020_feedback", 8.3, {}, 2e-3),
        ("mead2020", None, {"m_nu": 0.1}, 3e-3),
        ("mead2020_feedback", 7.8, {"m_nu": 0.1}, 3e-3),
    ],
)
def test_hmcode_against_ccl_with_camb(version, log10_t_agn, neutrinos, rtol):
    # CCL's HMcode-2020 is CAMB's; compared as the boost P_NL / P_L, which takes out the two codes' linear spectra.
    # Measured: 0.06-0.13% in LCDM, feedback included; 0.14-0.21% with massive neutrinos (the reference
    # implementation's simpler neutrino treatment)
    ccl = pytest.importorskip("pyccl")
    pytest.importorskip("camb")
    params = dict(Omega_c=0.12 / 0.67**2, Omega_b=0.0224 / 0.67**2, h=0.67, n_s=0.965, A_s=2.1e-9, **neutrinos)
    settings = {"halofit_version": version}
    if log10_t_agn is not None:
        settings["HMCode_logT_AGN"] = log10_t_agn
    theirs = ccl.Cosmology(
        **params, transfer_function="boltzmann_camb", matter_power_spectrum="camb", extra_parameters={"camb": settings}
    )
    mine = bp.Cosmology(**params, matter_power_spectrum="hmcode2020", extra_parameters={"hmcode2020": settings})
    for a in (1.0, 0.5, 1 / 3):
        boost_mine = np.asarray(mine.nonlin_matter_power(K, a) / mine.linear_matter_power(K, a))
        boost_theirs = ccl.nonlin_matter_power(theirs, K, a) / ccl.linear_matter_power(theirs, K, a)
        assert np.allclose(boost_mine, boost_theirs, rtol=rtol, atol=0)


def test_hmcode_under_jit():
    # every grid step is a Python number: under jit, one taken from a JAX array would be traced
    def power(log10_t_agn):
        cosmo = bp.Cosmology(
            **PARAMS,
            matter_power_spectrum="hmcode2020",
            extra_parameters={"hmcode2020": {"halofit_version": "mead2020_feedback"}},
            HMCode_logT_AGN=log10_t_agn,
        )
        return cosmo.nonlin_matter_power(K, 0.8)

    assert np.allclose(jax.jit(power)(7.8), power(7.8), rtol=1e-10, atol=0)
    assert np.isfinite(np.asarray(jax.jit(jax.jacfwd(power))(7.8))).all()


@pytest.mark.parametrize("neutrinos", [{}, {"m_nu": 0.1}])
def test_angular_cl_with_hmcode(neutrinos):
    # angular_cl tabulates only the spectra its tracers use (without massive neutrinos, only all matter): HMcode,
    # which exists only for all matter, then serves shear and galaxies alike
    cosmo = bp.Cosmology(**PARAMS, **neutrinos, matter_power_spectrum="hmcode2020")
    z = np.linspace(0.0, 3.0, 300)
    n_z = np.exp(-0.5 * ((z - 1.0) / 0.2) ** 2)
    shear = bp.WeakLensingTracer(cosmo, dndz=(z, n_z))
    galaxies = bp.NumberCountsTracer(cosmo, has_rsd=False, dndz=(z, n_z), bias=(z, np.ones_like(z)))
    ell = np.geomspace(20, 3000, 10)
    cl = np.asarray(bp.angular_cl_matrix(cosmo, [shear, galaxies], ell))
    assert np.isfinite(cl).all() and (np.diagonal(cl, axis1=0, axis2=1) > 0).all()


def test_many_redshifts_interpolate_the_boost():
    # an angular spectrum asks for hundreds of redshifts: the boost is computed at HMCODE.redshift_nodes of them and
    # interpolated (measured: 0.01% with feedback and neutrinos, 13 times faster for 600 redshifts)
    cosmo = bp.Cosmology(**PARAMS, m_nu=0.1, matter_power_spectrum="hmcode2020")
    k, z = np.geomspace(1e-3, 30, 60), np.linspace(1e-3, 10, 300)
    interpolated = hmcode.nonlinear_power(cosmo, k, z, "mead2020_feedback")
    exact = hmcode._at_each_redshift(cosmo, k, z, "mead2020_feedback", 7.8)
    assert np.allclose(interpolated, exact, rtol=2e-4, atol=0)
