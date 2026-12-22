"""mu-Sigma modified gravity against CCL: growth, power spectra and lensing. Spectra are compared through their ratio
to general relativity (each code with its own transfer function and halofit), growth and Sigma directly."""

import functools
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.backends.transfer import eisenstein_hu
from boltzemu.constants import PHYSICS

warnings.filterwarnings("ignore")
A = np.array([0.3, 0.5, 0.8, 1.0])
K = np.array([0.01, 0.1, 1.0])
ELL = np.array([30.0, 300.0, 3000.0])
Z = np.linspace(0, 3, 600)
NZ = np.where(Z < 0.3, 0.0, np.exp(-0.5 * ((Z - 1.0) / 0.2) ** 2))
MODELS = (dict(mu_0=0.3), dict(sigma_0=0.2), dict(mu_0=-0.3, sigma_0=0.2))


def ours(amplitude=None, transfer_function=lambda k, a, cosmo: jnp.exp(-k), **kw):
    gravity = None if not kw else bp.MuSigmaMG(**kw)
    return bp.Cosmology(Omega_c=0.27, Omega_b=0.05, h=0.67, n_s=0.965, w0=-0.9, wa=-0.3, mg_parametrization=gravity,
                        transfer_function=transfer_function, **(amplitude or dict(sigma8=0.81)))


def theirs(ccl, spectrum="linear", **kw):
    return ccl.Cosmology(Omega_c=0.27, Omega_b=0.05, h=0.67, n_s=0.965, w0=-0.9, wa=-0.3, sigma8=0.81,
                         T_CMB=PHYSICS.t_cmb, Neff=PHYSICS.n_eff,
                         transfer_function="eisenstein_hu", matter_power_spectrum=spectrum,
                         mg_parametrization=ccl.modified_gravity.MuSigmaMG(**kw))


@pytest.mark.parametrize("model", MODELS)
def test_growth_and_linear_power(model):
    ccl = pytest.importorskip("pyccl")
    gr, mg, gr_c, mg_c = ours(), ours(**model), theirs(ccl), theirs(ccl, **model)
    ratio = mg_c.growth_factor_unnorm(A) / gr_c.growth_factor_unnorm(A)
    assert np.allclose(mg.growth_factor_unnorm(A) / gr.growth_factor_unnorm(A),
                       ratio, rtol=1e-5, atol=0)
    assert np.allclose(bp.growth_rate(mg, A), mg_c.growth_rate(A), rtol=1e-4, atol=0)
    # at fixed sigma8 the spectrum today is unchanged; at fixed A_s it follows the growth
    p = np.asarray(mg.linear_matter_power(K, A) / gr.linear_matter_power(K, A))
    expected = [mg_c.linear_matter_power(K, a) / gr_c.linear_matter_power(K, a) for a in A]
    assert np.allclose(p, expected, rtol=1e-4, atol=0) and np.allclose(p[-1], 1.0)
    early = dict(A_s=2.1e-9)
    fixed = ours(early, **model).linear_matter_power(K, A) / ours(early).linear_matter_power(K, A)
    assert np.allclose(fixed, np.repeat(ratio[:, None] ** 2, 3, axis=1), rtol=2e-5, atol=0)


def eisenstein_hu_of_any(k, a, cosmo):
    """Eisenstein & Hu's transfer function for any expansion history (the "eisenstein_hu" backend is LCDM only)."""
    return eisenstein_hu.transfer_of_k(k, cosmo.omega_cdm, cosmo.omega_b)


def spectra(module, cosmo, **kw):
    """Shear, CMB lensing, galaxy counts with magnification, and their cross spectra, from boltzemu or CCL."""
    ones = np.ones_like(Z)
    shear = module.WeakLensingTracer(cosmo, dndz=(Z, NZ))
    kappa = module.CMBLensingTracer(cosmo, z_source=1100.0)
    counts = module.NumberCountsTracer(cosmo, dndz=(Z, NZ), bias=(Z, ones), mag_bias=(Z, ones), has_rsd=False)
    return np.array([module.angular_cl(cosmo, *pair, ELL, **kw) for pair in
                     ((shear, shear), (kappa, kappa), (shear, kappa), (counts, shear), (counts, counts))])


@functools.cache
def lensing(code, spectrum, **kw):
    if code == "ccl":
        ccl = pytest.importorskip("pyccl")
        return spectra(ccl, theirs(ccl, spectrum, **kw))
    return spectra(bp, ours(transfer_function=eisenstein_hu_of_any, **kw), nonlinear=spectrum == "halofit")


@pytest.mark.parametrize("spectrum", ["linear", "halofit"])
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.slow
def test_lensing(model, spectrum):
    ratio = lensing("boltzemu", spectrum, **model) / lensing("boltzemu", spectrum)
    expected = lensing("ccl", spectrum, **model) / lensing("ccl", spectrum)
    assert np.allclose(ratio, expected, rtol=1e-3, atol=0)


def test_kernels_and_options():
    # get_lensing_kernel and get_kappa_kernel are the kernels of general relativity, as in CCL
    gr, mg = ours(), ours(sigma_0=0.2)
    assert np.allclose(bp.get_kappa_kernel(mg, z_source=1100.0, n_samples=100)[1],
                       bp.get_kappa_kernel(gr, z_source=1100.0, n_samples=100)[1], rtol=1e-12, atol=0)
    assert np.allclose(mg.lensing_strength(np.array([1.0])), 1.2, rtol=1e-12, atol=0)
    neutral = ours(mu_0=0.0, sigma_0=0.0)
    assert np.array_equal(np.asarray(neutral.linear_matter_power(K, 1 / 1.5)),
                          np.asarray(gr.linear_matter_power(K, 1 / 1.5)))
    base = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81)
    with pytest.raises(ValueError, match="general relativity"):
        bp.Cosmology(**base, growth="pinn", mg_parametrization=bp.MuSigmaMG(mu_0=0.1))
    with pytest.raises(ValueError, match="general relativity"):
        bp.Cosmology(**base, growth=bp.emulator.load("default/growth"), mg_parametrization=bp.MuSigmaMG(mu_0=0.1))
    with pytest.raises(ValueError, match="does not know mu_0"):
        bp.Cosmology(**base, matter_power_spectrum=lambda k, a, c: k, mg_parametrization=bp.MuSigmaMG(mu_0=0.1))
    with pytest.raises(ValueError, match="MuSigmaMG"):
        bp.Cosmology(**base, mg_parametrization=0.1)
    with pytest.raises(NotImplementedError, match="scale-dependent"):
        bp.MuSigmaMG(mu_0=0.1, c1_mg=1.3)
    bp.Cosmology(**base, growth="pinn", mg_parametrization=bp.MuSigmaMG(sigma_0=0.1))      # Sigma alone: no growth


@pytest.mark.slow
def test_derivatives_and_neutrinos():
    # with the emulator and massive neutrinos; exact derivatives in (mu_0, sigma_0) against finite differences
    shear = bp.WeakLensing(Z, NZ)

    def cl(p):
        cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81, m_nu=0.15, n_massive_nu=3,
                             transfer_function="emulator", mg_parametrization=bp.MuSigmaMG(mu_0=p[0], sigma_0=p[1]))
        return bp.angular_cl(cosmo, shear, shear, ELL)

    p = jnp.array([0.1, 0.1])
    exact = np.asarray(jax.jit(jax.jacfwd(cl))(p))
    for i in range(2):
        step = jnp.zeros(2).at[i].set(1e-3)
        assert np.allclose(exact[:, i], (cl(p + step) - cl(p - step)) / 2e-3, rtol=1e-4, atol=0)
