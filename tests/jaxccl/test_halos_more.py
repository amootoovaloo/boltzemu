"""More halo-model ingredients: the mass functions of Watson, Despali and Bocquet, six concentration-mass
relations, the conversion between mass definitions, and the Hernquist and Einasto profiles; against CCL
(given boltzemu's linear spectrum) and, for Einasto, against brute-force integration (CCL's FFTLog transform
of it is accurate to ~1% only)."""

import warnings

import jax
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import gamma, gammainc

import boltzemu as bp
from boltzemu.constants import PHYSICS
from boltzemu.jaxccl import halos

warnings.filterwarnings("ignore")
H = 0.67
M = np.logspace(10, 15, 6)


@pytest.fixture(scope="module")
def setup():
    ccl = pytest.importorskip("pyccl")
    cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81, transfer_function="emulator",
                         growth="ode")
    a, k = np.linspace(1 / 11, 1, 60), np.logspace(-4.5, 2.5, 800)
    cc = ccl.CosmologyCalculator(Omega_c=0.12 / H**2, Omega_b=0.0224 / H**2, h=H, n_s=0.965, sigma8=0.81,
                                 T_CMB=PHYSICS.t_cmb, Neff=PHYSICS.n_eff,
                                 pk_linear={"a": a, "k": k, "delta_matter:delta_matter":
                                                        np.asarray(cosmo.linear_matter_power(k,
                                                                                             a))})
    return ccl, cosmo, cc


@pytest.mark.parametrize("a", [1.0, 0.5])
def test_mass_functions_against_ccl(setup, a):
    # at z <~ 1: at high redshift CCL's own sigma(M) interpolation (7e-4 at z = 7) dominates the rare-halo tail
    ccl, cosmo, cc = setup
    pairs = [(halos.MassFuncWatson13(mass_def="fof"), ccl.halos.MassFuncWatson13(mass_def="fof")),
             (halos.MassFuncWatson13(mass_def="200m"), ccl.halos.MassFuncWatson13(mass_def="200m")),
             (halos.MassFuncWatson13(mass_def="500c"), ccl.halos.MassFuncWatson13(mass_def="500c")),
             (halos.MassFuncDespali16(), ccl.halos.MassFuncDespali16(mass_def="200m")),
             (halos.MassFuncDespali16(mass_def="vir", ellipsoidal=True),
              ccl.halos.MassFuncDespali16(mass_def="vir", ellipsoidal=True)),
             (halos.MassFuncBocquet16(), ccl.halos.MassFuncBocquet16(mass_def="200m")),
             (halos.MassFuncBocquet16(mass_def="200c", hydro=False), ccl.halos.MassFuncBocquet16(mass_def="200c",
                                                                                                 hydro=False)),
             (halos.MassFuncBocquet16(mass_def="500c"), ccl.halos.MassFuncBocquet16(mass_def="500c"))]
    for ours, theirs in pairs:
        assert np.allclose(ours(cosmo, M, a), theirs(cc, M, a),
                           rtol=2e-4, atol=0), (type(ours).__name__, ours.mass_def.name)
    with pytest.raises(ValueError, match="Bocquet"):
        halos.MassFuncBocquet16(mass_def="vir")


@pytest.mark.parametrize("a", [1.0, 0.5])
@pytest.mark.slow
def test_concentrations_against_ccl(setup, a):
    ccl, cosmo, cc = setup
    pairs = [(halos.ConcentrationBhattacharya13(), ccl.halos.ConcentrationBhattacharya13(mass_def="200c"), 1e-5),
             (halos.ConcentrationBhattacharya13(mass_def="vir"), ccl.halos.ConcentrationBhattacharya13(mass_def="vir"),
              1e-5),
             (halos.ConcentrationKlypin11(), ccl.halos.ConcentrationKlypin11(mass_def="vir"), 1e-12),
             (halos.ConcentrationPrada12(), ccl.halos.ConcentrationPrada12(mass_def="200c"), 1e-5),
             (halos.ConcentrationDiemer15(), ccl.halos.ConcentrationDiemer15(mass_def="200c"), 1e-3),
             # Diemer and Ishiyama use the slope of sigma(M) or P(k): exact here, a spline's in CCL
             (halos.ConcentrationIshiyama21(), ccl.halos.ConcentrationIshiyama21(mass_def="500c"), 1e-3),
             (halos.ConcentrationIshiyama21(mass_def="vir", relaxed=True, Vmax=True),
              ccl.halos.ConcentrationIshiyama21(mass_def="vir", relaxed=True, Vmax=True), 1e-3),
             (halos.ConcentrationIshiyama21(mass_def="200c", relaxed=True),
              ccl.halos.ConcentrationIshiyama21(mass_def="200c", relaxed=True), 1e-3),
             (halos.ConcentrationConstant(4.0), ccl.halos.ConcentrationConstant(4.0, mass_def="200c"), 1e-12)]
    for ours, theirs, tolerance in pairs:
        assert np.allclose(ours(cosmo, M, a), theirs(cc, M, a), rtol=tolerance, atol=0), type(ours).__name__
    duffy, duffy_c = halos.ConcentrationDuffy08(mass_def="200c"), ccl.halos.ConcentrationDuffy08(mass_def="200c")
    for out in ("vir", "200m", "500c"):
        ours = halos.mass_translator(mass_in="200c", mass_out=out, concentration=duffy)(cosmo, M, a)
        theirs = ccl.halos.mass_translator(mass_in="200c", mass_out=out, concentration=duffy_c)(cc, M, a)
        assert np.allclose(ours, theirs, rtol=1e-8, atol=0), out


def test_hernquist_against_ccl(setup):
    ccl, cosmo, cc = setup
    duffy, duffy_c = halos.ConcentrationDuffy08(mass_def="200c"), ccl.halos.ConcentrationDuffy08(mass_def="200c")
    k = np.logspace(-3, 2, 60)
    for truncated in (True, False):
        ours = halos.HaloProfileHernquist(mass_def="200c", concentration=duffy, truncated=truncated)
        theirs = ccl.halos.HaloProfileHernquist(mass_def="200c", concentration=duffy_c, truncated=truncated,
                                                fourier_analytic=True)
        for a in (1.0, 0.5):
            assert np.allclose(ours.fourier(cosmo, k, M, a), theirs.fourier(cc, k, M, a), rtol=1e-9, atol=0)


def einasto_brute_force(cosmo, concentration, m, a, alpha, k, truncated):
    radius = float(halos.MassDef200c.get_radius(cosmo, np.array([m]), a)[0] / a)
    c = float(concentration(cosmo, np.array([m]), a)[0])
    r_s, s = radius / c, 3 / alpha
    norm = m / (np.pi * r_s**3 * 2 ** (2 - s) * alpha ** (s - 1) * np.exp(2 / alpha) * gamma(s)
                * gammainc(s, 2 / alpha * c**alpha))

    def rho(r):
        return norm * np.exp(-2 * ((r / r_s) ** alpha - 1) / alpha)

    upper = radius if truncated else 300 * radius
    return np.array([quad(lambda r: 4 * np.pi * r**2 * rho(r) * np.sinc(kk * r / np.pi), 0, upper, limit=4000)[0]
                     for kk in k])


def test_einasto_against_brute_force_and_ccl(setup):
    ccl, cosmo, cc = setup
    duffy, duffy_c = halos.ConcentrationDuffy08(mass_def="200c"), ccl.halos.ConcentrationDuffy08(mass_def="200c")
    k = np.array([0.03, 0.3, 3.0, 20.0])
    for m in (1e12, 1e14):
        for truncated, tolerance in ((True, 1e-7), (False, 1e-4)):
            profile = halos.HaloProfileEinasto(mass_def="200c", concentration=duffy, alpha=0.2, truncated=truncated)
            mine = np.asarray(profile.fourier(cosmo, k, np.array([m]), 1.0))[0]
            assert np.allclose(mine, einasto_brute_force(cosmo, duffy, m, 1.0, 0.2, k, truncated),
                               rtol=tolerance, atol=0)
    # alpha of Gao et al. from the virial mass, and the profile against CCL's FFTLog (good to ~1%)
    ours = halos.HaloProfileEinasto(mass_def="200c", concentration=duffy)
    theirs = ccl.halos.HaloProfileEinasto(mass_def="200c", concentration=duffy_c)
    assert np.allclose(ours.get_alpha(cosmo, M, 1.0), theirs._get_alpha(cc, M, 1.0), rtol=1e-6, atol=0)
    alpha = float(ours.get_alpha(cosmo, np.array([1e13]), 1.0)[0])
    k = np.array([0.03, 0.3, 3.0])
    mine = np.asarray(ours.fourier(cosmo, k, np.array([1e13]), 1.0))[0]
    assert np.allclose(mine, einasto_brute_force(cosmo, duffy, 1e13, 1.0, alpha, k, False), rtol=1e-4, atol=0)
    # CCL's FFTLog transform is noisy (+-3% between neighbouring k for 1e13 M_sun) and fails for small halos at
    # low k (a hundredfold too large at 1e10 M_sun, k = 1e-3 / Mpc): a coarse check only, where it is sound
    k, masses = np.logspace(-2, 1, 30), M[3:]
    mine, ref = np.asarray(ours.fourier(cosmo, k, masses, 1.0)), theirs.fourier(cc, k, masses, 1.0)
    large = ref > 0.05 * masses[:, None]
    assert np.max(np.abs(mine[large] / ref[large] - 1)) < 5e-2

def test_halo_model_with_new_ingredients(setup):
    ccl, cosmo, cc = setup
    hmc = halos.HMCalculator(mass_function=halos.MassFuncWatson13(mass_def="200c"),
                             halo_bias=halos.HaloBiasTinker10(mass_def="200c"), mass_def="200c")
    hmc_c = ccl.halos.HMCalculator(mass_function=ccl.halos.MassFuncWatson13(mass_def="200c"),
                                   halo_bias=ccl.halos.HaloBiasTinker10(mass_def="200c"), mass_def="200c")
    profile = halos.HaloProfileHernquist(mass_def="200c", concentration=halos.ConcentrationBhattacharya13())
    profile_c = ccl.halos.HaloProfileHernquist(mass_def="200c", fourier_analytic=True,
                                               concentration=ccl.halos.ConcentrationBhattacharya13(mass_def="200c"))
    k = np.logspace(-3, 1.5, 30)
    for a in (1.0, 0.5):                     # a = 1 exactly: Watson et al.'s z = 0 branch inside the compiled loop
        expected = ccl.halos.halomod_power_spectrum(cc, hmc_c, k, a, profile_c)
        assert np.allclose(halos.halomod_power_spectrum(cosmo, hmc, k, a, profile), expected, rtol=3e-4, atol=0)


def test_derivatives_through_root_finding():
    # Ishiyama et al. and the mass translation solve equations: their derivatives come from one Newton step
    def concentration(omega_cdm, model):
        cosmo = bp.Cosmology(omega_cdm=omega_cdm, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81,
                             transfer_function="emulator",
                             growth="pinn")
        return model(cosmo, np.array([1e13]), 1.0)[0]

    translate = halos.mass_translator(mass_in="200c", mass_out="vir", concentration=halos.ConcentrationDuffy08())
    for model in (halos.ConcentrationIshiyama21(), lambda c, m, a: translate(c, m, a)):
        step = 1e-4
        numerical = (concentration(0.12 + step, model) - concentration(0.12 - step, model)) / (2 * step)
        assert np.isclose(jax.grad(concentration)(0.12, model), numerical, rtol=1e-4)


@pytest.mark.parametrize("a", [1.0, 0.5])
def test_friends_of_friends_ingredients_against_ccl(setup, a):
    # Angulo et al. (2012) and Jenkins et al. (2001) mass functions; Sheth et al. (2001) and Bhattacharya et al.
    # (2011) biases; all for friends-of-friends masses
    ccl, cosmo, cc = setup
    pairs = [(halos.MassFuncAngulo12(), ccl.halos.MassFuncAngulo12(), 2e-4),
             (halos.MassFuncJenkins01(), ccl.halos.MassFuncJenkins01(), 2e-4),
             (halos.HaloBiasSheth01(), ccl.halos.HaloBiasSheth01(), 2e-5),
             (halos.HaloBiasBhattacharya11(), ccl.halos.HaloBiasBhattacharya11(), 2e-5)]
    for ours, theirs, rtol in pairs:
        assert np.allclose(ours(cosmo, M, a), theirs(cc, M, a), rtol=rtol, atol=0), type(ours).__name__
