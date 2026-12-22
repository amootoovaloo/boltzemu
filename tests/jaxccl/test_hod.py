"""Galaxies in the halo model: the HOD profile (CCL's HaloProfileHOD with Profile2ptHOD), its spectra, trispectrum,
super-sample response with the number-counts counterterm, and a halo-model galaxy C_ell; against CCL given
boltzemu's spectra."""

import warnings

import jax
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.constants import PHYSICS
from boltzemu.jaxccl import halos

warnings.filterwarnings("ignore")
H = 0.67
# every parameter away from its default, with redshift evolution
HOD = dict(log10Mmin_0=12.1, log10Mmin_p=0.3, siglnM_0=0.3, siglnM_p=0.1, log10M0_0=12.2, log10M0_p=-0.2,
           log10M1_0=13.4, log10M1_p=0.2, alpha_0=1.1, alpha_p=0.1, fc_0=0.9, fc_p=0.05, bg_0=1.1, bg_p=0.1,
           bmax_0=0.9, bmax_p=-0.1, a_pivot=0.8)
Z = np.linspace(0, 2, 400)
NZ = np.exp(-0.5 * ((Z - 0.6) / 0.1) ** 2)


@pytest.fixture(scope="module")
def setup():
    ccl = pytest.importorskip("pyccl")
    cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81, transfer_function="emulator",
                         growth="ode")
    a, k = np.linspace(1 / 11, 1, 60), np.logspace(-4.5, 2.5, 800)
    spectra = {"pk_linear": cosmo.linear_matter_power, "pk_nonlin": cosmo.nonlin_matter_power}
    cc = ccl.CosmologyCalculator(
        Omega_c=0.12 / H**2, Omega_b=0.0224 / H**2, h=H, n_s=0.965, sigma8=0.81,
        T_CMB=PHYSICS.t_cmb, Neff=PHYSICS.n_eff,
        **{name: {"a": a, "k": k, "delta_matter:delta_matter": np.asarray(f(k, a))}
           for name, f in spectra.items()})
    duffy, duffy_c = halos.ConcentrationDuffy08(mass_def="200m"), ccl.halos.ConcentrationDuffy08(mass_def="200m")
    ours = dict(hod=halos.HaloProfileHOD(mass_def="200m", concentration=duffy, **HOD),
                nfw=halos.HaloProfileNFW(mass_def="200m", concentration=duffy),
                hmc=halos.HMCalculator(mass_function=halos.MassFuncTinker08(), halo_bias=halos.HaloBiasTinker10()))
    theirs = dict(hod=ccl.halos.HaloProfileHOD(mass_def="200m", concentration=duffy_c, **HOD),
                  nfw=ccl.halos.HaloProfileNFW(mass_def="200m", concentration=duffy_c),
                  hmc=ccl.halos.HMCalculator(mass_function=ccl.halos.MassFuncTinker08(mass_def="200m"),
                                             halo_bias=ccl.halos.HaloBiasTinker10(mass_def="200m"), mass_def="200m"),
                  two=ccl.halos.Profile2ptHOD())
    return ccl, cosmo, cc, ours, theirs


@pytest.mark.parametrize("a", [1.0, 0.6])
def test_hod_profile_against_ccl(setup, a):
    ccl, cosmo, cc, ours, theirs = setup
    m, k = np.logspace(11, 15, 5), np.logspace(-3, 1.5, 40)
    for mine, ref in [(ours["hod"].fourier(cosmo, k, m, a), theirs["hod"].fourier(cc, k, m, a)),
                      (ours["hod"].fourier_variance(cosmo, k, m, a), theirs["hod"]._fourier_variance(cc, k, m, a))]:
        mine = np.asarray(mine)
        assert np.all(mine[ref == 0] == 0)                         # no galaxies below the cut-off, in both
        assert np.allclose(mine[ref != 0], ref[ref != 0], rtol=1e-10, atol=0)
    assert np.isclose(ours["hod"].get_normalization(cosmo, a, ours["hmc"]),
                      theirs["hod"].get_normalization(cc, a, hmc=theirs["hmc"]), rtol=1e-5)
    with pytest.raises(ValueError, match="hmc"):
        ours["hod"].get_normalization(cosmo, a)


@pytest.mark.parametrize("a", [1.0, 0.6])
@pytest.mark.slow
def test_galaxy_spectra_against_ccl(setup, a):
    ccl, cosmo, cc, ours, theirs = setup
    k = np.logspace(-3, 1.5, 40)
    p_gg = ccl.halos.halomod_power_spectrum(cc, theirs["hmc"], k, a, theirs["hod"], prof_2pt=theirs["two"])
    assert np.allclose(halos.halomod_power_spectrum(cosmo, ours["hmc"], k, a, ours["hod"]), p_gg, rtol=2e-4, atol=0)
    p_gm = ccl.halos.halomod_power_spectrum(cc, theirs["hmc"], k, a, theirs["hod"], prof2=theirs["nfw"])
    assert np.allclose(halos.halomod_power_spectrum(cosmo, ours["hmc"], k, a, ours["hod"], prof2=ours["nfw"]), p_gm,
                       rtol=2e-4, atol=0)
    t_gggg = ccl.halos.halomod_trispectrum_1h(cc, theirs["hmc"], k[::4], a, theirs["hod"], prof12_2pt=theirs["two"],
                                              prof34_2pt=theirs["two"])
    assert np.allclose(halos.halomod_trispectrum_1h(cosmo, ours["hmc"], k[::4], a, ours["hod"]), t_gggg,
                       rtol=2e-4, atol=0)


def test_ssc_response_with_counterterm_against_ccl(setup):
    # the galaxy response changes sign with k: errors relative to its largest value at each a
    ccl, cosmo, cc, ours, theirs = setup
    k = np.logspace(-3, 1.5, 40)
    tk = ccl.halos.halomod_Tk3D_SSC(cc, theirs["hmc"], theirs["hod"], prof12_2pt=theirs["two"], lk_arr=np.log(k),
                                    a_arr=np.linspace(0.4, 1, 8))
    a, ln_k, _, (expected, _) = tk.get_spline_arrays()
    mine = np.asarray(halos.halomod_ssc_response(cosmo, ours["hmc"], np.exp(ln_k), a, ours["hod"]))
    assert np.all(np.max(np.abs(mine - expected), axis=1) / np.max(np.abs(expected), axis=1) < 3e-3)


@pytest.mark.slow
def test_halo_model_galaxy_cl_and_ssc_covariance_against_ccl(setup):
    ccl, cosmo, cc, ours, theirs = setup
    counts, counts_c = bp.NumberCounts(Z, NZ, 1 + 0 * Z), ccl.NumberCountsTracer(cc, has_rsd=False, dndz=(Z, NZ),
                                                                                 bias=(Z, 1 + 0 * Z))
    ell = np.geomspace(20, 2000, 10)
    pk = halos.halomod_Pk2D(cosmo, ours["hmc"], ours["hod"], a_arr=np.linspace(0.3, 1, 40))
    pk_c = ccl.halos.halomod_Pk2D(cc, theirs["hmc"], theirs["hod"], prof_2pt=theirs["two"],
                                  a_arr=np.linspace(0.3, 1, 40), lk_arr=np.log(np.logspace(-4, 2, 160)))
    expected = ccl.angular_cl(cc, counts_c, counts_c, ell, p_of_k_a=pk_c)
    assert np.allclose(bp.angular_cl(cosmo, counts, counts, ell, p_of_k_a=pk), expected, rtol=3e-3, atol=0)
    # super-sample covariance of galaxy clustering with the HOD response (counterterm included)
    grids = dict(lk_arr=np.log(np.logspace(-4, 2, 200)), a_arr=np.linspace(0.1, 1, 96))
    tk_c = ccl.halos.halomod_Tk3D_SSC(cc, theirs["hmc"], theirs["hod"], prof12_2pt=theirs["two"], **grids)
    a_table = np.sort(1 / (1 + np.concatenate([[0.0], np.geomspace(1e-4, 9, 400)])))
    expected = ccl.covariances.angular_cl_cov_SSC(cc, counts_c, counts_c, ell=ell, t_of_kk_a=tk_c,
                                                  sigma2_B=(a_table, ccl.sigma2_B_disc(cc, a_table, fsky=0.3)))
    tk = halos.halomod_Tk3D_SSC(cosmo, ours["hmc"], ours["hod"])
    mine = np.asarray(bp.angular_cl_cov_SSC(cosmo, counts, counts, ell=ell, t_of_kk_a=tk, fsky=0.3))
    assert np.max(np.abs(mine - expected)) / np.max(np.abs(expected)) < 1e-2


@pytest.mark.slow
def test_hod_parameters_are_differentiable(setup):
    _, cosmo, _, ours, _ = setup
    k = np.logspace(-2, 0.5, 5)

    def total(log10m_min):
        hod = halos.HaloProfileHOD(mass_def="200m", concentration=ours["hod"].concentration,
                                   **{**HOD, "log10Mmin_0": log10m_min})
        return halos.halomod_power_spectrum(cosmo, ours["hmc"], k, 1.0, hod).sum()

    step = 1e-4
    numerical = (total(12.1 + step) - total(12.1 - step)) / (2 * step)
    assert np.isclose(jax.grad(total)(12.1), numerical, rtol=1e-4)


@pytest.mark.slow
def test_two_point_profiles_as_in_ccl(setup):
    # CCL's default for the one-halo term is the plain product, also for the HOD; boltzemu's default for a galaxy
    # profile with itself is the HOD variance, and either can be asked for explicitly
    ccl, cosmo, cc, ours, theirs = setup
    k, a = np.logspace(-3, 1.5, 30), 1.0
    for mine, ref in [(halos.Profile2pt(), ccl.halos.Profile2pt()), (halos.Profile2pt(r_corr=-0.3),
                                                                     ccl.halos.Profile2pt(r_corr=-0.3))]:
        expected = ccl.halos.halomod_power_spectrum(cc, theirs["hmc"], k, a, theirs["hod"], prof_2pt=ref)
        assert np.allclose(halos.halomod_power_spectrum(cosmo, ours["hmc"], k, a, ours["hod"], prof_2pt=mine),
                           expected, rtol=2e-4, atol=0)
    explicit = halos.halomod_power_spectrum(cosmo, ours["hmc"], k, a, ours["hod"], prof_2pt=halos.Profile2ptHOD())
    assert np.allclose(explicit, halos.halomod_power_spectrum(cosmo, ours["hmc"], k, a, ours["hod"]),
                       rtol=1e-12, atol=0)
