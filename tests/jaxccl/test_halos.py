"""The halo model and the non-Gaussian covariances against CCL, given the same linear spectrum (CCL's
CosmologyCalculator with boltzemu's P_lin), so that only the halo-model code is compared."""

import warnings

import jax
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.constants import PHYSICS
from boltzemu.jaxccl import covariances, halos

warnings.filterwarnings("ignore")
H = 0.67
M = np.logspace(10, 15, 6)
Z = np.linspace(0, 3, 600)
NZ_SOURCE = np.exp(-0.5 * ((Z - 1.0) / 0.2) ** 2)
NZ_LENS = np.exp(-0.5 * ((Z - 0.5) / 0.08) ** 2)


def cosmology(neutrinos=False):
    extra = dict(m_nu=0.1, matter="total") if neutrinos else {}
    return bp.Cosmology(
        omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81, transfer_function="emulator", **extra
    )


def calculator(ccl, cosmo, neutrinos=False):
    """CCL with boltzemu's linear and nonlinear spectra (of cosmo.matter) on 0 <= z <= 10."""
    a, k = np.linspace(1 / 11, 1, 60), np.logspace(-4.5, 2.5, 800)
    return ccl.CosmologyCalculator(
        Omega_c=0.12 / H**2,
        Omega_b=0.0224 / H**2,
        h=H,
        n_s=0.965,
        sigma8=0.81,
        T_CMB=PHYSICS.t_cmb,
        Neff=PHYSICS.n_eff,
        **(dict(m_nu=0.1, mass_split="equal") if neutrinos else {}),
        pk_linear={"a": a, "k": k, "delta_matter:delta_matter": np.asarray(cosmo.linear_matter_power(k, a))},
        pk_nonlin={"a": a, "k": k, "delta_matter:delta_matter": np.asarray(cosmo.nonlin_matter_power(k, a))},
    )


@pytest.fixture(scope="module")
def setup():
    ccl = pytest.importorskip("pyccl")
    cosmo = cosmology()
    return ccl, cosmo, calculator(ccl, cosmo)


def models(ccl, md="200m"):
    """Tinker et al. mass function and bias, NFW with Duffy et al. concentration: boltzemu's and CCL's."""
    ours = dict(
        hmc=halos.HMCalculator(
            mass_function=halos.MassFuncTinker08(mass_def=md),
            halo_bias=halos.HaloBiasTinker10(mass_def=md),
            mass_def=md,
        ),
        nfw=halos.HaloProfileNFW(mass_def=md, concentration=halos.ConcentrationDuffy08(mass_def=md)),
    )
    theirs = dict(
        hmc=ccl.halos.HMCalculator(
            mass_function=ccl.halos.MassFuncTinker08(mass_def=md),
            halo_bias=ccl.halos.HaloBiasTinker10(mass_def=md),
            mass_def=md,
        ),
        nfw=ccl.halos.HaloProfileNFW(mass_def=md, concentration=ccl.halos.ConcentrationDuffy08(mass_def=md)),
    )
    return ours, theirs


@pytest.mark.parametrize("a", [1.0, 0.5])
def test_ingredients_against_ccl(setup, a):
    ccl, cosmo, cc = setup
    assert np.allclose(bp.sigmaM(cosmo, M, a), ccl.sigmaM(cc, M, a), rtol=2e-5, atol=0)
    pairs = [
        (halos.MassFuncTinker08(mass_def="200m"), ccl.halos.MassFuncTinker08(mass_def="200m"), 2e-4),
        (halos.MassFuncTinker08(mass_def="500c"), ccl.halos.MassFuncTinker08(mass_def="500c"), 2e-4),
        (halos.MassFuncTinker10(mass_def="vir"), ccl.halos.MassFuncTinker10(mass_def="vir"), 2e-4),
        (
            halos.MassFuncTinker10(mass_def="200m", norm_all_z=True),
            ccl.halos.MassFuncTinker10(mass_def="200m", norm_all_z=True),
            2e-4,
        ),
        (halos.MassFuncSheth99(), ccl.halos.MassFuncSheth99(mass_def="200m", mass_def_strict=False), 2e-4),
        (
            halos.MassFuncSheth99(use_delta_c_fit=True),
            ccl.halos.MassFuncSheth99(mass_def="200m", mass_def_strict=False, use_delta_c_fit=True),
            2e-4,
        ),
        (halos.MassFuncPress74(), ccl.halos.MassFuncPress74(mass_def="200m", mass_def_strict=False), 2e-4),
        (halos.HaloBiasTinker10(mass_def="200c"), ccl.halos.HaloBiasTinker10(mass_def="200c"), 2e-5),
        (halos.HaloBiasSheth99(), ccl.halos.HaloBiasSheth99(mass_def="200m", mass_def_strict=False), 2e-5),
        (halos.ConcentrationDuffy08(mass_def="200c"), ccl.halos.ConcentrationDuffy08(mass_def="200c"), 1e-12),
        (
            halos.ConcentrationDuffy08(mass_def="vir", fc_bar=1.2),
            ccl.halos.ConcentrationDuffy08(mass_def="vir", fc_bar=1.2),
            1e-12,
        ),
    ]
    for ours, theirs, tolerance in pairs:
        assert np.allclose(ours(cosmo, M, a), theirs(cc, M, a), rtol=tolerance, atol=0), type(ours).__name__
    for name in ("200m", "500c", "vir"):
        expected = ccl.halos.MassDef.create_instance(name).get_radius(cc, M, a)
        assert np.allclose(halos._mass_def(name).get_radius(cosmo, M, a), expected, rtol=1e-10, atol=0)
    k = np.logspace(-3, 2, 40)
    for truncated in (True, False):
        ours = halos.HaloProfileNFW(mass_def="200c", concentration=halos.ConcentrationDuffy08(), truncated=truncated)
        concentration = ccl.halos.ConcentrationDuffy08(mass_def="200c")
        theirs = ccl.halos.HaloProfileNFW(mass_def="200c", concentration=concentration, truncated=truncated)
        assert np.allclose(ours.fourier(cosmo, k, M, a), theirs.fourier(cc, k, M, a), rtol=1e-9, atol=0)


@pytest.mark.slow
def test_halo_model_spectra_against_ccl(setup):
    ccl, cosmo, cc = setup
    ours, theirs = models(ccl)
    k = np.logspace(-3, 1.5, 40)
    for a in (1.0, 0.5):
        expected = ccl.halos.halomod_power_spectrum(cc, theirs["hmc"], k, a, theirs["nfw"])
        assert np.allclose(
            halos.halomod_power_spectrum(cosmo, ours["hmc"], k, a, ours["nfw"]), expected, rtol=2e-4, atol=0
        )
        expected = ccl.halos.halomod_trispectrum_1h(cc, theirs["hmc"], k[::4], a, theirs["nfw"])
        assert np.allclose(
            halos.halomod_trispectrum_1h(cosmo, ours["hmc"], k[::4], a, ours["nfw"]), expected, rtol=2e-4, atol=0
        )
    tk = ccl.halos.halomod_Tk3D_SSC(cc, theirs["hmc"], theirs["nfw"], lk_arr=np.log(k), a_arr=np.linspace(0.3, 1, 8))
    expected = np.sqrt(np.diag(tk(k, 1.0)))
    assert np.allclose(halos.halomod_ssc_response(cosmo, ours["hmc"], k, 1.0, ours["nfw"]), expected, rtol=3e-3, atol=0)
    # the options of halomod_power_spectrum
    expected = ccl.halos.halomod_power_spectrum(
        cc, theirs["hmc"], k, 1.0, theirs["nfw"], smooth_transition=lambda a: 0.7, suppress_1h=lambda a: 0.05
    )
    mine = halos.halomod_power_spectrum(
        cosmo, ours["hmc"], k, 1.0, ours["nfw"], smooth_transition=lambda a: 0.7, suppress_1h=lambda a: 0.05
    )
    assert np.allclose(mine, expected, rtol=2e-4, atol=0)


def test_mass_function_of_all_matter_with_neutrinos():
    # matter="total": the spectrum and density of all matter, CCL's convention
    ccl = pytest.importorskip("pyccl")
    cosmo = cosmology(neutrinos=True)
    cc = calculator(ccl, cosmo, neutrinos=True)
    assert np.allclose(
        halos.MassFuncTinker08()(cosmo, M, 1.0),
        ccl.halos.MassFuncTinker08(mass_def="200m")(cc, M, 1.0),
        rtol=2e-4,
        atol=0,
    )


@pytest.mark.slow
def test_covariances_against_ccl(setup):
    ccl, cosmo, cc = setup
    ours, theirs = models(ccl)
    a = np.array([0.9, 0.6, 0.3])
    assert np.allclose(bp.sigma2_B_disc(cosmo, a, fsky=0.3), ccl.sigma2_B_disc(cc, a, fsky=0.3), rtol=3e-3, atol=0)
    # CCL on finer grids (its spline integration, and sigma_B^2 tabulated finely near z = 0)
    grids = dict(lk_arr=np.log(np.logspace(-4, 2, 200)), a_arr=np.linspace(0.1, 1, 96))
    tk_1h = ccl.halos.halomod_Tk3D_1h(cc, theirs["hmc"], theirs["nfw"], **grids)
    tk_ssc = ccl.halos.halomod_Tk3D_SSC(cc, theirs["hmc"], theirs["nfw"], **grids)
    a_table = np.sort(1 / (1 + np.concatenate([[0.0], np.geomspace(1e-4, 9, 400)])))
    variance = (a_table, ccl.sigma2_B_disc(cc, a_table, fsky=0.3))
    ours_1h = halos.halomod_Tk3D_1h(cosmo, ours["hmc"], ours["nfw"])
    ours_ssc = halos.halomod_Tk3D_SSC(cosmo, ours["hmc"], ours["nfw"])
    ell = np.geomspace(20, 3000, 8)
    shear, shear_c = bp.WeakLensing(Z, NZ_SOURCE), ccl.WeakLensingTracer(cc, dndz=(Z, NZ_SOURCE))
    counts = bp.NumberCounts(Z, NZ_LENS, 1.5 + 0 * Z)
    counts_c = ccl.NumberCountsTracer(cc, has_rsd=False, dndz=(Z, NZ_LENS), bias=(Z, 1.5 + 0 * Z))
    for mine, theirs_pair in [((shear, shear), (shear_c, shear_c)), ((counts, shear), (counts_c, shear_c))]:
        expected = ccl.covariances.angular_cl_cov_cNG(
            cc, *theirs_pair, ell=ell, t_of_kk_a=tk_1h, fsky=0.3, integration_method="spline"
        )
        assert np.allclose(
            bp.angular_cl_cov_cNG(cosmo, *mine, ell=ell, t_of_kk_a=ours_1h, fsky=0.3), expected, rtol=1e-2, atol=0
        )
        expected = ccl.covariances.angular_cl_cov_SSC(cc, *theirs_pair, ell=ell, t_of_kk_a=tk_ssc, sigma2_B=variance)
        assert np.allclose(
            bp.angular_cl_cov_SSC(cosmo, *mine, ell=ell, t_of_kk_a=ours_ssc, fsky=0.3), expected, rtol=1e-2, atol=0
        )


@pytest.mark.slow
def test_tk3d_and_derivatives():
    cosmo = cosmology()
    hmc = halos.HMCalculator(mass_function=halos.MassFuncTinker08(), halo_bias=halos.HaloBiasTinker10())
    nfw = halos.HaloProfileNFW(mass_def="200m", concentration=halos.ConcentrationDuffy08(mass_def="200m"))
    # a factorised Tk3D and the full table of the same product: equal on the grid; between its points, the full table
    # is linear on triangles and the product of two linear factors is not, a small difference
    a, ln_k = np.array([0.3, 0.5, 0.65, 0.8, 1.0]), np.log(np.logspace(-3, 1, 160))
    response = halos.halomod_ssc_response(cosmo, hmc, np.exp(ln_k), a, nfw)
    product = response[:, :, None] * response[:, None, :]
    full = covariances.Tk3D(a=a, ln_k=ln_k, table=product)
    factorised = covariances.Tk3D(a=a, ln_k=ln_k, pk1=response)
    k1, k2, at = np.full((2, 4), [0.01, 0.1, 0.3, 1.0]), np.full((2, 3), [0.02, 0.2, 2.0]), np.array([0.5, 0.8])
    on_grid = np.exp(np.broadcast_to(ln_k[::20], (2, 8)))
    assert np.allclose(full(on_grid, on_grid, at), factorised(on_grid, on_grid, at), rtol=1e-10, atol=0)
    assert np.allclose(full(k1, k2, at), factorised(k1, k2, at), rtol=1e-2, atol=0)
    k = np.logspace(-2, 1, 5)

    def total(omega_cdm):
        c = bp.Cosmology(omega_cdm=omega_cdm, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81, transfer_function="emulator")
        return halos.halomod_power_spectrum(c, hmc, k, 1.0, nfw).sum()

    step = 1e-4
    numerical = (total(0.12 + step) - total(0.12 - step)) / (2 * step)
    assert np.isclose(jax.grad(total)(0.12), numerical, rtol=1e-4)


def test_halo_model_compiled_once():
    # a second call, with a new cosmology and new objects of the same kinds, reuses the compiled functions (the
    # halo-model kernels, the growth ODE, halofit's nonlinear scale): nothing is compiled again
    import logging  # noqa: PLC0415

    def spectra(sigma8):
        cosmo = bp.Cosmology(
            omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=sigma8, transfer_function="emulator"
        )
        mass_def = halos.MassDef200m
        concentration = halos.ConcentrationDuffy08(mass_def=mass_def)
        hmc = halos.HMCalculator(
            mass_function=halos.MassFuncTinker08(mass_def=mass_def),
            halo_bias=halos.HaloBiasTinker10(mass_def=mass_def),
            mass_def=mass_def,
        )
        nfw = halos.HaloProfileNFW(mass_def=mass_def, concentration=concentration, fourier_analytic=True)
        k = np.geomspace(1e-3, 10, 64)
        return (
            halos.halomod_power_spectrum(cosmo, hmc, k, 1.0, nfw),
            halos.halomod_power_spectrum(cosmo, hmc, k, np.array([0.5, 1.0]), nfw),
            cosmo.nonlin_matter_power(k, 0.8),
        )

    spectra(0.81)
    compiled = []

    class Count(logging.Handler):
        def emit(self, record):
            if "Compiling" in record.getMessage():
                compiled.append(record.getMessage())

    handler, logger = Count(), logging.getLogger("jax")
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        with jax.log_compiles(True):
            spectra(0.83)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
    assert compiled == []
