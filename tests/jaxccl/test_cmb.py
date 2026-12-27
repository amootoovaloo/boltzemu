"""CMB lensing and ISW tracers against CCL, given the same P(k, z) for z <= 10 (CCL extrapolates above with
its growth factor, boltzemu with its own)."""

import warnings

import jax
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.backends.growth import ode
from boltzemu.constants import LIMBER, PHYSICS
from boltzemu.jaxccl import cells

warnings.filterwarnings("ignore")
H = 0.67
Z = np.linspace(0, 3, 600)
NZ = np.exp(-0.5 * ((Z - 1.0) / 0.2) ** 2)
NEUTRINOS = dict(m_nu=0.1, w0=-0.9, wa=-0.3)


def cosmologies(extended):
    ccl = pytest.importorskip("pyccl")
    ours = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81, transfer_function="emulator",
                        **(dict(NEUTRINOS, mass_split="equal") if extended else {}))
    theirs = ccl.Cosmology(Omega_c=0.12 / H**2, Omega_b=0.0224 / H**2, h=H, n_s=0.965, sigma8=0.81, T_CMB=PHYSICS.t_cmb,
                           Neff=PHYSICS.n_eff, transfer_function="eisenstein_hu",
                           **(dict(NEUTRINOS, mass_split="equal") if extended else {}))
    theirs.compute_growth()                                   # CCL extrapolates P above z = 10 with it
    return ccl, ours, theirs


def table(ccl, cosmo, nonlinear):
    """Our P(k, z) of all matter on 0 <= z <= 10, as a CCL Pk2D."""
    z, k = np.linspace(0, 10, 300)[::-1], np.logspace(-5, 3, 600)
    total = cosmo.with_matter("total")
    p = total.nonlin_matter_power(k, 1 / (1 + z)) if nonlinear else total.linear_matter_power(k, 1 / (1 + z))
    return ccl.Pk2D(a_arr=1 / (1 + z), lk_arr=np.log(k), pk_arr=np.log(np.asarray(p)), is_logp=True)


@pytest.mark.parametrize("extended", [False, True])
@pytest.mark.slow
def test_cmb_lensing_against_ccl(extended):
    ccl, cosmo, cc = cosmologies(extended)
    pk = table(ccl, cosmo, nonlinear=True)
    ell = np.geomspace(2, 3000, 15)
    kappa, shear = bp.CMBLensingTracer(cosmo), bp.WeakLensingTracer(cosmo, dndz=(Z, NZ))
    kappa_c, shear_c = ccl.CMBLensingTracer(cc, z_source=LIMBER.z_cmb_source), ccl.WeakLensingTracer(cc, dndz=(Z, NZ))
    tolerance = 5e-4
    for ours, theirs in [((kappa, kappa), (kappa_c, kappa_c)), ((kappa, shear), (kappa_c, shear_c))]:
        mine = np.asarray(bp.angular_cl(cosmo, *ours, ell))
        assert np.max(np.abs(mine / ccl.angular_cl(cc, *theirs, ell, p_of_k_a=pk) - 1)) < tolerance


@pytest.mark.slow
def test_cmb_lensing_cross_with_a_cut_sample():
    # a sample whose n(z) stops where it is not zero: CCL's n(z) is zero beyond, and so is boltzemu's (a grid point
    # just after its last redshift; without it the trapezoid rule spread sources beyond z = 3: 0.6% here)
    ccl, cosmo, cc = cosmologies(False)
    pk = table(ccl, cosmo, nonlinear=True)
    ell = np.geomspace(2, 3000, 15)
    cut = np.exp(-0.5 * ((Z - 2.5) / 0.5) ** 2)
    mine = np.asarray(bp.angular_cl(cosmo, bp.CMBLensingTracer(cosmo), bp.WeakLensingTracer(cosmo, dndz=(Z, cut)),
                                    ell))
    theirs = ccl.angular_cl(cc, ccl.CMBLensingTracer(cc, z_source=LIMBER.z_cmb_source),
                            ccl.WeakLensingTracer(cc, dndz=(Z, cut)), ell, p_of_k_a=pk)
    assert np.max(np.abs(mine / theirs - 1)) < 5e-4


@pytest.mark.parametrize("extended", [False, True])
@pytest.mark.slow
def test_isw_against_ccl(extended):
    # ISW with the growth rate of all matter (neutrinos clustering, as CCL); counts follow cosmo.matter, all matter by
    # default as in CCL, so both terms use P_m
    ccl, cosmo, cc = cosmologies(extended)
    z, k = np.linspace(0, 10, 300)[::-1], np.logspace(-5, 3, 600)
    p_m = np.asarray(cosmo.with_matter("total").linear_matter_power(k, 1 / (1 + z)))

    def table(p):
        return ccl.Pk2D(a_arr=1 / (1 + z), lk_arr=np.log(k), pk_arr=np.log(p), is_logp=True)

    ell = np.geomspace(2, 300, 10)
    counts = bp.NumberCountsTracer(cosmo, has_rsd=False, dndz=(Z, NZ), bias=(Z, 1.5 + 0 * Z))
    counts_c = ccl.NumberCountsTracer(cc, has_rsd=False, dndz=(Z, NZ), bias=(Z, 1.5 + 0 * Z))
    isw, isw_c = bp.ISWTracer(cosmo), ccl.ISWTracer(cc)
    for ours, theirs, pk in [((isw, counts), (isw_c, counts_c), table(p_m)),
                             ((isw, isw), (isw_c, isw_c), table(p_m))]:
        mine = np.asarray(cells.angular_cl(cosmo, *ours, ell, nonlinear=False))
        assert np.max(np.abs(mine / ccl.angular_cl(cc, *theirs, ell, p_of_k_a=pk) - 1)) < 5e-4


def test_growth_rate_of_all_matter_against_ccl():
    ccl, cosmo, cc = cosmologies(extended=True)
    a = 1 / (1 + np.array([0.1, 0.5, 1.0, 2.0, 4.0]))
    f_matter = np.asarray(ode.rate_of_a(a, cosmo.expansion, clustering="matter"))
    f_ccl = ccl.growth_rate(cc, a)
    assert np.allclose(1 - f_matter, 1 - f_ccl, rtol=2e-4, atol=0)
    f_cb = np.asarray(ode.rate_of_a(a, cosmo.expansion, clustering="cb"))   # neutrinos do not cluster: slower
    assert np.all(f_cb < f_matter)
    # CCL's growth, by default: the interpolated rate and the derivative of the solution agree
    assert np.allclose(f_matter, ode.growth_rate(a, None, None, cosmo.expansion), rtol=1e-5, atol=0)


@pytest.mark.slow
def test_power_function_only_below_z_10():
    cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81, transfer_function="emulator")

    def power(k, a, c):
        assert np.min(np.asarray(a)) >= 1 / 11 * (1 - 1e-12), "called above z = 10"
        return 1.01 * c.nonlin_matter_power(k, a)

    kappa, ell = cells.CMBLensing(), np.geomspace(10, 1000, 5)
    assert np.allclose(cells.angular_cl(cosmo, kappa, kappa, ell, power=power),
                       1.01 * cells.angular_cl(cosmo, kappa, kappa, ell), rtol=1e-10, atol=0)


@pytest.mark.slow
def test_galaxy_spectra_unchanged_by_a_cmb_tracer():
    # adding a CMB tracer extends the grid beyond the galaxies, which must not change galaxy-only spectra
    cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81, transfer_function="emulator")
    shear, ell = bp.WeakLensing(Z, NZ), np.geomspace(10, 2000, 8)
    alone = bp.angular_cl(cosmo, shear, shear, ell)
    together = bp.angular_cl_matrix(cosmo, [shear, cells.CMBLensing()], ell)[0, 0]
    assert np.allclose(together, alone, rtol=2e-4, atol=0)


@pytest.mark.slow
def test_cmb_lensing_derivative():
    kappa, ell = cells.CMBLensing(), np.geomspace(10, 1000, 6)

    def total(omega_cdm):
        cosmo = bp.Cosmology(omega_cdm=omega_cdm, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81,
                             transfer_function="emulator")
        return bp.angular_cl(cosmo, kappa, kappa, ell).sum()

    step = 1e-4
    numerical = (total(0.12 + step) - total(0.12 - step)) / (2 * step)
    assert np.isclose(jax.grad(total)(0.12), numerical, rtol=1e-4)
