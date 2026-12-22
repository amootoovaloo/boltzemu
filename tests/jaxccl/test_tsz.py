"""The thermal SZ effect against CCL, given the same linear spectrum: the GNFW electron-pressure profile, its
halo-model spectra (pressure x pressure, pressure x matter) and the Compton-y angular power spectra."""

import warnings

import numpy as np
import pytest

import boltzemu as bp
from boltzemu.constants import PHYSICS
from boltzemu.jaxccl import halos

warnings.filterwarnings("ignore")
H = 0.67
M = np.logspace(12, 15.5, 5)
Z = np.linspace(0, 3, 600)
NZ = np.exp(-0.5 * ((Z - 1.0) / 0.2) ** 2)
GRIDS = dict(lk_arr=np.log(np.logspace(-4, 3, 200)), a_arr=np.linspace(1 / 7, 1, 48))


@pytest.fixture(scope="module")
def setup():
    ccl = pytest.importorskip("pyccl")
    cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81, transfer_function="emulator")
    a, k = np.linspace(1 / 11, 1, 60), np.logspace(-4.5, 2.5, 800)
    cc = ccl.CosmologyCalculator(Omega_c=0.12 / H**2, Omega_b=0.0224 / H**2, h=H, n_s=0.965, sigma8=0.81,
                                 T_CMB=PHYSICS.t_cmb, Neff=PHYSICS.n_eff,
                                 pk_linear={"a": a, "k": k, "delta_matter:delta_matter":
                                                        np.asarray(cosmo.linear_matter_power(k,
                                                                                             a))})
    # one mass definition throughout (CCL requires it): 500c, that of the GNFW profile
    ours = dict(hmc=halos.HMCalculator(mass_function=halos.MassFuncTinker08(mass_def="500c"),
                                       halo_bias=halos.HaloBiasTinker10(mass_def="500c"), mass_def="500c"),
                nfw=halos.HaloProfileNFW(mass_def="500c", concentration=halos.ConcentrationIshiyama21(mass_def="500c")),
                pressure=halos.HaloProfilePressureGNFW(mass_def="500c"))
    theirs = dict(hmc=ccl.halos.HMCalculator(mass_function=ccl.halos.MassFuncTinker08(mass_def="500c"),
                                             halo_bias=ccl.halos.HaloBiasTinker10(mass_def="500c"), mass_def="500c"),
                  nfw=ccl.halos.HaloProfileNFW(mass_def="500c",
                                               concentration=ccl.halos.ConcentrationIshiyama21(mass_def="500c")),
                  pressure=ccl.halos.HaloProfilePressureGNFW(mass_def="500c"))
    return ccl, cosmo, cc, ours, theirs


@pytest.mark.parametrize("a", [1.0, 0.5])
def test_pressure_profile(setup, a):
    ccl, cosmo, cc, ours, theirs = setup
    k, r = np.logspace(-2, 1.5, 40), np.logspace(-2, 1, 30)
    assert np.allclose(ours["pressure"].fourier(cosmo, k, M, a), theirs["pressure"].fourier(cc, k, M, a),
                       rtol=1e-6, atol=0)
    assert np.allclose(ours["pressure"].real(cosmo, r, M, a), theirs["pressure"].real(cc, r, M, a), rtol=1e-6, atol=0)


@pytest.mark.slow
def test_pressure_spectra(setup):
    ccl, cosmo, cc, ours, theirs = setup
    k = np.logspace(-3, 1, 60)
    for a in (1.0, 0.5):
        pp = np.asarray(halos.halomod_power_spectrum(cosmo, ours["hmc"], k, a, ours["pressure"]))
        pm = np.asarray(halos.halomod_power_spectrum(cosmo, ours["hmc"], k, a, ours["pressure"], prof2=ours["nfw"]))
        assert np.allclose(pp, ccl.halos.halomod_power_spectrum(cc, theirs["hmc"], k, a, theirs["pressure"]),
                           rtol=2e-4, atol=0)
        assert np.allclose(pm, ccl.halos.halomod_power_spectrum(cc, theirs["hmc"], k, a, theirs["pressure"],
                                                                prof2=theirs["nfw"]), rtol=2e-4, atol=0)


@pytest.mark.slow
def test_compton_y_angular_spectra(setup):
    ccl, cosmo, cc, ours, theirs = setup
    ell = np.geomspace(5, 3000, 12)         # low multipoles come from z < 0.01, where the kernel does not vanish
    y, y_c = bp.tSZTracer(cosmo, z_max=3.0), ccl.tSZTracer(cc, z_max=3.0)
    shear, shear_c = bp.WeakLensing(Z, NZ), ccl.WeakLensingTracer(cc, dndz=(Z, NZ))
    pk_yy = halos.halomod_Pk2D(cosmo, ours["hmc"], ours["pressure"], **GRIDS)
    pk_ym = halos.halomod_Pk2D(cosmo, ours["hmc"], ours["pressure"], prof2=ours["nfw"], **GRIDS)
    pk_yy_c = ccl.halos.halomod_Pk2D(cc, theirs["hmc"], theirs["pressure"], **GRIDS)
    pk_ym_c = ccl.halos.halomod_Pk2D(cc, theirs["hmc"], theirs["pressure"], prof2=theirs["nfw"], **GRIDS)
    yy = np.asarray(bp.angular_cl(cosmo, y, y, ell, p_of_k_a=pk_yy))
    ym = np.asarray(bp.angular_cl(cosmo, y, shear, ell, p_of_k_a=pk_ym))
    assert np.allclose(yy, ccl.angular_cl(cc, y_c, y_c, ell, p_of_k_a=pk_yy_c), rtol=2e-3, atol=0)
    assert np.allclose(ym, ccl.angular_cl(cc, y_c, shear_c, ell, p_of_k_a=pk_ym_c), rtol=2e-3, atol=0)
