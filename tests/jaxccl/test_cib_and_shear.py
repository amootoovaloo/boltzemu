"""The CIB emissivity (Shang et al. 2012) and the intrinsic shear of satellites (Fortuna et al. 2021) against CCL,
given the same linear spectrum, and against brute-force integrals; and their angular power spectra."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import spherical_jn

import boltzemu as bp
from boltzemu.constants import PHYSICS
from boltzemu.jaxccl import halos

warnings.filterwarnings("ignore")
H = 0.67
K = np.logspace(-2, 1, 12)
Z = np.linspace(0, 3, 600)
NZ = np.where(Z < 0.3, 0.0, np.exp(-0.5 * ((Z - 1.0) / 0.2) ** 2))
GRIDS = dict(lk_arr=np.log(np.logspace(-4, 3, 120)), a_arr=np.linspace(1 / 7, 1, 32))
HOD = dict(log10Mmin_0=12.1, log10M1_0=13.4, log10M0_0=11.0)


def cosmology(sigma8=0.81):
    return bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=sigma8, transfer_function="emulator")


def ingredients(h):
    """The same halo model from boltzemu's or CCL's halos."""
    duffy = dict(mass_def="200m", concentration=h.ConcentrationDuffy08(mass_def="200m"))
    return dict(hmc=h.HMCalculator(mass_function=h.MassFuncTinker08(mass_def="200m"),
                                   halo_bias=h.HaloBiasTinker10(mass_def="200m"), mass_def="200m"), duffy=duffy,
                nfw=h.HaloProfileNFW(**duffy), low=h.HaloProfileCIBShang12(nu_GHz=217.0, **duffy),
                high=h.HaloProfileCIBShang12(nu_GHz=857.0, **duffy))


@pytest.fixture(scope="module")
def setup():
    ccl = pytest.importorskip("pyccl")
    cosmo = cosmology()
    a, k = np.linspace(1 / 11, 1, 60), np.logspace(-4.5, 2.5, 800)
    cc = ccl.CosmologyCalculator(Omega_c=0.12 / H**2, Omega_b=0.0224 / H**2, h=H, n_s=0.965, sigma8=0.81,
                                 T_CMB=PHYSICS.t_cmb, Neff=PHYSICS.n_eff,
                                 pk_linear={"a": a, "k": k, "delta_matter:delta_matter":
                                                        np.asarray(cosmo.linear_matter_power(k,
                                                                                             a))})
    return ccl, cosmo, cc, ingredients(halos), ingredients(ccl.halos)


def test_cib_spectrum_and_satellites(setup):
    _, _, _, ours, theirs = setup
    for nu in (100.0, 2000.0, 8000.0):                                   # both sides of the joining frequency
        assert np.allclose(ours["low"].spectrum(nu, 0.4), theirs["low"]._spectrum(np.array([nu]), 0.4), rtol=1e-12,
                           atol=0)
    m = np.array([3e10, 1e12, 1e15])

    def brute_force(mass):
        def integrand(x):
            ratio = 10**x / mass
            return 0.3 * ratio**-0.7 * np.exp(-9.9 * ratio**2.5) * float(ours["low"].luminosity(x, 1.0)) * np.log(10)
        return quad(integrand, 10, np.log10(mass) + 1, epsrel=1e-10, limit=300)[0]

    assert np.allclose(ours["low"].satellite_luminosity(jnp.asarray(m), 1.0), [brute_force(x) for x in m], rtol=1e-8,
                       atol=0)
    assert float(ours["low"].satellite_luminosity(jnp.array([1e9]), 1.0)[0]) == 0.0


@pytest.mark.parametrize("a", [1.0, 0.4])
@pytest.mark.slow
def test_cib_power_spectra(setup, a):
    ccl, cosmo, cc, ours, theirs = setup
    pairs = [("low", "low", halos.Profile2ptCIB(), ccl.halos.Profile2ptCIB()),
             ("low", "high", halos.Profile2ptCIB(), ccl.halos.Profile2ptCIB()), ("low", "nfw", None, None)]
    for first, second, mine, ccls in pairs:
        p = halos.halomod_power_spectrum(cosmo, ours["hmc"], K, a, ours[first], prof2=ours[second], prof_2pt=mine)
        expected = ccl.halos.halomod_power_spectrum(cc, theirs["hmc"], K, a, theirs[first], prof2=theirs[second],
                                                    prof_2pt=ccls)
        assert np.allclose(p, expected, rtol=2e-4, atol=0), (first, second)
    with pytest.raises(TypeError, match="CIB"):
        halos.halomod_power_spectrum(cosmo, ours["hmc"], K, a, ours["low"], prof2=ours["nfw"],
                                     prof_2pt=halos.Profile2ptCIB())


@pytest.mark.slow
def test_cib_angular_spectrum(setup):
    # from z = 0.3: at ell = 10 CCL is 0.5% off a direct integral if the kernel reaches z = 0 (boltzemu 0.01%)
    ccl, cosmo, cc, ours, theirs = setup
    ell = np.geomspace(10, 3000, 8)
    cib, cib_c = bp.CIBTracer(cosmo, z_min=0.3), ccl.CIBTracer(cc, z_min=0.3)
    pk = halos.halomod_Pk2D(cosmo, ours["hmc"], ours["low"], prof2=ours["high"], prof_2pt=halos.Profile2ptCIB(),
                            **GRIDS)
    pk_c = ccl.halos.halomod_Pk2D(cc, theirs["hmc"], theirs["low"], prof2=theirs["high"],
                                  prof_2pt=ccl.halos.Profile2ptCIB(), **GRIDS)
    assert np.allclose(bp.angular_cl(cosmo, cib, cib, ell, p_of_k_a=pk),
                       ccl.angular_cl(cc, cib_c, cib_c, ell, p_of_k_a=pk_c), rtol=1e-3, atol=0)


@pytest.mark.parametrize("b", [0, -2, -1])
def test_satellite_shear_profile(setup, b):
    # against the definition: sum over l of (-1)^(l/2) (2 l + 1) f_l int r^2 gamma(r) u(r) j_l(k r) dr, CCL's f_l and
    # real-space profile (its default Fourier transform, FFTLog, is accurate to ~1% only)
    ccl, cosmo, cc, ours, theirs = setup
    mine = halos.SatelliteShearHOD(b=b, **HOD, **ours["duffy"])
    ccls = ccl.halos.SatelliteShearHOD(b=b, **HOD, **theirs["duffy"])
    m = np.array([1e12, 1e14])
    transform = np.asarray(mine._satellite_fourier(cosmo, K, m, 1.0))
    for i, mass in enumerate(m):
        radius = float(halos.MassDef200m.get_radius(cosmo, jnp.array([mass]), 1.0)[0]) * (1 - 1e-12)
        r = np.concatenate([np.linspace(1e-7, 0.06, 20001), np.linspace(0.06, radius, 60001)[1:]])
        f = r**2 * ccls._real(cc, r, np.array([mass]), 1.0)[0]
        expected = np.array([sum((-1) ** (ell // 2) * (2 * ell + 1) * ccls._angular_fl[ell // 2 - 1, 0]
                                 * np.trapezoid(f * spherical_jn(ell, k * r), r) for ell in (2, 4, 6)) for k in K])
        assert np.abs(transform[i] - expected).max() < 5e-5 * np.abs(expected).max()


@pytest.mark.slow
def test_satellite_shear_spectra(setup):
    ccl, cosmo, cc, ours, theirs = setup
    mine = halos.SatelliteShearHOD(**HOD, **ours["duffy"])
    ccls = ccl.halos.SatelliteShearHOD(integration_method="simpson", **HOD, **theirs["duffy"])
    p_mi = np.asarray(halos.halomod_power_spectrum(cosmo, ours["hmc"], K, 1.0, ours["nfw"], prof2=mine, get_2h=False))
    p_ii = halos.halomod_power_spectrum(cosmo, ours["hmc"], K, 1.0, mine, get_2h=False)
    assert np.all(p_mi < 0)                                                  # satellites point to the centre
    assert np.allclose(p_mi, ccl.halos.halomod_power_spectrum(cc, theirs["hmc"], K, 1.0, theirs["nfw"], prof2=ccls,
                                                              get_2h=False), rtol=2e-3, atol=0)
    assert np.allclose(p_ii, ccl.halos.halomod_power_spectrum(cc, theirs["hmc"], K, 1.0, ccls, get_2h=False,
                                                              prof_2pt=ccl.halos.Profile2ptHOD()), rtol=1e-3, atol=0)
    grids = dict(lk_arr=np.log(np.logspace(-3, 2, 60)), a_arr=np.linspace(0.3, 1, 12))
    ell, ones = np.geomspace(30, 3000, 6), np.ones_like(Z)
    pk = halos.halomod_Pk2D(cosmo, ours["hmc"], ours["nfw"], prof2=mine, get_2h=False, **grids)
    pk_c = ccl.halos.halomod_Pk2D(cc, theirs["hmc"], theirs["nfw"], prof2=ccls, get_2h=False, **grids)
    alone = dict(dndz=(Z, NZ), has_shear=False, ia_bias=(Z, ones), use_A_ia=False)
    cl = np.asarray(bp.angular_cl(cosmo, bp.WeakLensing(Z, NZ), bp.WeakLensingTracer(cosmo, **alone), ell, p_of_k_a=pk))
    cl_c = ccl.angular_cl(cc, ccl.WeakLensingTracer(cc, dndz=(Z, NZ)), ccl.WeakLensingTracer(cc, **alone), ell,
                          p_of_k_a=pk_c)
    assert np.all(cl < 0) and np.allclose(cl, cl_c, rtol=2e-3, atol=0)
    with pytest.raises(ValueError, match="ia_bias"):
        bp.WeakLensingTracer(cosmo, dndz=(Z, NZ), has_shear=False)
    with pytest.raises(ValueError, match="lmax"):
        halos.SatelliteShearHOD(lmax=14, **ours["duffy"])


@pytest.mark.slow
def test_derivatives(setup):
    _, _, _, ours, _ = setup
    ell = np.array([100.0, 1000.0])
    grids = dict(lk_arr=np.log(np.logspace(-3, 2, 40)), a_arr=np.linspace(0.3, 1, 8))

    def cib(p):
        cosmo = cosmology(p[0])
        emission = halos.HaloProfileCIBShang12(nu_GHz=217.0, T0=p[1], beta=p[2], **ours["duffy"])
        tracer = bp.CIBTracer(cosmo, z_max=2.3)
        pk = halos.halomod_Pk2D(cosmo, ours["hmc"], emission, **grids)
        return bp.angular_cl(cosmo, tracer, tracer, ell, p_of_k_a=pk)

    def shear(p):
        cosmo = cosmology(p[0])
        satellites = halos.SatelliteShearHOD(a1h=p[1], **{**HOD, "log10M1_0": p[2]}, **ours["duffy"])
        return halos.halomod_power_spectrum(cosmo, ours["hmc"], K[:3], 1.0, ours["nfw"], prof2=satellites, get_2h=False)

    for f, p in ((cib, jnp.array([0.81, 24.4, 1.75])), (shear, jnp.array([0.81, 1e-3, 13.4]))):
        exact = np.asarray(jax.jit(jax.jacfwd(f))(p))
        for i in range(3):
            step = jnp.zeros(3).at[i].set(1e-3 * p[i])
            assert np.allclose(exact[:, i], (f(p + step) - f(p - step)) / (2e-3 * p[i]), rtol=1e-3, atol=0)
