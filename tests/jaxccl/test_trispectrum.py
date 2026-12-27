"""The halo-model trispectrum of two, three and four halos, and the super-sample response with linear bias.

The reference is an independent calculation: perturbation-theory kernels built from the wavevectors (F3 by its
recursion), a dense quadrature over the angle and one mass integral for each pair of wavenumbers. It uses an analytic
linear spectrum, because in squeezed configurations the term of four halos depends on the curvature of P(k), which is
not smooth for the emulated one. CCL is compared for four equal profiles only: see the notes in halos/pk_4pt.py."""

import itertools
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.constants import PHYSICS
from boltzemu.jaxccl import halos

warnings.filterwarnings("ignore")
H, A = 0.67, 0.8
K = np.geomspace(1e-3, 5, 6)
COSMO = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81, transfer_function="emulator")
DUFFY = halos.ConcentrationDuffy08(mass_def="200c")
MATTER = halos.HaloProfileNFW(mass_def="200c", concentration=DUFFY)
GALAXIES = halos.HaloProfileHOD(mass_def="200c", concentration=DUFFY)
DUST = halos.HaloProfileCIBShang12(mass_def="200c", concentration=DUFFY, nu_GHz=217.0)
HMC = halos.HMCalculator(mass_function=halos.MassFuncTinker08(mass_def="200c"),
                         halo_bias=halos.HaloBiasTinker10(mass_def="200c"), mass_def="200c")
TERMS = ("2h_22", "2h_13", "3h", "4h")


def smooth(k, a):
    """The spectrum of Bardeen et al. (1986): no features, analytic."""
    q = k / 0.12
    transfer = jnp.log(1 + 2.34 * q) / (2.34 * q) * (
        1 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 + (6.71 * q) ** 4) ** -0.25
    return 4e6 * a**2 * k**0.965 * transfer**2


def smooth_of_a(k, a, cosmo):
    return smooth(k, a)


def dot(p, q):
    return np.sum(p * q, axis=-1)


def alpha(p, q):
    return dot(p + q, p) / dot(p, p)


def beta(p, q):
    return dot(p + q, p + q) * dot(p, q) / (2 * dot(p, p) * dot(q, q))


def f2(p, q):
    return (5 * (alpha(p, q) + alpha(q, p)) / 2 + 2 * beta(p, q)) / 7


def g2(p, q):
    return (3 * (alpha(p, q) + alpha(q, p)) / 2 + 4 * beta(p, q)) / 7


def f3(*vectors):
    """The symmetrised F3, without the terms in which two of the wavevectors cancel."""
    total = 0.0
    for p, q, s in itertools.permutations(vectors):
        if np.abs(q + s).max() > 1e-14:
            total = total + 7 * alpha(p, q + s) * f2(q, s) + 2 * beta(p, q + s) * g2(q, s)
        if np.abs(p + q).max() > 1e-14:
            total = total + g2(p, q) * (7 * alpha(p + q, s) + 2 * beta(p + q, s))
    return total / 18 / 6


def perturbation_theory(k1, k2):
    """(<P>, <B>, <T>) of tree level, averaged over the angle."""
    x, w = np.polynomial.legendre.leggauss(24)
    edges = np.concatenate([[0], np.geomspace(1e-7, 0.5, 40), np.linspace(0.5, np.pi, 12)[1:]])
    phi = (edges[:-1, None] + 0.5 * np.diff(edges)[:, None] * (x + 1)).ravel()
    w = (0.5 * np.diff(edges)[:, None] * w).ravel() / np.pi
    v1 = np.stack([np.full_like(phi, k1), 0 * phi], -1)
    v2 = -k2 * np.stack([np.cos(phi), np.sin(phi)], -1)
    p1, p2, p = (np.asarray(smooth(jnp.asarray(v), A))
                 for v in (k1, k2, np.sqrt((k1 - k2) ** 2 + 4 * k1 * k2 * np.sin(phi / 2) ** 2)))
    f_1, f_2 = f2(v1 + v2, -v1), f2(v1 + v2, -v2)
    bispectrum = 2 * np.sum(w * (p1 * p2 * f2(v1, v2) + p * p1 * f_1 + p * p2 * f_2))
    trispectrum = np.sum(w * (12 * (p1**2 * p2 * f3(v1, -v1, v2) + p2**2 * p1 * f3(v2, -v2, v1))
                              + 8 * p * (f_1 * p1 + f_2 * p2) ** 2))
    return np.sum(w * p), bispectrum, trispectrum


@pytest.fixture(scope="module")
def tree_level():
    return {(i, j): perturbation_theory(K[j], K[i]) for i in range(len(K)) for j in range(len(K))}


@pytest.mark.parametrize("names", ["mm,mm", "mm,gg", "mg,mg", "mg,gg"])
@pytest.mark.slow
def test_against_an_independent_calculation(tree_level, names):
    profiles = [MATTER if n == "m" else GALAXIES for n in names.replace(",", "")]
    mf, _, bf, mbf0 = HMC.ingredients(COSMO, A)
    weights = np.array(HMC._weights() * mf * bf)
    weights[0] += float(mbf0)
    u = [np.asarray(p.fourier(COSMO, K, HMC.mass, A)) for p in profiles]
    u34 = np.asarray(GALAXIES.fourier_variance(COSMO, K, HMC.mass, A)) if names.endswith("gg") else u[2] * u[3]
    norm = np.prod([float(p.get_normalization(COSMO, A, HMC)) for p in profiles])
    expected = {term: np.zeros((len(K), len(K))) for term in TERMS}
    p = np.asarray(smooth(jnp.asarray(K), A))

    def over_mass(*factors):
        return np.sum(weights * np.prod(factors, axis=0))

    for (i, j), (p_sum, bispectrum, trispectrum) in tree_level.items():
        a, b, c, d = u[0][:, j], u[1][:, j], u[2][:, i], u[3][:, i]
        i1, i2, i3, i4 = (over_mass(v) for v in (a, b, c, d))
        expected["2h_22"][i, j] = p_sum * (over_mass(a, c) * over_mass(b, d) + over_mass(a, d) * over_mass(b, c))
        expected["2h_13"][i, j] = (p[j] * (i1 * over_mass(b, u34[:, i]) + i2 * over_mass(a, u34[:, i]))
                                   + p[i] * (i3 * over_mass(d, a, b) + i4 * over_mass(c, a, b)))
        expected["3h"][i, j] = bispectrum * (i1 * i3 * over_mass(b, d) + i1 * i4 * over_mass(b, c)
                                             + i2 * i3 * over_mass(a, d) + i2 * i4 * over_mass(a, c))
        expected["4h"][i, j] = trispectrum * i1 * i2 * i3 * i4
    for term in TERMS:
        ours = getattr(halos, "halomod_trispectrum_" + term)(
            COSMO, HMC, K, A, profiles[0], prof2=profiles[1], prof3=profiles[2], prof4=profiles[3],
            p_of_k_a=smooth_of_a)
        assert np.allclose(ours, expected[term] / norm, rtol=1e-4, atol=0), term


@pytest.fixture(scope="module")
def ccl_setup():
    ccl = pytest.importorskip("pyccl")
    a, k = np.linspace(1 / 11, 1, 60), np.logspace(-4.5, 2.5, 800)
    cc = ccl.CosmologyCalculator(Omega_c=0.12 / H**2, Omega_b=0.0224 / H**2, h=H, n_s=0.965, sigma8=0.81,
                                 T_CMB=PHYSICS.t_cmb, Neff=PHYSICS.n_eff,
                                 pk_linear={"a": a, "k": k, "delta_matter:delta_matter":
                                                        np.asarray(COSMO.linear_matter_power(k, a))})
    h = ccl.halos
    hmc = h.HMCalculator(mass_function=h.MassFuncTinker08(mass_def="200c"),
                         halo_bias=h.HaloBiasTinker10(mass_def="200c"), mass_def="200c")
    matter = h.HaloProfileNFW(mass_def="200c", concentration=h.ConcentrationDuffy08(mass_def="200c"))
    k, a = np.geomspace(1e-6, 1e3, 4000), np.linspace(0.3, 1, 15)
    spectrum = ccl.Pk2D(a_arr=a, lk_arr=np.log(k), is_logp=True,
                        pk_arr=np.log([np.asarray(smooth(jnp.asarray(k), x)) for x in a]))
    return ccl, cc, hmc, matter, spectrum


@pytest.mark.parametrize("term", TERMS)
def test_matter_against_ccl(ccl_setup, term):
    ccl, cc, hmc, matter, spectrum = ccl_setup
    ours = getattr(halos, "halomod_trispectrum_" + term)(COSMO, HMC, K, A, MATTER, p_of_k_a=smooth_of_a)
    theirs = getattr(ccl.halos, "halomod_trispectrum_" + term)(cc, hmc, K, A, matter, p_of_k_a=spectrum)
    assert np.allclose(ours, theirs, rtol=3e-4, atol=0)


def test_ssc_with_linear_bias_against_ccl(ccl_setup):
    ccl, cc, hmc, matter, spectrum = ccl_setup
    grids = dict(lk_arr=np.log(np.geomspace(1e-3, 5, 12)), a_arr=np.linspace(0.4, 1, 7))
    for choice in ({}, dict(bias1=1.5, bias2=2.0, bias3=0.8, is_number_counts1=True, is_number_counts3=True)):
        ours = halos.halomod_Tk3D_SSC_linear_bias(COSMO, HMC, prof=MATTER, p_of_k_a=smooth_of_a, **grids, **choice)
        theirs = ccl.halos.halomod_Tk3D_SSC_linear_bias(cc, hmc, prof=matter, p_of_k_a=spectrum, **grids, **choice)
        pk1, pk2 = theirs.get_spline_arrays()[-1]
        assert np.allclose(ours.pk1, pk1, rtol=3e-4, atol=0) and np.allclose(ours.pk2, pk2, rtol=3e-4, atol=0)


@pytest.mark.parametrize("profiles", [(MATTER, GALAXIES), (DUST, DUST)], ids=["matter-galaxies", "cib"])
@pytest.mark.slow
def test_the_whole_table_is_the_sum_of_its_terms(profiles):
    # the CIB with itself has a pair term of its own (no central with itself), which every term has to use
    a, ln_k = np.array([0.5, 1.0]), np.log(np.geomspace(1e-3, 10, 12))
    kinds = dict(prof2=profiles[1], a_arr=a, lk_arr=ln_k)
    table = halos.halomod_Tk3D_cNG(COSMO, HMC, profiles[0], use_log=False, **kinds).table
    total = sum(getattr(halos, "halomod_trispectrum_" + term)(COSMO, HMC, np.exp(ln_k), a, profiles[0],
                                                              prof2=profiles[1]) for term in ("1h",) + TERMS)
    assert np.allclose(table, jnp.swapaxes(total, 1, 2), rtol=1e-10, atol=0)
    logged = halos.halomod_Tk3D_cNG(COSMO, HMC, profiles[0], **kinds)
    assert logged.is_log and np.allclose(jnp.exp(logged.table), table, rtol=1e-10, atol=0)


def test_four_halos_scale_as_the_sixth_power_of_sigma8():
    def total(sigma8):
        cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=sigma8,
                             transfer_function="emulator")
        return jnp.sum(halos.halomod_trispectrum_4h(cosmo, HMC, np.array([0.005, 0.02]), 1.0, MATTER))

    value, slope = jax.value_and_grad(total)(0.81)
    assert np.allclose(slope * 0.81 / value, 6.0, rtol=1e-2, atol=0)


def test_correlations_between_different_wavenumbers_as_ccl():
    # at two wavenumbers every two-point profile is the product of the two (CCL's diag=False): the HOD's too
    plain = halos.halomod_trispectrum_2h_22(COSMO, HMC, K, A, GALAXIES, prof13_2pt=halos.Profile2pt())
    hod = halos.halomod_trispectrum_2h_22(COSMO, HMC, K, A, GALAXIES, prof13_2pt=halos.Profile2ptHOD())
    assert np.allclose(hod, plain, rtol=1e-12, atol=0)
    with pytest.raises(TypeError, match="Profile2pt"):
        halos.halomod_trispectrum_2h_22(COSMO, HMC, K, A, GALAXIES, prof13_2pt="plain")


@pytest.fixture(scope="module")
def shear_covariance():
    """The connected covariance of cosmic shear, for a source bin tabulated to z = 3 (a coarse redshift grid)."""
    z = np.linspace(0, 3, 600)
    sources = np.where(z > 0.2, np.exp(-0.5 * ((z - 1) / 0.2) ** 2), 0.0)
    shear = bp.WeakLensingTracer(COSMO, dndz=(z, sources))
    ell = np.array([10.0, 50.0, 300.0, 2000.0])

    def covariance(trispectrum):
        return np.asarray(bp.angular_cl_cov_cNG(COSMO, shear, shear, ell=ell, t_of_kk_a=trispectrum, fsky=0.3))

    return covariance, (z, sources), ell


@pytest.mark.slow
def test_covariance_with_tables_against_the_exact_trispectrum(shear_covariance):
    # the trispectrum evaluated at each k1, k2 and a of the projection, without a table. The ridge at k1 = k2 makes
    # the diagonal 8% too large with bilinear interpolation of the default table
    covariance, _, _ = shear_covariance

    def exact(k1, k2, a):
        def one(point):
            k, a = jnp.clip(point[0], 1e-4, 1e2), jnp.clip(point[1], 0.1, 1.0)
            return sum(getattr(halos, "halomod_trispectrum_" + term)(COSMO, HMC, k, a, MATTER)
                       for term in ("1h",) + TERMS)
        return jax.lax.map(one, (k1, a))

    ours, expected = covariance(halos.halomod_Tk3D_cNG(COSMO, HMC, MATTER)), covariance(exact)
    assert np.allclose(np.diag(ours), np.diag(expected), rtol=4e-3, atol=0)
    assert np.allclose(ours, expected, rtol=1.5e-2, atol=0)


def test_low_multipoles_of_the_covariance_against_ccl(shear_covariance, ccl_setup):
    # the one-halo term at low multipoles comes from z < 0.01
    covariance, dndz, ell = shear_covariance
    ccl, cc, _, _, _ = ccl_setup
    table = halos.halomod_Tk3D_1h(COSMO, HMC, MATTER)
    same = ccl.Tk3D(a_arr=np.array(table.a), lk_arr=np.array(table.ln_k),
                    tkk_arr=np.swapaxes(np.array(table.table), 1, 2), is_logt=True)        # CCL's layout, [a, k2, k1]
    shear = ccl.WeakLensingTracer(cc, dndz=dndz)
    expected = ccl.covariances.angular_cl_cov_cNG(cc, shear, shear, ell=ell, t_of_kk_a=same, fsky=0.3,
                                                  integration_method="spline")
    assert np.allclose(covariance(table), expected, rtol=5e-3, atol=0)
