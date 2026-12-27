"""Clusters: number counts, halo profiles in real space and projected, and lensing by one halo; against CCL (given
boltzemu's linear spectrum) where it has analytic projections, and against direct integration otherwise."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.constants import PHYSICS
from boltzemu.jaxccl import halos

warnings.filterwarnings("ignore")
H, A_LENS, A_SOURCE = 0.67, 0.7, 0.4
M, R = np.logspace(12, 15, 4), np.geomspace(0.02, 8, 12)
DUFFY = halos.ConcentrationDuffy08(mass_def="200c")


def cosmology(sigma8=0.81):
    return bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=sigma8, transfer_function="emulator")


def calculator(module, mass_def="200c"):
    return module.HMCalculator(mass_function=module.MassFuncTinker08(mass_def=mass_def),
                               halo_bias=module.HaloBiasTinker10(mass_def=mass_def), mass_def=mass_def)


def selection(m, a):
    """Clusters above 10^14 M_sun, with a scatter of 0.15 dex."""
    return 0.5 * (1 + jax.scipy.special.erf((jnp.log10(m) - 14.0) / 0.15))


@pytest.fixture(scope="module")
def setup():
    ccl = pytest.importorskip("pyccl")
    cosmo = cosmology()
    a, k = np.linspace(1 / 11, 1, 60), np.logspace(-4.5, 2.5, 800)
    cc = ccl.CosmologyCalculator(Omega_c=0.12 / H**2, Omega_b=0.0224 / H**2, h=H, n_s=0.965, sigma8=0.81,
                                 T_CMB=PHYSICS.t_cmb, Neff=PHYSICS.n_eff,
                                 pk_linear={"a": a, "k": k, "delta_matter:delta_matter":
                                                        np.asarray(cosmo.linear_matter_power(k, a))})
    return ccl, cosmo, cc


@pytest.mark.parametrize("name", ["NFW", "Hernquist"])
def test_lensing_against_ccl(setup, name):
    ccl, cosmo, cc = setup
    ours = getattr(halos, "HaloProfile" + name)(mass_def="200c", concentration=DUFFY, truncated=False)
    theirs = getattr(ccl.halos, "HaloProfile" + name)(
        mass_def="200c", concentration=ccl.halos.ConcentrationDuffy08(mass_def="200c"), truncated=False,
        projected_analytic=True, cumul2d_analytic=True)
    for function in ("real", "projected", "cumul2d"):
        assert np.allclose(getattr(ours, function)(cosmo, R, M, A_LENS), getattr(theirs, function)(cc, R, M, A_LENS),
                           rtol=1e-5, atol=0), function
    for function in ("convergence", "shear", "reduced_shear", "magnification"):
        assert np.allclose(getattr(ours, function)(cosmo, R, M, a_lens=A_LENS, a_source=A_SOURCE),
                           getattr(theirs, function)(cc, R, M, a_lens=A_LENS, a_source=A_SOURCE),
                           rtol=1e-4, atol=0), function


@pytest.mark.parametrize("profile", [
    halos.HaloProfileNFW(mass_def="200c", concentration=DUFFY),
    halos.HaloProfileHernquist(mass_def="200c", concentration=DUFFY),
    halos.HaloProfileEinasto(mass_def="200c", concentration=DUFFY),
    halos.HaloProfileEinasto(mass_def="200c", concentration=DUFFY, truncated=True),
    halos.HaloProfilePressureGNFW(mass_def="500c")], ids=["nfw", "hernquist", "einasto", "einasto-cut", "gnfw"])
def test_projection_by_direct_integration(profile):
    cosmo, m, radii = cosmology(), 1e14, np.array([0.02, 0.1, 0.5])
    x, w = np.polynomial.legendre.leggauss(40)
    edge = float(profile._edge(cosmo, jnp.array([m]), A_LENS)[0])

    def panels(edges):
        low, high = edges[:-1, None], edges[1:, None]
        return (low + 0.5 * (high - low) * (x + 1)).ravel(), (0.5 * (high - low) * w).ravel()

    surface = []
    for r_t in radii:                                                   # along the line of sight, l = sqrt(r^2 - R^2)
        reach = np.sqrt(edge**2 - r_t**2)
        depth, dl = panels(np.concatenate([[0], np.geomspace(1e-4 * r_t, reach, 60)]))
        r = np.minimum(np.sqrt(depth**2 + r_t**2), edge * (1 - 1e-12))
        surface.append(2 * np.sum(dl * np.asarray(profile.real(cosmo, r, m, A_LENS))))
    assert np.allclose(profile.projected(cosmo, radii, m, A_LENS), surface, rtol=1e-8, atol=0)

    mean = []
    for r_t in radii:                                                   # the mean over the disc, R' = R t^2
        t, dt = panels(np.linspace(0, 1, 6))
        inner = np.asarray(profile.projected(cosmo, r_t * t**2, m, A_LENS))
        mean.append(np.sum(dt * 4 * t**3 * inner))
    assert np.allclose(profile.cumul2d(cosmo, radii, m, A_LENS), mean, rtol=1e-8, atol=0)


def test_a_truncated_halo_contains_its_mass():
    cosmo = cosmology()
    for profile in (halos.HaloProfileNFW, halos.HaloProfileHernquist):
        halo = profile(mass_def="200c", concentration=DUFFY)
        assert np.allclose(halo.cumul2d(cosmo, 20.0, M, 1.0) * np.pi * 20.0**2, M, rtol=1e-10, atol=0)
        assert np.all(np.asarray(halo.projected(cosmo, 20.0, M, 1.0)) == 0)


def test_number_counts_against_ccl(setup):
    ccl, cosmo, cc = setup
    ours, theirs = calculator(halos), calculator(ccl.halos)
    for a_min, a_max in ((0.5, 1.0), (0.7, 0.8), (0.1, 1.0)):
        reference = theirs.number_counts(cc, selection=lambda m, a: np.asarray(selection(m, a))[:, None], a_min=a_min,
                                         a_max=a_max, na=512)
        assert np.allclose(ours.number_counts(cosmo, selection=selection, a_min=a_min, a_max=a_max), reference,
                           rtol=1e-4, atol=0)


def test_number_counts_are_differentiable_and_add_up():
    hmc = calculator(halos)

    @jax.jit
    def counts(sigma8, a_min=0.5, a_max=1.0):
        return hmc.number_counts(cosmology(sigma8), selection=selection, a_min=a_min, a_max=a_max)

    slope = jax.grad(counts)(0.81)
    assert np.allclose(slope, (counts(0.8105) - counts(0.8095)) / 1e-3, rtol=1e-4, atol=0)
    assert np.allclose(counts(0.81, 0.5, 0.75) + counts(0.81, 0.75, 1.0), counts(0.81), rtol=1e-6, atol=0)


def test_one_point_functions(setup):
    ccl, cosmo, cc = setup
    ours, theirs = calculator(halos), calculator(ccl.halos)
    concentration = ccl.halos.ConcentrationDuffy08(mass_def="200c")
    k, a = np.geomspace(1e-3, 5, 20), np.array([0.6, 1.0])
    for name in ("NFW", "HOD"):
        profile = getattr(halos, "HaloProfile" + name)(mass_def="200c", concentration=DUFFY)
        reference = getattr(ccl.halos, "HaloProfile" + name)(mass_def="200c", concentration=concentration)
        for function in ("halomod_mean_profile_1pt", "halomod_bias_1pt"):
            assert np.allclose(getattr(halos, function)(cosmo, ours, k, a, profile),
                               getattr(ccl.halos, function)(cc, theirs, k, a, reference), rtol=1e-4, atol=0), function
    matter = halos.HaloProfileNFW(mass_def="200c", concentration=DUFFY)
    assert np.allclose(halos.halomod_bias_1pt(cosmo, ours, 1e-4, 1.0, matter), 1.0, rtol=1e-6, atol=0)


@pytest.mark.parametrize("function", ["projected", "cumul2d", "convergence", "shear", "reduced_shear", "magnification"])
def test_one_mass_or_radius_gives_ccl_shapes(function):
    # the lensing methods call the projections, each shaped as CCL's: a number in gives the axis dropped once
    cosmo = cosmology()
    profile = halos.HaloProfileNFW(mass_def="200c", concentration=DUFFY, truncated=False)
    where = dict(a_lens=A_LENS, a_source=A_SOURCE) if function not in ("projected", "cumul2d") else dict(a=A_LENS)
    method = getattr(profile, function)
    full = np.asarray(method(cosmo, R, M, **where))
    assert full.shape == (len(M), len(R))
    np.testing.assert_allclose(method(cosmo, R, M[2], **where), full[2], rtol=1e-12, atol=0)
    np.testing.assert_allclose(method(cosmo, R[5], M, **where), full[:, 5], rtol=1e-12, atol=0)
    np.testing.assert_allclose(method(cosmo, R[5], M[2], **where), full[2, 5], rtol=1e-12, atol=0)
    assert np.shape(method(cosmo, R[5], M[2], **where)) == ()
