"""The public bases of the halo model (CCL's HaloProfile, HaloProfileMatter, MassFunc, HaloBias, Concentration) and
CCL's small helpers (get_delta_c, mass2radius_lagrangian, CosmologyVanillaLCDM, linear_power, nonlin_power)."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import sici

import boltzemu as bp
from boltzemu.constants import PHYSICS

warnings.filterwarnings("ignore")
M = np.geomspace(1e9, 1e16, 15)
K = np.geomspace(1e-4, 1e2, 80)
CONCENTRATION = bp.halos.ConcentrationDuffy08(mass_def="200m")


def cosmology(h=0.67, **extra):
    return bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=h, n_s=0.965, sigma8=0.81, **extra)


class MyNFW(bp.halos.HaloProfileMatter):
    """NFW from its real-space profile only: the Fourier transform is boltzemu's FFTLog."""

    concentration: object = None
    truncated: bool = True

    def _real(self, cosmo, r, M, a):  # noqa: N803 (CCL's names)
        radius = self.mass_def.get_radius(cosmo, M, a) / a
        c = self.concentration(cosmo, M, a)
        r_s = radius / c
        norm = M / (4 * jnp.pi * r_s**3 * (jnp.log(1 + c) - c / (1 + c)))
        x = r[None, :] / r_s[:, None]
        return norm[:, None] / (x * (1 + x) ** 2)


def percent(x, y):
    return 100 * np.abs(np.asarray(x) / np.asarray(y) - 1)


@pytest.mark.parametrize("truncated", [True, False])
def test_profile_from_real_space(truncated):
    """The FFTLog transform against the analytic NFW: 0.1% where the transform is above 1% of the mass (the
    untruncated reference, of infinite mass, differs below kR = 0.01, where ours stops at its edge)."""
    cosmo = cosmology()
    reference = bp.halos.HaloProfileNFW(mass_def="200m", concentration=CONCENTRATION, truncated=truncated)
    mine = MyNFW(mass_def="200m", concentration=CONCENTRATION, truncated=truncated)
    u, exact = np.asarray(mine.fourier(cosmo, K, M, 0.7)), np.asarray(reference.fourier(cosmo, K, M, 0.7))
    radius = np.asarray(mine.mass_def.get_radius(cosmo, M, 0.7)) / 0.7
    kept = (exact > 1e-2 * M[:, None]) & (K[None, :] * radius[:, None] > 1e-2)
    assert percent(u, exact)[kept].max() < 0.1
    r = np.array([0.01, 0.1, 1.0])
    assert np.allclose(mine.real(cosmo, r, M[:3], 0.7), reference.real(cosmo, r, M[:3], 0.7), rtol=1e-12, atol=0)
    assert np.allclose(mine.projected(cosmo, r, M[:3], 0.7), reference.projected(cosmo, r, M[:3], 0.7), rtol=1e-6,
                       atol=0)
    assert isinstance(reference, bp.halos.HaloProfileMatter) and isinstance(reference, bp.halos.HaloProfile)


def test_steep_cusp():
    """A truncated isothermal sphere, rho = M / (4 pi R r^2), whose transform is M Si(kR) / kR: a cusp steeper than
    NFW's, which a larger FFTLog bias would let leak."""

    class Isothermal(bp.halos.HaloProfileMatter):
        truncated: bool = True

        def _real(self, cosmo, r, M, a):  # noqa: N803 (CCL's names)
            radius = self.mass_def.get_radius(cosmo, M, a) / a
            return M[:, None] / (4 * jnp.pi * radius[:, None] * r[None, :] ** 2)

    cosmo = cosmology()
    profile = Isothermal(mass_def="200m")
    q = K[None, :] * (np.asarray(profile.mass_def.get_radius(cosmo, M, 1.0)))[:, None]
    exact = M[:, None] * sici(q)[0] / q
    kept = exact > 1e-2 * M[:, None]
    assert percent(profile.fourier(cosmo, K, M, 1.0), exact)[kept].max() < 0.15


def test_profile_derivatives_and_halo_model():
    """Derivatives of the transform, and the halo-model spectrum of a profile of one's own (with a mass function,
    bias and concentration of one's own: Press & Schechter, Sheth et al. 1999 and a constant)."""

    class PressSchechter(bp.halos.MassFunc):
        def _get_fsigma(self, cosmo, sigM, a, lnM):  # noqa: N803 (CCL's names)
            nu = PHYSICS.delta_c_eds / sigM
            return jnp.sqrt(2 / jnp.pi) * nu * jnp.exp(-(nu**2) / 2)

    class ShethTormen(bp.halos.HaloBias):
        def _get_bsigma(self, cosmo, sigM, a):  # noqa: N803 (CCL's names)
            anu2 = 0.707 * (PHYSICS.delta_c_eds / sigM) ** 2
            return 1 + (anu2 - 1 + 2 * 0.3 / (1 + anu2**0.3)) / PHYSICS.delta_c_eds

    class Constant(bp.halos.Concentration):
        def _concentration(self, cosmo, M, a):  # noqa: N803 (CCL's names)
            return jnp.full_like(M, 5.0)

    cosmo = cosmology()
    assert np.allclose(PressSchechter()(cosmo, M, 0.7), bp.halos.MassFuncPress74()(cosmo, M, 0.7), rtol=1e-12, atol=0)
    assert np.allclose(ShethTormen()(cosmo, M, 0.7), bp.halos.HaloBiasSheth99()(cosmo, M, 0.7), rtol=1e-12, atol=0)
    assert np.allclose(Constant()(cosmo, M, 0.7), 5.0, rtol=0, atol=0)

    def u(h, profile):
        return profile.fourier(cosmology(h), [1.0], [1e13], 0.7)[0, 0]

    reference = bp.halos.HaloProfileNFW(mass_def="200m", concentration=CONCENTRATION)
    mine = MyNFW(mass_def="200m", concentration=CONCENTRATION)
    assert percent(jax.grad(u)(0.67, mine), jax.grad(u)(0.67, reference)) < 0.1

    hmc = bp.halos.HMCalculator(mass_function=PressSchechter(), halo_bias=ShethTormen(), mass_def="200m")
    k = np.geomspace(1e-3, 10, 20)
    shipped = bp.halos.HMCalculator(mass_function=bp.halos.MassFuncPress74(mass_def="200m", mass_def_strict=False),
                                    halo_bias=bp.halos.HaloBiasSheth99(mass_def="200m", mass_def_strict=False),
                                    mass_def="200m")
    p_mine = bp.halos.halomod_power_spectrum(cosmo, hmc, k, 0.7, mine)
    p_ref = bp.halos.halomod_power_spectrum(cosmo, shipped, k, 0.7, reference)
    assert percent(p_mine, p_ref).max() < 0.1


def test_fourier_of_ones_own():
    """A profile that defines _fourier is used as it is, and one that defines neither is refused."""

    class Gaussian(bp.halos.HaloProfile):
        def _fourier(self, cosmo, k, M, a):  # noqa: N803 (CCL's names)
            return M[:, None] * jnp.exp(-0.5 * (k[None, :] * 0.1) ** 2)

    class Empty(bp.halos.HaloProfile):
        pass

    cosmo = cosmology()
    values = Gaussian(mass_def="200c").fourier(cosmo, K, M, 1.0)
    assert np.allclose(values, M[:, None] * np.exp(-0.5 * (K[None, :] * 0.1) ** 2), rtol=1e-12, atol=0)
    assert Gaussian(mass_def="200c").get_normalization(cosmo, 1.0) == 1.0
    with pytest.raises(NotImplementedError):
        Empty(mass_def="200c").fourier(cosmo, K, M, 1.0)


def test_helpers_against_ccl():
    ccl = pytest.importorskip("pyccl")
    cosmo = cosmology(transfer_function="emulator")
    c = bp.to_ccl(cosmo)
    a = np.array([0.3, 0.6, 1.0])
    for kind in ("EdS", "EdS_approx", "NakamuraSuto97", "Mead16"):
        mine, theirs = bp.halos.get_delta_c(cosmo, a, kind), ccl.halos.get_delta_c(c, a, kind)
        assert percent(mine, theirs).max() < 0.02, kind
    with pytest.raises(ValueError):
        bp.halos.get_delta_c(cosmo, a, "unknown")
    assert np.allclose(bp.halos.mass2radius_lagrangian(cosmo, M), ccl.halos.mass2radius_lagrangian(c, M),
                       rtol=1e-6, atol=0)
    k = np.geomspace(1e-3, 10, 30)
    assert percent(bp.linear_power(cosmo, k, 0.5), ccl.linear_power(c, k, 0.5)).max() < 0.1
    assert percent(bp.nonlin_power(cosmo, k, 0.5), ccl.nonlin_power(c, k, 0.5)).max() < 0.3


def test_named_spectra():
    """linear_power and nonlin_power: CCL's default name, a Pk2D, a function, or an error for other names."""
    cosmo = cosmology()
    k = np.geomspace(1e-3, 10, 30)
    assert np.allclose(bp.linear_power(cosmo, k, 0.5), bp.linear_matter_power(cosmo, k, 0.5), rtol=1e-12, atol=0)
    assert np.allclose(bp.nonlin_power(cosmo, k, [0.5, 1.0]), bp.nonlin_matter_power(cosmo, k, [0.5, 1.0]),
                       rtol=1e-12, atol=0)
    a_grid, lk = np.linspace(0.1, 1, 30), np.log(np.geomspace(1e-4, 50, 300))
    table = bp.Pk2D(a_arr=a_grid, lk_arr=lk, pk_arr=np.log(2 * np.asarray(bp.linear_matter_power(cosmo, np.exp(lk),
                                                                                                    a_grid))))
    expected = 2 * bp.linear_matter_power(cosmo, k, 0.5)
    assert percent(bp.linear_power(cosmo, k, 0.5, p_of_k_a=table), expected).max() < 0.1     # the table's interpolation
    tripled = lambda k, a, c: 3 * c.linear_matter_power(k, a)                                    # noqa: E731
    assert np.allclose(bp.nonlin_power(cosmo, k, 0.5, p_of_k_a=tripled), 3 * bp.linear_matter_power(cosmo, k, 0.5),
                       rtol=1e-12, atol=0)
    with pytest.raises(ValueError):
        bp.linear_power(cosmo, k, 0.5, p_of_k_a="galaxy:galaxy")
    assert bp.DEFAULT_POWER_SPECTRUM == "delta_matter:delta_matter"


def test_vanilla():
    ccl = pytest.importorskip("pyccl")
    mine, theirs = bp.CosmologyVanillaLCDM(transfer_function="emulator"), ccl.CosmologyVanillaLCDM()
    for name in ("Omega_c", "Omega_b", "h", "n_s", "sigma8"):
        assert np.isclose(bp.ccl_parameters(mine)[name], theirs[name], rtol=1e-12, atol=0), name
    with pytest.raises(ValueError):
        bp.CosmologyVanillaLCDM(h=0.7)
