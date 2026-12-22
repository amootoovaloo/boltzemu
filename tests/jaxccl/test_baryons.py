"""A spectrum of one's own (power, CCL's p_of_k_a) and the baryon models, against CCL."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.constants import PHYSICS
from boltzemu.jaxccl import baryons, cells, correlations

warnings.filterwarnings("ignore")
H = 0.67
Z = np.linspace(0, 3, 600)
NZ = np.exp(-0.5 * ((Z - 0.8) / 0.15) ** 2)
ELL = np.geomspace(20, 3000, 12)
MODELS = {"vanDaalen19": (baryons.VanDaalen19(fbar=0.6), dict(fbar=0.6)),
          "vanDaalen19-200c": (baryons.VanDaalen19(fbar=0.8, mass_def="200c"), dict(fbar=0.8, mass_def="200c")),
          "Schneider15": (baryons.Schneider15(log10_mc=13.8, eta_b=0.6, k_s=40.0),
                          dict(log10Mc=13.8, eta_b=0.6, k_s=40.0))}


def cosmology():
    return bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=H, n_s=0.965, sigma8=0.81, transfer_function="emulator",
                        m_nu=0.1, n_massive_nu=3)


@pytest.mark.parametrize("name", list(MODELS))
def test_boost_factor_against_ccl(name):
    ccl = pytest.importorskip("pyccl")
    ours, arguments = MODELS[name]
    theirs = (ccl.BaryonsSchneider15 if name == "Schneider15" else ccl.BaryonsvanDaalen19)(**arguments)
    cc = ccl.Cosmology(Omega_c=0.12 / H**2, Omega_b=0.0224 / H**2, h=H, n_s=0.965, sigma8=0.81,
                       transfer_function="eisenstein_hu")
    k, a = np.logspace(-3, 1.5, 80), np.array([1.0, 0.7, 0.4])
    expected = theirs.boost_factor(cc, k, a)
    assert np.allclose(ours.boost_factor(cosmology(), k, 1 / a - 1), expected, rtol=1e-12, atol=0)


@pytest.mark.slow
def test_power_function_replaces_halofit():
    cosmo = cosmology()
    shear = bp.WeakLensing(Z, NZ)
    halofit = bp.angular_cl(cosmo, shear, shear, ELL)
    doubled = bp.angular_cl(cosmo, shear, shear, ELL, p_of_k_a=lambda c, k, z: 2 * c.nonlin_matter_power(k,
                                                                                                         1 / (1 + z)))
    assert np.allclose(doubled, 2 * halofit, rtol=1e-12, atol=0)
    linear = cells.angular_cl(cosmo, shear, shear, ELL, nonlinear=False)
    own = cells.angular_cl(cosmo, shear, shear, ELL, power=lambda c, k, z: c.linear_matter_power(k, 1 / (1 + z)))
    assert np.allclose(own, linear, rtol=1e-12, atol=0)
    r = np.linspace(20, 150, 8)
    tripled = bp.correlation_3d(cosmo, r=r, a=1.0, p_of_k_a=lambda c, k, z: 3 * c.nonlin_matter_power(k, 1 / (1 + z)))
    assert np.allclose(tripled, 3 * bp.correlation_3d(cosmo, r=r, a=1.0), rtol=1e-10, atol=0)


@pytest.mark.parametrize("name", list(MODELS))
@pytest.mark.slow
def test_angular_cl_with_baryons_against_ccl(name):
    # CCL given our halofit spectrum with its own boost; boltzemu with the baryon model as power
    ccl = pytest.importorskip("pyccl")
    ours, arguments = MODELS[name]
    theirs = (ccl.BaryonsSchneider15 if name == "Schneider15" else ccl.BaryonsvanDaalen19)(**arguments)
    cosmo = cosmology()
    cc = ccl.Cosmology(Omega_c=0.12 / H**2, Omega_b=0.0224 / H**2, h=H, n_s=0.965, sigma8=0.81, T_CMB=PHYSICS.t_cmb,
                       Neff=PHYSICS.n_eff, m_nu=0.1, mass_split="equal", transfer_function="eisenstein_hu")
    z_tab, k_tab = np.linspace(0, 3.5, 120)[::-1], np.logspace(-5, 3, 600)
    pk = ccl.Pk2D(a_arr=1 / (1 + z_tab), lk_arr=np.log(k_tab),
                  pk_arr=np.log(np.asarray(cosmo.with_matter("total").nonlin_matter_power(k_tab, 1 / (1 + z_tab)))),
                  is_logp=True)                                       # shear sees all matter
    expected = ccl.angular_cl(cc, *[ccl.WeakLensingTracer(cc, dndz=(Z, NZ))] * 2, ELL,
                              p_of_k_a=theirs.include_baryonic_effects(cc, pk))
    shear = bp.WeakLensingTracer(cosmo, dndz=(Z, NZ))
    mine = bp.angular_cl(cosmo, shear, shear, ELL, p_of_k_a=ours)
    assert np.max(np.abs(np.asarray(mine) / expected - 1)) < 1e-3
    assert np.max(np.abs(np.asarray(mine) / bp.angular_cl(cosmo, shear, shear, ELL) - 1)) > 1e-3   # an effect


@pytest.mark.slow
def test_ccl_names_and_derivatives():
    cosmo = cosmology()
    assert bp.BaryonsvanDaalen19(fbar=0.6) == baryons.VanDaalen19(fbar=0.6)
    model = bp.BaryonsSchneider15(log10Mc=13.8).include_baryonic_effects(cosmo, lambda c, k,
                                                                         z: c.linear_matter_power(k, 1 / (1 + z)))
    k = jnp.logspace(-2, 0, 5)
    assert np.allclose(model(cosmo, k, 0.0), cosmo.linear_matter_power(k, 1.0) * model.boost_factor(cosmo, k, 0.0))
    shear = bp.WeakLensing(Z, NZ)

    def total(fbar):
        return jnp.sum(bp.angular_cl(cosmo, shear, shear, ELL, p_of_k_a=baryons.VanDaalen19(fbar=fbar)))

    step = 1e-4
    numerical = (total(0.7 + step) - total(0.7 - step)) / (2 * step)
    assert np.isclose(jax.grad(total)(0.7), numerical, rtol=1e-5)
    with pytest.raises(ValueError, match="mass_def"):
        baryons.VanDaalen19(mass_def="vir")
    r = jnp.linspace(20.0, 100.0, 5)
    assert np.all(np.isfinite(correlations.correlation_3d(cosmo, r, 1.0, power=baryons.Schneider15())))
