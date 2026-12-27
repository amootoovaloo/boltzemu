"""CCL's names and signatures (boltzemu.jaxccl.names): code written for CCL runs with boltzemu in its place."""

import warnings

import numpy as np
import pytest

import boltzemu as bp
from boltzemu.constants import PHYSICS
from boltzemu.jaxccl import correlations, power

warnings.filterwarnings("ignore")
H = 0.67
PARAMS = dict(h=H, n_s=0.965, sigma8=0.81)
Z = np.linspace(0, 3, 600)
NZ = np.exp(-0.5 * ((Z - 0.8) / 0.15) ** 2)


def physical():
    return bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, transfer_function="emulator", **PARAMS)


def ccl_cosmology(ccl):
    return ccl.Cosmology(
        Omega_c=0.12 / H**2,
        Omega_b=0.0224 / H**2,
        T_CMB=PHYSICS.t_cmb,
        Neff=PHYSICS.n_eff,
        transfer_function="eisenstein_hu",
        **PARAMS,
    )


def test_density_parameters_as_in_ccl():
    ours = bp.Cosmology(Omega_c=0.12 / H**2, Omega_b=0.0224 / H**2, transfer_function="emulator", **PARAMS)
    k = np.logspace(-3, 0, 50)
    assert np.allclose(
        bp.linear_matter_power(ours, k, 1.0), bp.linear_matter_power(physical(), k, 1.0), rtol=1e-12, atol=0
    )
    with pytest.raises(TypeError, match="omega_cdm"):
        bp.Cosmology(omega_cdm=0.12, Omega_c=0.27, omega_b=0.0224, **PARAMS)
    with pytest.raises(TypeError, match="omega_b"):
        bp.Cosmology(omega_cdm=0.12, **PARAMS)


def background(lib, cosmo, a):
    """Written for CCL; run with lib = pyccl or lib = boltzemu."""
    return {
        "chi": lib.comoving_radial_distance(cosmo, a),
        "d_l": lib.luminosity_distance(cosmo, a),
        "d_a": lib.angular_diameter_distance(cosmo, a),
        "mu": lib.distance_modulus(cosmo, a[1:]),
        "e": lib.h_over_h0(cosmo, a),
        "t": lib.lookback_time(cosmo, a),
        "a(chi)": lib.scale_factor_of_chi(cosmo, lib.comoving_radial_distance(cosmo, a)),
    }


def test_ccl_code_runs_unchanged():
    ccl = pytest.importorskip("pyccl")
    a = np.array([1.0, 0.8, 0.5, 0.25])
    theirs, ours = background(ccl, ccl_cosmology(ccl), a), background(bp, physical(), a)
    for name, value in theirs.items():
        assert np.shape(ours[name]) == np.shape(value), name
        assert np.allclose(ours[name], value, rtol=5e-5, atol=1e-8), name
    # spectra: the shapes CCL gives, for one scale factor and for several
    cosmo, k = physical(), np.logspace(-3, 0, 40)
    assert bp.linear_matter_power(cosmo, k, 0.5).shape == ccl.linear_matter_power(ccl_cosmology(ccl), k, 0.5).shape
    assert bp.nonlin_matter_power(cosmo, k, 0.5).shape == k.shape
    assert bp.growth_factor(cosmo, 0.5).shape == ()
    assert bp.sigmaR(cosmo, np.array([8.0, 12.0])).shape == (2,)
    assert np.isclose(bp.sigma8(cosmo), 0.81, rtol=1e-6)


def test_tracers_as_in_ccl():
    cosmo, ell = physical(), np.geomspace(10, 2000, 12)
    ones = np.ones_like(Z)
    coarse = np.linspace(0, 3, 31)  # bias given on its own z grid
    pairs = [
        (bp.WeakLensingTracer(cosmo, dndz=(Z, NZ), ia_bias=(Z, 0.5 * ones)), bp.WeakLensing(Z, NZ, 0.5 * ones)),
        (
            bp.NumberCountsTracer(
                cosmo, has_rsd=False, dndz=(Z, NZ), bias=(coarse, 1.5 + 0 * coarse), mag_bias=(Z, 0.3 * ones)
            ),
            bp.NumberCounts(Z, NZ, 1.5 * ones, 0.3 * ones),
        ),
    ]
    for ccl_style, own in pairs:
        assert np.allclose(
            bp.angular_cl(cosmo, ccl_style, ccl_style, ell), bp.angular_cl(cosmo, own, own, ell), rtol=1e-10, atol=0
        )
    with pytest.raises(ValueError, match="at least one"):  # no term at all
        bp.NumberCountsTracer(cosmo, has_rsd=False, dndz=(Z, NZ))


def test_correlations_as_in_ccl():
    cosmo = physical()
    ell = np.unique(np.geomspace(2, 2e4, 200).astype(int)).astype(float)
    shear = bp.WeakLensingTracer(cosmo, dndz=(Z, NZ))
    cl = bp.angular_cl(cosmo, shear, shear, ell)
    theta = np.geomspace(0.05, 2, 10)
    assert np.allclose(
        bp.correlation(cosmo, ell=ell, C_ell=cl, theta=theta, type="GG+"),
        correlations.angular_correlation(ell, cl, theta, "GG+"),
        rtol=1e-12,
        atol=0,
    )
    r = np.linspace(10, 150, 15)
    assert np.allclose(bp.correlation_3d(cosmo, r=r, a=1.0), correlations.correlation_3d(cosmo, r, 1.0)[0])
    assert bp.correlation_multipole(cosmo, r=r, a=1.0, beta=0.5, ell=2).shape == r.shape
    assert np.allclose(bp.growth_rate(cosmo, 0.5), power.growth_rate(cosmo, 0.5)[0])
