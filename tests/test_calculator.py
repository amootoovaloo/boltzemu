"""CCL's CosmologyCalculator, in JAX: a cosmology on tabulated spectra, against CCL's on the same tables; under jit
and grad."""

import io

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp

PARAMS = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81, m_nu=0.1)
CCL_PARAMS = dict(Omega_c=0.12 / 0.67**2, Omega_b=0.0224 / 0.67**2, h=0.67, n_s=0.965, sigma8=0.81, m_nu=0.1)
A_TABLE = np.linspace(0.2, 1.0, 30)
K_TABLE = np.geomspace(1e-4, 30, 300)
K = np.geomspace(1e-3, 10, 100)
TABLE_RTOL = 1e-3        # the two codes' interpolation of the same tables (measured: 0.06%)
SHEAR_RTOL = 5e-4        # cosmic shear on them (measured: 0.016%)


@pytest.fixture(scope="module")
def tables():
    source = bp.Cosmology(**PARAMS)
    linear = np.asarray(source.linear_matter_power(K_TABLE, A_TABLE))
    nonlinear = np.asarray(source.nonlin_matter_power(K_TABLE, A_TABLE))
    pair = "delta_matter:delta_matter"
    return float(source.T_ncdm), ({"a": A_TABLE, "k": K_TABLE, pair: linear},
                                  {"a": A_TABLE, "k": K_TABLE, pair: nonlinear})


def test_calculator_as_ccl(tables):
    ccl = pytest.importorskip("pyccl")
    t_ncdm, (linear, nonlinear) = tables
    mine = bp.CosmologyCalculator(**CCL_PARAMS, T_ncdm=t_ncdm, pk_linear=linear, pk_nonlin=nonlinear)
    theirs = ccl.CosmologyCalculator(**CCL_PARAMS, T_ncdm=t_ncdm, pk_linear=linear, pk_nonlin=nonlinear)
    for a in (1.0, 0.5, 0.25):
        assert np.allclose(mine.linear_matter_power(K, a), ccl.linear_matter_power(theirs, K, a), rtol=TABLE_RTOL,
                           atol=0)
        assert np.allclose(mine.nonlin_matter_power(K, a), ccl.nonlin_matter_power(theirs, K, a), rtol=TABLE_RTOL,
                           atol=0)
    z = np.linspace(0.0, 3.0, 400)
    n_z = np.exp(-0.5 * ((z - 1.0) / 0.2) ** 2)
    ell = np.geomspace(10, 3000, 20)
    shear = mine.WeakLensingTracer(dndz=(z, n_z))
    reference = ccl.WeakLensingTracer(theirs, dndz=(z, n_z))
    assert np.allclose(mine.angular_cl(shear, shear, ell), ccl.angular_cl(theirs, reference, reference, ell),
                       rtol=SHEAR_RTOL, atol=0)


def test_calculator_halofit_and_refusals(tables):
    ccl = pytest.importorskip("pyccl")
    t_ncdm, (linear, _) = tables
    mine = bp.CosmologyCalculator(**CCL_PARAMS, T_ncdm=t_ncdm, pk_linear=linear, nonlinear_model="halofit")
    theirs = ccl.CosmologyCalculator(**CCL_PARAMS, T_ncdm=t_ncdm, pk_linear=linear, nonlinear_model="halofit")
    assert np.allclose(mine.nonlin_matter_power(K, 1.0), ccl.nonlin_matter_power(theirs, K, 1.0), rtol=TABLE_RTOL,
                       atol=0)
    with pytest.raises(ValueError, match="no nonlinear spectrum"):
        bp.CosmologyCalculator(**CCL_PARAMS, pk_linear=linear).nonlin_matter_power(K, 1.0)
    with pytest.raises(ValueError, match="background must contain"):
        bp.CosmologyCalculator(**CCL_PARAMS, pk_linear=linear, background={"a": A_TABLE})
    with pytest.raises(ValueError, match="reads only"):
        bp.CosmologyCalculator(**CCL_PARAMS, pk_linear={**linear, "delta_matter:delta_galaxy": linear["a"]})


def test_tabulated_background_and_growth_as_ccl(tables):
    # CCL's tables, here deliberately unlike the parameters' (E 1% higher, D distorted), so that each quantity must
    # come from them; interpolated as CCL's (Akima), the same to rounding. Below the tables boltzemu continues with the
    # parameters (CCL refuses); CCL's lookback time fails on such a calculator, boltzemu's integrates the table's E
    ccl = pytest.importorskip("pyccl")
    t_ncdm, (linear, _) = tables
    reference = ccl.Cosmology(**CCL_PARAMS, T_ncdm=t_ncdm, transfer_function="eisenstein_hu")
    a = linear["a"]
    background = {"a": a, "chi": ccl.comoving_radial_distance(reference, a),
                  "h_over_h0": 1.01 * ccl.h_over_h0(reference, a)}
    growth = {"a": a, "growth_factor": 2 * ccl.growth_factor(reference, a) * (1 + 0.05 * (1 - a)),
              "growth_rate": ccl.growth_rate(reference, a)}
    mine = bp.CosmologyCalculator(**CCL_PARAMS, T_ncdm=t_ncdm, pk_linear=linear, background=background, growth=growth)
    theirs = ccl.CosmologyCalculator(**CCL_PARAMS, T_ncdm=t_ncdm, pk_linear=linear, background=background,
                                     growth=growth)
    x = np.array([0.2, 0.237, 0.41, 0.66, 0.93, 0.995])
    for name in ("h_over_h0", "comoving_radial_distance", "luminosity_distance", "growth_factor",
                 "growth_factor_unnorm", "growth_rate"):
        assert np.allclose(getattr(bp, name)(mine, x), getattr(ccl, name)(theirs, x), rtol=1e-12, atol=0), name
    chi = ccl.comoving_radial_distance(theirs, x)
    assert np.allclose(bp.scale_factor_of_chi(mine, chi), ccl.scale_factor_of_chi(theirs, chi), rtol=1e-12, atol=0)
    assert np.isfinite(float(bp.age_of_universe(mine, 1.0)))
    early = np.array([0.05, 0.1])                                                   # before the tables: joined
    assert np.all(np.isfinite(np.asarray(bp.growth_factor(mine, early))))
    for broken, message in (({**background, "a": a[::-1]}, "monotonically"),
                            ({**background, "a": a * 0.9}, "end at 1"),
                            ({**background, "chi": background["chi"][:-1]}, "Shape mismatch")):
        with pytest.raises(ValueError, match=message):
            bp.CosmologyCalculator(**CCL_PARAMS, pk_linear=linear, background=broken)


def test_calculator_under_jit_and_grad(tables):
    _, (linear, _) = tables
    pair = "delta_matter:delta_matter"

    def nonlinear_at_one(scale, h):
        cosmo = bp.CosmologyCalculator(**{**CCL_PARAMS, "h": h}, pk_linear={**linear, pair: linear[pair] * scale},
                                       nonlinear_model="halofit")
        return jnp.log(cosmo.nonlin_matter_power(1.0, 1.0))

    value = nonlinear_at_one(1.0, 0.67)
    assert np.isclose(jax.jit(nonlinear_at_one)(1.0, 0.67), value, rtol=1e-12, atol=0)
    slope = jax.jit(jax.grad(nonlinear_at_one))(1.0, 0.67)
    finite = (nonlinear_at_one(1.0 + 1e-5, 0.67) - nonlinear_at_one(1.0 - 1e-5, 0.67)) / 2e-5
    assert np.isclose(slope, finite, rtol=1e-5, atol=0)


def test_methods_as_ccl():
    ccl = pytest.importorskip("pyccl")
    mine = bp.Cosmology(**PARAMS)
    theirs = ccl.Cosmology(**CCL_PARAMS, T_ncdm=float(mine.T_ncdm))
    a = np.array([0.5, 0.9])
    assert np.array_equal(mine.comoving_radial_distance(a), bp.comoving_radial_distance(mine, a))
    assert np.array_equal(mine.sigmaR(8.0, 1.0), bp.sigmaR(mine, 8.0, 1.0))
    for name in ("Omega_c", "Omega_b", "Omega_m", "Omega_l", "Omega_g", "Omega_nu_mass", "H0", "m_nu",
                 "sum_nu_masses", "N_nu_mass", "Neff", "T_ncdm", "sigma8"):
        assert np.allclose(np.asarray(mine[name], dtype=float), np.asarray(theirs[name], dtype=float), rtol=2e-7,
                           atol=0), name
    assert np.isnan(mine["A_s"]) and np.isnan(theirs["A_s"])
    with pytest.raises(KeyError, match="not one of CCL's parameters"):
        mine["Omega_x"]
    with pytest.raises(NotImplementedError, match="immutable"):
        mine.update_parameters(h=0.7)


def test_to_dict_and_yaml():
    ccl = pytest.importorskip("pyccl")
    cosmo = bp.Cosmology(**PARAMS, w0=-0.9, matter_power_spectrum="hmcode2020",
                         extra_parameters={"hmcode2020": {"halofit_version": "mead2020_feedback",
                                                          "HMCode_logT_AGN": 7.9}})
    same = bp.Cosmology(**cosmo.to_dict())
    k = np.geomspace(1e-2, 5, 20)
    assert np.array_equal(same.nonlin_matter_power(k, 1.0), cosmo.nonlin_matter_power(k, 1.0))
    stream = io.StringIO()
    cosmo.write_yaml(stream)
    stream.seek(0)
    again = bp.Cosmology.read_yaml(stream)
    assert np.allclose(again.nonlin_matter_power(k, 1.0), cosmo.nonlin_matter_power(k, 1.0), rtol=1e-14, atol=0)
    # a file written by CCL with CLASS: CLASS is boltzemu's emulator of CLASS; CAMB is refused
    stream = io.StringIO()
    ccl.Cosmology(**CCL_PARAMS, transfer_function="boltzmann_class").write_yaml(stream)
    stream.seek(0)
    assert bp.Cosmology.read_yaml(stream).transfer_function == "emulator"
    stream = io.StringIO()
    ccl.Cosmology(**CCL_PARAMS, transfer_function="boltzmann_camb").write_yaml(stream)
    stream.seek(0)
    with pytest.raises(ValueError, match="runs a Boltzmann code"):
        bp.Cosmology.read_yaml(stream)
    with pytest.raises(TypeError, match="objects"):
        bp.Cosmology(**PARAMS, baryonic_effects=bp.BaryonsvanDaalen19(fbar=0.7)).write_yaml(io.StringIO())
