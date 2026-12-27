"""bp.Pk2D against ccl.Pk2D on the same arrays: interpolation, extrapolation in k, CCL's and boltzemu's calls."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp

ccl = pytest.importorskip("pyccl")
COSMO = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81)
A = np.linspace(0.2, 1, 60)
K = np.logspace(-4, 1, 300)
P = np.asarray(COSMO.nonlin_matter_power(K, A))
WHERE = {"inside": np.logspace(-3.9, 0.95, 100), "below": np.logspace(-6, -4.05, 20),
         "above": np.logspace(1.05, 2, 20)}


@pytest.mark.parametrize("is_logp", [True, False])
@pytest.mark.parametrize("orders", [(1, 2), (0, 0), (2, 1)])
def test_against_ccl(is_logp, orders):
    arguments = dict(a_arr=A, lk_arr=np.log(K), pk_arr=np.log(P) if is_logp else P, is_logp=is_logp,
                     extrap_order_lok=orders[0], extrap_order_hik=orders[1])
    ours, theirs = bp.Pk2D(**arguments), ccl.Pk2D(**arguments)
    a = np.array([0.3, 0.55, 0.9])
    for region, k in WHERE.items():
        reference = np.array([theirs(k, x) for x in a])
        # the same natural splines in a and ln k as CCL's bicubic (GSL's), and the same slopes beyond
        assert np.allclose(ours(k, a), reference, rtol=1e-10, atol=0), region


def test_calls_and_shapes():
    pk = bp.Pk2D(a_arr=A, lk_arr=np.log(K), pk_arr=np.log(P))
    assert pk(K[:5], np.array([1.0, 0.5]), COSMO).shape == (2, 5)
    assert np.shape(pk(0.1, 0.5)) == () and pk(K[:5], 0.5).shape == (5,)
    assert pk(K[:5], np.array([0.5, 0.9])).shape == (2, 5)
    assert np.allclose(pk(K[10:20], 0.8, COSMO), pk(K[10:20], 0.8), rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match="before the table"):
        pk(0.1, 0.05)
    with pytest.raises(ValueError, match="0, 1 or 2"):
        bp.Pk2D(a_arr=A, lk_arr=np.log(K), pk_arr=np.log(P), extrap_order_hik=3)
    with pytest.raises(ValueError, match="increasing"):
        bp.Pk2D(a_arr=A[::-1], lk_arr=np.log(K), pk_arr=np.log(P))


def test_growth_before_the_table():
    pk = bp.Pk2D(a_arr=A, lk_arr=np.log(K), pk_arr=np.log(P))
    k = np.array([0.01, 0.05])
    early = pk(k, 0.1, COSMO)
    expected = pk(k, 0.2, COSMO) * (COSMO.growth_factor_unnorm(0.1) / COSMO.growth_factor_unnorm(0.2)) ** 2
    assert np.allclose(early, expected, rtol=1e-10, atol=0)


@pytest.mark.slow
def test_in_angular_cl_and_differentiable():
    z = np.linspace(0, 3, 300)
    shear = bp.WeakLensing(z, np.exp(-0.5 * ((z - 0.8) / 0.15) ** 2))
    ell = np.geomspace(20, 2000, 10)
    a, k = np.linspace(0.1, 1, 60), np.logspace(-5, 3, 600)
    table = np.asarray(COSMO.nonlin_matter_power(k, a))
    pk = bp.Pk2D(a_arr=a, lk_arr=np.log(k), pk_arr=np.log(table))
    assert np.allclose(bp.angular_cl(COSMO, shear, shear, ell, p_of_k_a=pk), bp.angular_cl(COSMO, shear, shear, ell),
                       rtol=2e-3, atol=0)

    def total(scale):                                                     # C_ell is linear in the table
        scaled = bp.Pk2D(a_arr=a, lk_arr=np.log(k), pk_arr=jnp.log(scale * table))
        return jnp.sum(bp.angular_cl(COSMO, shear, shear, ell, p_of_k_a=scaled))

    assert np.isclose(jax.grad(total)(1.0), total(1.0), rtol=1e-8, atol=0)


def test_arithmetic_against_ccl():
    # CCL's operators with numbers and tables, compared at the first table's nodes: on one grid and with a second
    # table on another grid, evaluated on the first's. The result is in ln P where it is positive, as CCL's
    a2, k2 = np.linspace(0.1, 1, 40), np.logspace(-5, 2, 700)
    tables = {}
    for name, module in (("ours", bp), ("ccl", ccl)):
        p = module.Pk2D(a_arr=A, lk_arr=np.log(K), pk_arr=np.log(P), is_logp=True)
        same = module.Pk2D(a_arr=A, lk_arr=np.log(K), pk_arr=np.log(0.5 * P), is_logp=True)
        other = module.Pk2D(a_arr=a2, lk_arr=np.log(k2), is_logp=True,
                            pk_arr=np.log(np.asarray(COSMO.linear_matter_power(k2, a2))))
        tables[name] = (p, same, other)
    for q_index, tolerance in ((1, 1e-10), (2, 1e-10)):
        results = {}
        for name, (p, *rest) in tables.items():
            q = rest[q_index - 1]
            results[name] = [2 * p + q, p * q + 0.5, p / q, p**0.5, -1 * p, p / q + 1.0]
        for ours, theirs in zip(results["ours"], results["ccl"]):
            mine, reference = np.asarray(ours.get_spline_arrays()[2]), theirs.get_spline_arrays()[2]
            assert np.max(np.abs(mine / reference - 1)) < tolerance
            assert ours.is_logp == bool(np.all(reference > 0))
    p, same, other = tables["ours"]
    with pytest.raises(ValueError, match="smaller range"):
        other + p
    total = p
    total += same
    assert np.allclose(total.get_spline_arrays()[2], 1.5 * P, rtol=1e-12, atol=0)


def test_arithmetic_keeps_the_sign_of_a_halo_model_table():
    # a negative halo-model spectrum (the shear of satellites) keeps its sign through CCL's arithmetic
    negative = -np.asarray(P)
    table = bp.halos.HaloModelPk2D(a_arr=A, lk_arr=np.log(K), pk_arr=negative)
    total = table + 0.5 * table
    assert np.allclose(np.asarray(total.get_spline_arrays()[2]), 1.5 * negative, rtol=1e-12, atol=0)
    assert np.allclose(np.asarray(table.get_spline_arrays()[2]), negative, rtol=1e-12, atol=0)
