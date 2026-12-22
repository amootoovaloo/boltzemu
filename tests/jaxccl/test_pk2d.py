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
        # inside: a local cubic against CCL's global spline; beyond: the same natural-spline slopes
        assert np.allclose(ours(k, a), reference, rtol=3e-4 if region == "inside" else 2e-4, atol=0), region


def test_calls_and_shapes():
    pk = bp.Pk2D(a_arr=A, lk_arr=np.log(K), pk_arr=np.log(P))
    assert pk(COSMO, K[:5], [0.0, 1.0]).shape == (2, 5)
    assert np.shape(pk(0.1, 0.5)) == () and pk(K[:5], 0.5).shape == (5,)
    assert pk(K[:5], np.array([0.5, 0.9])).shape == (2, 5)
    assert np.allclose(pk(COSMO, K[10:20], 0.25)[0], pk(K[10:20], 0.8), rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match="before the table"):
        pk(0.1, 0.05)
    with pytest.raises(ValueError, match="0, 1 or 2"):
        bp.Pk2D(a_arr=A, lk_arr=np.log(K), pk_arr=np.log(P), extrap_order_hik=3)
    with pytest.raises(ValueError, match="increasing"):
        bp.Pk2D(a_arr=A[::-1], lk_arr=np.log(K), pk_arr=np.log(P))


def test_growth_before_the_table():
    pk = bp.Pk2D(a_arr=A, lk_arr=np.log(K), pk_arr=np.log(P))
    k = np.array([0.01, 0.05])
    early = pk(COSMO, k, 9.0)[0]
    expected = pk(COSMO, k, 4.0)[0] * (COSMO.growth_factor_unnorm(0.1) / COSMO.growth_factor_unnorm(0.2)) ** 2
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
