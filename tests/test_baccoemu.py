"""Baccoemu (linear, nonlinear, baryons) in JAX, against CCL's on the same weights; derivatives. Never downloads:
skipped unless the weights are already on disk (the installed baccoemu's, or boltzemu's cache)."""

import importlib.util
import urllib.request
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.jaxccl import baccoemu

ccl = pytest.importorskip("pyccl")
spec = importlib.util.find_spec("baccoemu")
if spec is None or not all((Path(spec.origin).parent / v / f"{v}.h5").exists() for v in baccoemu.VERSIONS.values()):
    pytest.skip("baccoemu's weights are not on disk", allow_module_level=True)

PARAMS = dict(Omega_c=0.27, Omega_b=0.05, h=0.67, n_s=0.96, m_nu=0.1, w0=-0.95, wa=0.1)
K = np.geomspace(1e-3, 3, 100)
RTOL = 5e-4              # the same networks; CCL splines them in the scale factor (measured: 2e-4)


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("a test tried to download")
    monkeypatch.setattr(urllib.request, "urlretrieve", refuse)


@pytest.mark.parametrize("amplitude", [dict(sigma8=0.81), dict(A_s=2.1e-9)])
def test_baccoemu_as_ccl(amplitude):
    mine = bp.Cosmology(**PARAMS, **amplitude, transfer_function=bp.BaccoemuLinear(),
                        matter_power_spectrum=bp.BaccoemuNonlinear())
    theirs = ccl.Cosmology(**PARAMS, **amplitude, T_ncdm=float(mine.T_ncdm), transfer_function=ccl.BaccoemuLinear(),
                           matter_power_spectrum=ccl.BaccoemuNonlinear())
    for a in (1.0, 0.7, 0.5):
        assert np.allclose(mine.linear_matter_power(K, a), ccl.linear_matter_power(theirs, K, a), rtol=RTOL, atol=0)
        assert np.allclose(mine.nonlin_matter_power(K, a), ccl.nonlin_matter_power(theirs, K, a), rtol=RTOL, atol=0)
    for a in (1.0, 0.6):
        assert np.allclose(bp.BaccoemuBaryons(log10_M_c=13.8).boost_factor(mine, K, a),
                           ccl.BaccoemuBaryons(log10_M_c=13.8).boost_factor(theirs, K, a), rtol=1e-7, atol=0)


def test_baccoemu_refuses_and_differentiates():
    with pytest.raises(ValueError, match="outside the emulator's range"):
        bp.Cosmology(**{**PARAMS, "h": 0.95}, sigma8=0.81,
                     matter_power_spectrum=bp.BaccoemuNonlinear()).nonlin_matter_power(1.0, 1.0)

    def ln_power(theta):
        cosmo = bp.Cosmology(**{**PARAMS, "w0": theta[1]}, sigma8=theta[0], transfer_function=bp.BaccoemuLinear(),
                             matter_power_spectrum=bp.BaccoemuNonlinear())
        return jnp.log(cosmo.nonlin_matter_power(np.geomspace(0.05, 2, 5), 0.8))

    point = jnp.array([0.81, -0.95])
    exact = np.asarray(jax.jit(jax.jacfwd(ln_power))(point))
    for i in range(2):
        shift = jnp.zeros(2).at[i].set(1e-3)
        finite = np.asarray(ln_power(point + shift) - ln_power(point - shift)) / 2e-3
        # baccoemu's networks are ReLU, piecewise linear in their inputs: the exact derivative is that of the local
        # piece, a finite difference averages across kinks (measured: 0.8% of the largest in w0)
        assert np.allclose(exact[:, i], finite, rtol=0, atol=2e-2 * np.abs(finite).max())
