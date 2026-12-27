"""The Dark Emulator's mass function (MassFuncNishimichi19) in JAX, against CCL's: values, extrapolation, refusals,
derivatives; and its wCDM growth integral against the Dark Emulator's."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.jaxccl.halos import nishimichi19

ccl = pytest.importorskip("pyccl")
pytest.importorskip("dark_emulator")

PARAMS = dict(Omega_c=0.26, Omega_b=0.049, h=0.67, n_s=0.965, A_s=2.1e-9, w0=-0.95)
RTOL = 1e-4              # the same Gaussian processes and splines (measured: 4e-5)


@pytest.mark.parametrize("a", [1.0, 0.8, 0.5])
def test_nishimichi19_as_ccl(a):
    mine, theirs = bp.Cosmology(**PARAMS), ccl.Cosmology(**PARAMS, transfer_function="eisenstein_hu")
    masses = np.geomspace(5e11, 3e16, 200)          # below (extrapolated), inside and above the emulator
    values = np.asarray(bp.halos.MassFuncNishimichi19(extrapolate=True)(mine, masses, a))
    reference = ccl.halos.MassFuncNishimichi19(extrapolate=True)(theirs, masses, a)
    assert np.array_equal(values == 0, reference == 0)
    assert np.allclose(values[reference > 0], reference[reference > 0], rtol=RTOL, atol=0)


@pytest.mark.parametrize("change", [dict(w0=-1.4), dict(n_s=0.9), dict(Omega_c=0.23)])
def test_nishimichi19_outside_its_box_as_ccl(change):
    # outside the emulator's box, inside its widest range: the coefficients at the box's edge, the rest of the
    # cosmology itself, as the Dark Emulator does under CCL (measured: 2e-5)
    mine = bp.Cosmology(**{**PARAMS, **change})
    theirs = ccl.Cosmology(**{**PARAMS, **change}, transfer_function="eisenstein_hu")
    masses = np.geomspace(2e12, 5e15, 50)
    for a in (1.0, 0.6):
        values = np.asarray(bp.halos.MassFuncNishimichi19()(mine, masses, a))
        assert np.allclose(values, ccl.halos.MassFuncNishimichi19()(theirs, masses, a), rtol=RTOL, atol=0)


def test_growth_integral():
    from dark_emulator.darkemu.sigmaM import _linearGrowth  # noqa: PLC0415 (after importorskip)

    for omega_de, w, z in ((0.69, -1.0, 0.0), (0.7, -0.85, 1.3), (0.6, -1.15, 1000.0)):
        assert np.isclose(nishimichi19.linear_growth(omega_de, w, z), _linearGrowth(omega_de, w, z), rtol=1e-10,
                          atol=0)


def test_nishimichi19_refusals_and_derivatives():
    mass_function = bp.halos.MassFuncNishimichi19()
    with pytest.raises(RuntimeError, match="extrapolate=True"):
        mass_function(bp.Cosmology(**PARAMS), 1e11, 1.0)
    with pytest.raises(RuntimeError, match="out of supported range"):                 # beyond its widest range
        mass_function(bp.Cosmology(**{**PARAMS, "n_s": 0.8}), 1e14, 1.0)
    with pytest.raises(ValueError, match="A_s must be provided"):
        mass_function(bp.Cosmology(**{k: v for k, v in PARAMS.items() if k != "A_s"}, sigma8=0.8), 1e14, 1.0)
    with pytest.raises(ValueError, match="not defined for 200c masses"):
        bp.halos.MassFuncNishimichi19(mass_def="200c")

    def ln_n(theta):
        cosmo = bp.Cosmology(**{**PARAMS, "A_s": theta[0] * 2.1e-9, "w0": theta[1]})
        return jnp.log(mass_function(cosmo, np.array([3e13, 3e14]), 0.8))

    point = jnp.array([1.0, -0.95])
    exact = np.asarray(jax.jit(jax.jacfwd(ln_n))(point))
    for i in range(2):
        shift = jnp.zeros(2).at[i].set(1e-4)
        finite = np.asarray(ln_n(point + shift) - ln_n(point - shift)) / 2e-4
        assert np.allclose(exact[:, i], finite, rtol=0, atol=1e-4 * np.abs(finite).max())
