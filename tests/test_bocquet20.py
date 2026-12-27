"""The Mira-Titan mass function emulator (MassFuncBocquet20) in JAX, against CCL's: values, the extrapolation below
1e13 Msun/h and the zero above 1e16, refusals, derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp

ccl = pytest.importorskip("pyccl")
pytest.importorskip("MiraTitanHMFemulator")

PARAMS = dict(Omega_c=0.26, Omega_b=0.049, h=0.67, n_s=0.965, sigma8=0.81, m_nu=0.06, w0=-0.9, wa=-0.3)
MASSES = np.geomspace(1e12, 3e16, 200)               # below, inside and above the emulator's masses (Msun)
RTOL = 1e-8                                          # the same sums and interpolation (measured: 6e-10)
TINY = 1e-300                                        # below this, the reference's padding: subnormal numbers that
                                                     # JAX flushes to zero


@pytest.mark.parametrize("a", [1.0, 1 / 1.101, 1 / 1.3, 0.5, 1 / 2.02])
def test_bocquet20_as_ccl(a):
    mine = bp.Cosmology(**PARAMS)
    theirs = ccl.Cosmology(**PARAMS, T_ncdm=float(mine.T_ncdm), transfer_function="eisenstein_hu")
    values = np.asarray(bp.halos.MassFuncBocquet20()(mine, MASSES, a))
    reference = ccl.halos.MassFuncBocquet20()(theirs, MASSES, a)
    meaningful = reference > TINY
    assert np.allclose(values[meaningful], reference[meaningful], rtol=RTOL, atol=0)
    assert np.all(values[~meaningful] <= TINY)


def test_bocquet20_refusals():
    with pytest.raises(ValueError, match="not defined for 200m masses"):
        bp.halos.MassFuncBocquet20(mass_def="200m")
    mass_function = bp.halos.MassFuncBocquet20()
    with pytest.raises(ValueError, match="omega_m is"):
        mass_function(bp.Cosmology(**{**PARAMS, "h": 0.9}), 1e14, 1.0)
    with pytest.raises(ValueError, match="z <= 2.02"):
        mass_function(bp.Cosmology(**PARAMS), 1e14, 0.3)
    as_amplitude = {key: value for key, value in PARAMS.items() if key != "sigma8"}
    with pytest.raises(ValueError, match="sigma8 must be provided"):
        mass_function(bp.Cosmology(**as_amplitude, A_s=2.1e-9), 1e14, 1.0)


def test_bocquet20_derivatives():
    # in sigma8 and w0, which leave the masses in h^-1 Msun alone: h moves them along the emulator's grid, linear in
    # log10 M (0.001 dex), where a finite difference that straddles a node is not the derivative
    mass_function = bp.halos.MassFuncBocquet20()

    def ln_n(theta):
        cosmo = bp.Cosmology(**{**PARAMS, "sigma8": theta[0], "w0": theta[1]})
        return jnp.log(mass_function(cosmo, np.array([3e13, 1e14, 5e14]), 0.8))

    point = jnp.array([0.81, -0.9])
    exact = np.asarray(jax.jit(jax.jacfwd(ln_n))(point))
    for i in range(2):
        shift = jnp.zeros(2).at[i].set(1e-4)
        finite = np.asarray(ln_n(point + shift) - ln_n(point - shift)) / 2e-4
        assert np.allclose(exact[:, i], finite, rtol=0, atol=1e-5 * np.abs(finite).max())
