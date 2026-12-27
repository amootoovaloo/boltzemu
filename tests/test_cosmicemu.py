"""CosmicEmu (Mira-Titan II and IV) in JAX, against CCL's on the same cosmology: the emulator's table, the spectrum
between its redshifts, its refusals, its derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import boltzemu as bp

ccl = pytest.importorskip("pyccl")

PARAMS = dict(Omega_c=0.26, Omega_b=0.049, h=0.67, n_s=0.965, sigma8=0.81, m_nu=0.06, w0=-0.9, wa=-0.3)
K = np.geomspace(2e-3, 4.9, 200)
TABLE_RTOL = 1e-8        # the same sums in JAX and NumPy (measured: 1e-9)
SPECTRUM_RTOL = 1e-3     # the two codes' splines between the emulator's eight redshifts (measured: 0.07%)


@pytest.mark.parametrize("version", ["CosmicemuMTIIPk", "CosmicemuMTIVPk"])
@pytest.mark.parametrize("kind", ["tot", "cb"])
def test_cosmicemu_as_ccl(version, kind):
    mine = bp.Cosmology(**PARAMS, matter_power_spectrum=getattr(bp, version)(kind))
    emulator = getattr(ccl, version)(kind)
    theirs = ccl.Cosmology(**PARAMS, T_ncdm=float(mine.T_ncdm), transfer_function="eisenstein_hu",
                           matter_power_spectrum=emulator)
    z, ks, power = mine.matter_power_spectrum.table(mine)
    z_ccl, ks_ccl, power_ccl = emulator._get_pk_full(theirs)
    assert np.array_equal(z, z_ccl) and np.array_equal(ks, ks_ccl)
    assert np.allclose(power, power_ccl, rtol=TABLE_RTOL, atol=0)
    for a in (1.0, 1 / 1.3, 1 / 2.02, 0.25):          # at and between the emulator's redshifts, and before them
        assert np.allclose(mine.nonlin_matter_power(K, a), ccl.nonlin_matter_power(theirs, K, a),
                           rtol=SPECTRUM_RTOL, atol=0)


def test_cosmicemu_refusals():
    emulator = bp.CosmicemuMTIVPk()
    with pytest.raises(ValueError, match="omega_m must be between"):
        bp.Cosmology(**{**PARAMS, "h": 0.9}, matter_power_spectrum=emulator).nonlin_matter_power(1.0, 1.0)
    as_amplitude = {key: value for key, value in PARAMS.items() if key != "sigma8"}
    with pytest.raises(ValueError, match="sigma8 must be provided"):
        bp.Cosmology(**as_amplitude, A_s=2.1e-9, matter_power_spectrum=emulator).nonlin_matter_power(1.0, 1.0)
    with pytest.raises(ValueError, match="kind"):
        bp.CosmicemuMTIVPk("all")


def test_cosmicemu_derivatives_and_jit():
    emulator = bp.CosmicemuMTIVPk()

    def ln_power(theta):
        cosmo = bp.Cosmology(**{**PARAMS, "sigma8": theta[0], "w0": theta[1]}, matter_power_spectrum=emulator)
        return jnp.log(cosmo.nonlin_matter_power(np.geomspace(0.05, 3, 6), 0.8))

    point = jnp.array([0.81, -0.9])
    exact = np.asarray(jax.jit(jax.jacfwd(ln_power))(point))
    for i, step in enumerate((1e-4, 1e-4)):
        shift = jnp.zeros(2).at[i].set(step)
        finite = np.asarray(ln_power(point + shift) - ln_power(point - shift)) / (2 * step)
        assert np.allclose(exact[:, i], finite, rtol=0, atol=1e-5 * np.abs(finite).max())
    cosmo = bp.Cosmology(**PARAMS, matter_power_spectrum=emulator)
    assert np.allclose(jax.jit(lambda c: c.nonlin_matter_power(K, 1.0))(cosmo), cosmo.nonlin_matter_power(K, 1.0),
                       rtol=1e-12, atol=0)


def test_cosmicemu_methods_as_ccl():
    # CCL's EmulatorPk methods: the spectrum on the emulator's wavenumbers, between its redshifts by CCL's own spline
    # (not-a-knot, cubic in z), and the table as a Pk2D
    mine = bp.Cosmology(**PARAMS)
    theirs = ccl.Cosmology(**PARAMS, T_ncdm=float(mine.T_ncdm), transfer_function="eisenstein_hu")
    emulator, reference = bp.CosmicemuMTIVPk(), ccl.CosmicemuMTIVPk()
    for a in (1.0, 0.63, np.array([0.9, 0.5])):
        (k, p), (k_ccl, p_ccl) = emulator.get_pk_at_a(mine, a), reference.get_pk_at_a(theirs, a)
        assert np.array_equal(k, k_ccl) and np.shape(p) == np.shape(p_ccl)
        assert np.allclose(p, p_ccl, rtol=TABLE_RTOL, atol=0)
    k = K[K < 4.0]
    assert np.allclose(emulator.get_pk2d(mine)(k, 0.7), reference.get_pk2d(theirs)(k, 0.7, theirs),
                       rtol=SPECTRUM_RTOL, atol=0)
