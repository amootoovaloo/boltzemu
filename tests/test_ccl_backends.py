"""CCL's analytic transfer functions (BBKS, Eisenstein & Hu without wiggles) and matter_power_spectrum="linear",
against CCL."""

import numpy as np
import pytest

import boltzemu as bp

PARAMS = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81)
K = np.geomspace(1e-4, 10, 200)
A = np.array([1.0, 0.5])
LINEAR_RTOL = 5e-6       # the two codes' sigma8 integrals (measured: 1e-6)
HALOFIT_RTOL = 2e-4      # halofit on the same linear spectrum (measured: 1e-4)


@pytest.mark.parametrize("transfer", ["bbks", "eisenstein_hu_nowiggles"])
def test_analytic_transfer_as_ccl(transfer):
    ccl = pytest.importorskip("pyccl")
    mine = bp.Cosmology(**PARAMS, transfer_function=transfer)
    theirs = bp.to_ccl(mine)
    assert theirs._config_init_kwargs["transfer_function"] == transfer
    for a in A:
        assert np.allclose(mine.linear_matter_power(K, a), ccl.linear_matter_power(theirs, K, a),
                           rtol=LINEAR_RTOL, atol=0)
        assert np.allclose(mine.nonlin_matter_power(K, a), ccl.nonlin_matter_power(theirs, K, a),
                           rtol=HALOFIT_RTOL, atol=0)


@pytest.mark.parametrize("transfer", ["bbks", "eisenstein_hu_nowiggles"])
@pytest.mark.parametrize("extension", [dict(m_nu=0.3), dict(m_nu=0.1, mass_split="single"), dict(w0=-0.9, wa=0.1),
                                       dict(Neff=3.5)])
def test_analytic_transfer_beyond_lcdm_as_ccl(transfer, extension):
    # CCL's fits apply to any cosmology: Omega_m counts the massive neutrinos today, the rest acts through the growth
    # (measured: 6e-6; Eisenstein & Hu with wiggles keeps the paper's formula, 0.04% from CCL's:
    # test_eisenstein_hu_differs_from_ccl_as_documented)
    ccl = pytest.importorskip("pyccl")
    mine = bp.Cosmology(**PARAMS, **extension, transfer_function=transfer, matter_power_spectrum="linear",
                        T_ncdm=0.71611)
    theirs = ccl.Cosmology(Omega_c=0.12 / 0.67**2, Omega_b=0.0224 / 0.67**2, h=0.67, n_s=0.965, sigma8=0.81,
                           **extension, transfer_function=transfer, matter_power_spectrum="linear")
    for a in A:
        assert np.allclose(mine.linear_matter_power(K, a), ccl.linear_matter_power(theirs, K, a), rtol=2e-5, atol=0)


def test_linear_nonlinear_spectrum_as_ccl():
    ccl = pytest.importorskip("pyccl")
    mine = bp.Cosmology(**PARAMS, transfer_function="bbks", matter_power_spectrum="linear")
    assert np.array_equal(mine.nonlin_matter_power(K, A), mine.linear_matter_power(K, A))
    theirs = bp.to_ccl(mine)
    assert np.allclose(mine.nonlin_matter_power(K, 1.0), ccl.nonlin_matter_power(theirs, K, 1.0),
                       rtol=LINEAR_RTOL, atol=0)


def test_eisenstein_hu_differs_from_ccl_as_documented():
    # CCL evaluates the baryon-to-photon ratio at z_eq and 1 + z_d and takes y = z_eq / (1 + z_d); boltzemu keeps
    # Eisenstein & Hu's equations (5) and (15), so the two differ around the baryon oscillations only
    # (plan/improvements.md): 0.04%, and 3e-5 on large scales (sigma8 normalised over the oscillations)
    ccl = pytest.importorskip("pyccl")
    mine = bp.Cosmology(**PARAMS, transfer_function="eisenstein_hu")
    theirs = bp.to_ccl(mine)
    ratio = np.asarray(mine.linear_matter_power(K, 1.0)) / ccl.linear_matter_power(theirs, K, 1.0) - 1
    assert np.abs(ratio).max() < 5e-4
    assert np.abs(ratio[K < 1e-3]).max() < 1e-4
