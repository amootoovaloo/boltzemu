import pytest

import boltzemu as bp


def test_omega_m():
    cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81)
    assert cosmo.omega_m == pytest.approx((0.12 + 0.0224) / 0.67**2)


def test_unknown_backend():
    with pytest.raises(ValueError):
        bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81, transfer_function="nothing")
