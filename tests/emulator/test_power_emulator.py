"""Emulators of P(k, z) trained from arrays, used as CCL uses its emulators: in Cosmology (transfer_function= for the
linear spectrum, matter_power_spectrum= for the nonlinear one) and per call (p_of_k_a=). The training data
here are Eisenstein-Hu with halofit, so the answer is known; the networks are small and briefly trained, so
accuracies are loose and exactness is checked where the emulator is used as it is."""

import jax
import numpy as np
import pytest
from scipy.stats import qmc

import boltzemu as bp
from boltzemu.emulator.core.config import EmulatorConfig

pytestmark = pytest.mark.slow                 # every test uses the emulator trained once below

K = np.logspace(-3, 1, 100)
Z = np.array([0.0, 0.5, 1.0, 2.0])
BOX = {"omega_cdm": (0.11, 0.13), "h": (0.64, 0.72), "sigma8": (0.75, 0.87)}
FAST = EmulatorConfig(width=64, depth=2, adam_steps=3000, lbfgs_steps=3000, log_every=0, pca_tolerance=1e-3)
ELL = np.geomspace(20, 2000, 10)
ZG = np.linspace(0, 2.0, 300)                     # inside the emulators' redshifts
SHEAR = bp.WeakLensing(ZG, np.exp(-0.5 * ((ZG - 0.9) / 0.2) ** 2))


def reference(omega_cdm, h, sigma8, **extra):
    return bp.Cosmology(omega_cdm=omega_cdm, omega_b=0.0224, h=h, n_s=0.965, sigma8=sigma8, **extra)


@pytest.fixture(scope="module")
def emulators():
    unit = qmc.Sobol(3, scramble=True, seed=7).random(160)
    lo, hi = (np.array([BOX[p][i] for p in BOX]) for i in (0, 1))
    samples = lo + unit * (hi - lo)
    linear = np.array([np.asarray(reference(*row).linear_matter_power(K, 1 / (1 + Z))) for row in samples])
    nonlinear = np.array([np.asarray(reference(*row).nonlin_matter_power(K, 1 / (1 + Z))) for row in samples])
    inputs = {name: samples[:, i] for i, name in enumerate(BOX)}
    return (bp.emulator.train("linear_power", inputs, K, linear, Z, ranges=BOX, config=FAST),
            bp.emulator.train("nonlinear_power", inputs, K, nonlinear, Z, ranges=BOX, config=FAST))


def test_saved_and_loaded(emulators, tmp_path):
    linear, _ = emulators
    linear.save(tmp_path / "plin")
    loaded = bp.emulator.load(tmp_path / "plin")
    cosmo = reference(0.12, 0.67, 0.81, transfer_function=linear)
    assert loaded.kind == "linear_power" and loaded.parameters == list(BOX)
    assert np.array_equal(np.asarray(loaded(K, 1 / (1 + Z), cosmo)), np.asarray(linear(K, 1 / (1 + Z), cosmo)))
    assert bp.emulator.describe(tmp_path / "plin")["."]["ranges"] == {p: list(b) for p, b in BOX.items()}
    with pytest.raises(FileExistsError):
        linear.save(tmp_path / "plin")


def test_linear_spectrum_in_cosmology(emulators):
    # transfer_function= an emulator of P(k) itself: the linear spectrum everywhere, as CCL's transfer_function=
    linear, _ = emulators
    emulated = reference(0.12, 0.67, 0.81, transfer_function=linear)
    exact = reference(0.12, 0.67, 0.81)
    assert np.allclose(emulated.linear_matter_power(K, 1 / (1 + Z)), exact.linear_matter_power(K, 1 / (1 + Z)),
                       rtol=1e-2, atol=0)
    assert np.array_equal(np.asarray(emulated.linear_matter_power(K, 1 / (1 + Z))),
                          np.asarray(linear(K, 1 / (1 + Z), emulated)))
    assert np.isclose(float(bp.sigma8(emulated)), 0.81, rtol=1e-2)               # sigma8 follows from it
    k = np.logspace(-2, 0.5, 30)
    assert np.allclose(emulated.nonlin_matter_power(k, 1 / (1 + Z)), exact.nonlin_matter_power(k, 1 / (1 + Z)),
                       rtol=2e-2, atol=0)   # halofit on it
    assert np.allclose(emulated.with_matter("total").linear_matter_power(K, 1 / (1 + Z)),
                       emulated.linear_matter_power(K, 1 / (1 + Z)))
    with pytest.raises(ValueError, match="no separate T"):
        emulated.transfer(K)


def test_nonlinear_spectrum_in_cosmology_and_per_call(emulators):
    _, nonlinear = emulators
    cosmo = reference(0.12, 0.67, 0.81, matter_power_spectrum=nonlinear)
    plain = reference(0.12, 0.67, 0.81)
    assert np.array_equal(np.asarray(bp.nonlin_matter_power(cosmo, K, 0.5)), np.asarray(nonlinear(K, 0.5, cosmo)))
    in_cosmology = np.asarray(bp.angular_cl(cosmo, SHEAR, SHEAR, ELL))
    per_call = np.asarray(bp.angular_cl(plain, SHEAR, SHEAR, ELL, p_of_k_a=nonlinear))     # CCL's Pk2D route
    assert np.allclose(in_cosmology, per_call, rtol=1e-12, atol=0)
    assert np.allclose(in_cosmology, bp.angular_cl(plain, SHEAR, SHEAR, ELL), rtol=2e-2, atol=0)
    with pytest.raises(ValueError, match="matter_power_spectrum"):
        reference(0.12, 0.67, 0.81, matter_power_spectrum="hmcode")


def test_inputs_box_and_redshifts_are_checked(emulators):
    linear, _ = emulators
    with pytest.raises(ValueError, match="training range"):
        reference(0.15, 0.67, 0.81, transfer_function=linear).linear_matter_power(K, 1 / (1 + Z))
    with pytest.raises(ValueError, match="z = 3 is outside the training range"):
        reference(0.12, 0.67, 0.81, transfer_function=linear).linear_matter_power(K, 0.25)
    with pytest.raises(ValueError, match="takes sigma8"):
        bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, A_s=2.1e-9,
                     transfer_function=linear).linear_matter_power(K, 1 / (1 + Z))
    with pytest.raises(ValueError, match="unknown emulator inputs"):
        bp.emulator.train("linear_power", {"tau": np.ones(4)}, K, np.ones((4, len(K))))


def test_derivatives_through_the_emulator(emulators):
    linear, _ = emulators

    def total(sigma8):
        return reference(0.12, 0.67, sigma8, transfer_function=linear).linear_matter_power(K, 1 / (1 + Z)).sum()

    step = 1e-4
    numerical = (total(0.81 + step) - total(0.81 - step)) / (2 * step)
    assert np.isclose(jax.grad(total)(0.81), numerical, rtol=1e-4)


def test_outside_the_box_inside_jit(emulators):
    linear, _ = emulators

    def p(omega_cdm, emulator):
        return reference(omega_cdm, 0.67, 0.81, transfer_function=emulator).linear_matter_power(K, 1 / (1 + Z))

    with pytest.raises(Exception, match="outside the training box"):
        jax.block_until_ready(jax.jit(lambda oc: p(oc, linear))(0.15))
    nan_version = linear.with_outside_box("nan")
    assert np.all(np.isnan(jax.jit(lambda oc: p(oc, nan_version))(0.15)))
    assert linear.with_outside_box("error") is linear
