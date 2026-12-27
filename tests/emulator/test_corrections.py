"""The corrections of the transfer emulators (neutrino hierarchies, one massive species, N_eff) against CLASS, alone and
with the other extensions, inside jit and differentiated."""

import warnings

import jax
import numpy as np
import pytest

import boltzemu as bp
from boltzemu.backends import class_runs
from boltzemu.emulator.core import description as descriptions
from boltzemu.emulator.core.paths import DEFAULT_SET

warnings.filterwarnings("ignore")
BASE = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965)
K = np.geomspace(1e-3, 10, 120)
Z = np.array([0.0, 1.0, 3.0])


def cosmology(**extension):
    return bp.Cosmology(**BASE, A_s=2.1e-9, transfer_function="emulator", **extension)


def over_class(cosmo):
    pytest.importorskip("classy")
    run = class_runs.for_cosmology(cosmo, A_s=2.1e-9)
    return {
        matter: np.asarray(cosmo.with_matter(matter).linear_matter_power(K, 1 / (1 + Z)))
        / np.array([class_runs.linear_power(run, K, z, cb=matter == "cb" and cosmo.n_massive_nu > 0) for z in Z])
        for matter in (("cb", "total") if cosmo.n_massive_nu else ("cb",))
    }


@pytest.mark.parametrize(
    "extension",
    [
        dict(m_nu=0.07, mass_split="normal"),
        dict(m_nu=0.3, mass_split="normal", w0=-0.85, wa=-0.4),
        dict(m_nu=0.11, mass_split="inverted"),
        dict(m_nu=0.15, mass_split="single"),
        dict(Neff=2.8, T_ncdm=0.70, m_nu=0.2),
        dict(Neff=4.2, m_nu=0.4, w0=-0.8, wa=-0.6),
        dict(m_nu=0.1, T_ncdm=0.71611),
        dict(Neff=3.3, m_nu=0.1, mass_split="normal", Omega_k=0.03, T_CMB=2.75),
        dict(m_nu=[0.02, 0.03, 0.05], Neff=3.3),
        dict(m_nu=[0.05, 0.1]),
    ],
)
@pytest.mark.slow
def test_with_massive_neutrinos_against_class(extension):
    # the shape of the extension's effect (each z normalised at the smallest k): the A_s normalisation is off by a
    # few tenths of a percent with w != -1
    # with massive neutrinos
    dark_energy = {p: extension[p] for p in ("w0", "wa") if p in extension}
    reference = dict(m_nu=float(np.sum(extension["m_nu"])), mass_split="equal", **dark_energy)
    ours, theirs = over_class(cosmology(**extension)), over_class(cosmology(**reference))
    for matter in ours:
        ratio = ours[matter] / theirs[matter]
        assert np.allclose(ratio / ratio[:, :1], 1.0, rtol=0, atol=1e-3), matter


@pytest.mark.parametrize("n_eff", [2.3, 3.6, 4.6])
def test_n_eff_without_massive_neutrinos_against_class(n_eff):
    # without massive neutrinos A_s is exact: the spectrum itself
    assert np.allclose(over_class(cosmology(Neff=n_eff))["cb"], 1.0, rtol=0, atol=3.5e-3)


def test_the_corrections_vanish_at_the_reference():
    # inside jit N_eff is traced, and the correction is evaluated: it is exactly zero at 3.044. (With massive neutrinos
    # w0 and wa are traced too, so the most general emulator, nu_w0wa, is chosen in place of nu: 0.04% apart.)
    for extension, tolerance in (({}, 1e-12), (dict(m_nu=0.1), 1e-3)):
        cosmo = cosmology(**extension)
        traced = jax.jit(lambda c: c.linear_matter_power(K, 1 / (1 + Z)))(cosmo)
        assert np.allclose(traced, cosmo.linear_matter_power(K, 1 / (1 + Z)), rtol=tolerance, atol=0)


@pytest.mark.slow
def test_derivatives():
    def power(n_eff, m_nu):
        return bp.Cosmology(
            **BASE, sigma8=0.8, transfer_function="emulator", Neff=n_eff, m_nu=m_nu, mass_split="normal"
        ).linear_matter_power(K, 1 / 1.5)

    exact = jax.jacfwd(power, argnums=(0, 1))(3.2, 0.1)
    finite = (
        (power(3.2 + 1e-3, 0.1) - power(3.2 - 1e-3, 0.1)) / 2e-3,
        (power(3.2, 0.1 + 1e-4) - power(3.2, 0.1 - 1e-4)) / 2e-4,
    )
    for e, f in zip(exact, finite):
        assert np.allclose(e, f, rtol=0, atol=1e-4 * np.abs(f).max())


def test_the_shipped_corrections():
    folders = sorted((DEFAULT_SET / "corrections").iterdir())
    assert [f.name for f in folders] == [
        "inverted",
        "masses",
        "neff",
        "neff_nu",
        "neff_single",
        "neff_two_masses",
        "normal",
        "single",
        "two_masses",
    ]
    # the largest test error in ln T over each correction's training box (wider than the prior; the joint corrections
    # cover two extensions at once, neff_single measured 0.22%); the set's final check is inside the prior
    for folder in folders:
        description = descriptions.read(folder)
        assert description["kind"] == "correction" and description["test_max_error"] < 2.5e-3
    with pytest.raises(ValueError, match="outside the training range"):
        cosmology(Neff=6.0).linear_matter_power(K, 1.0)
