"""The emulators with massive neutrinos: "nu", "nu_w" (constant w) and "nu_w0wa" (w0 and wa), for cold
dark matter and baryons and for all matter. Each test is skipped until its emulator is trained."""

import numpy as np
import pytest

import boltzemu as be
from boltzemu.backends import class_runs
from boltzemu.emulator import build
from boltzemu.emulator.core.models import choose_model
from boltzemu.emulator.core.paths import EMULATOR_WEIGHTS as WEIGHTS
from boltzemu.emulator.core.setconfig import MODEL_INPUTS, load_set_config

MODELS = ["nu", "nu_w", "nu_w0wa"]


def trained(model):
    return (WEIGHTS / model / "description.json").exists()


def cosmology(model, params, **kw):
    values = dict(zip(MODEL_INPUTS[model], params))
    return be.Cosmology(
        omega_cdm=values["omega_cdm"],
        omega_b=values["omega_b"],
        h=values["h"],
        n_s=0.965,
        sigma8=0.8,
        m_nu=values["m_nu"],
        w0=values.get("w0", -1.0),
        wa=values.get("wa", 0.0),
        transfer_function="emulator",
        mass_split="equal",
        **kw,
    )


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("index, matter", [(0, "cb"), (1, "total")])
@pytest.mark.slow
def test_held_out_cosmologies(model, index, matter):
    if not trained(model):
        pytest.skip(f"'{model}' emulator not trained")
    if not build.model_data_path(load_set_config(), model, "test").exists():
        pytest.skip("the default set's CLASS runs are not here (boltzemu-emulator set build)")
    test = build.load_model_data(model, "test")
    test["params"], test["transfer"] = test["params"][:20], test["transfer"][:20]
    assert list(test["species"]) == ["cb", "total"]
    for params, t_class in zip(test["params"], test["transfer"][:, index]):
        cosmo = cosmology(model, params, matter=matter)
        d = np.asarray(cosmo.growth_factor_unnorm(1 / (1 + (test["z"]))))  # CCL's growth, as the emulators' y
        t = np.asarray(cosmo.transfer(test["k"], 1 / (1 + (test["z"])))) * (d / d[0])[:, None]
        assert np.max(np.abs(t / t_class - 1)) < 5e-3


@pytest.mark.parametrize("matter", ["cb", "total"])
def test_power_against_class(matter):
    if not trained("nu_w0wa"):
        pytest.skip("'nu_w0wa' emulator not trained")
    pytest.importorskip("classy")

    c = class_runs.run(0.12, 0.0224, 0.67, 0.965, m_nu=0.15, n_massive=3, w0=-0.9, wa=-0.5)
    sigma8 = c.sigma8_cb() if matter == "cb" else c.sigma8()
    cosmo = be.Cosmology(
        omega_cdm=0.12,
        omega_b=0.0224,
        h=0.67,
        n_s=0.965,
        sigma8=sigma8,
        m_nu=0.15,
        w0=-0.9,
        wa=-0.5,
        transfer_function="emulator",
        matter=matter,
    )
    k = np.logspace(-4, 0, 60)
    for z in (0.0, 2.0, 8.0):
        pk = np.asarray(cosmo.linear_matter_power(k, 1 / (1 + z)))
        assert np.max(np.abs(pk / class_runs.linear_power(c, k, z, cb=matter == "cb") - 1)) < 2e-3


def test_total_matter_is_lower():
    # massive neutrinos do not cluster on small scales: the total-matter spectrum lies below P_cb there
    if not trained("nu"):
        pytest.skip("'nu' emulator not trained")
    base = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, A_s=2.1e-9, m_nu=0.3, transfer_function="emulator")
    k = np.array([1e-4, 1.0])
    cb = np.asarray(be.Cosmology(**base, matter="cb").linear_matter_power(k, 1.0))
    total = np.asarray(be.Cosmology(**base, matter="total").linear_matter_power(k, 1.0))
    assert abs(total[0] / cb[0] - 1) < 1e-3 and total[1] / cb[1] < 0.98


def test_model_choice():
    base = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.8)
    assert choose_model(be.Cosmology(**base)) == "lcdm"
    assert choose_model(be.Cosmology(**base, m_nu=0.1)) == "nu"
    assert choose_model(be.Cosmology(**base, m_nu=0.1, w0=-0.9)) == "nu_w"
    assert choose_model(be.Cosmology(**base, m_nu=0.1, wa=0.1)) == "nu_w0wa"
    with pytest.raises(NotImplementedError):
        choose_model(be.Cosmology(**base, w0=-0.9))  # w without neutrinos
    assert choose_model(be.Cosmology(**base, m_nu=0.1, mass_split="single")) == "nu"  # with its correction
