"""Emulator sets built as a whole (emulator.build): a tiny set end to end, used as a whole, and refused when its
conventions differ."""

import json
import shutil

import numpy as np
import pytest

import boltzemu as bp
from boltzemu.emulator import build
from boltzemu.emulator.core.config import EmulatorConfig
from boltzemu.emulator.core.setconfig import SetConfig, load_set_config

QUICK = EmulatorConfig(adam_steps=300, lbfgs_steps=100, log_every=0)


def test_configuration_derives_every_correction():
    default = load_set_config()
    assert default.corrections() == [
        "neff",
        "neff_nu",
        "normal",
        "inverted",
        "single",
        "neff_single",
        "masses",
        "two_masses",
        "neff_two_masses",
    ]
    assert SetConfig(models={"lcdm": {}}).corrections() == ["neff"]
    assert default.model_ranges("nu")["m_nu"] == (0.016, 0.544)  # the prior widened by 10%
    assert default.correction_ranges("normal")["m_nu"][0] > 0.0592  # above the hierarchy's smallest sum
    assert default.in_prior(m_nu=0.1) and not default.in_prior(m_nu=0.52)
    with pytest.raises(ValueError, match="empty"):
        SetConfig(priors={"h": (0.8, 0.6)})


@pytest.mark.slow
def test_a_tiny_set_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("classy")
    monkeypatch.setattr(build.runs, "DATA", tmp_path / "data")  # where the runs are written
    config = SetConfig(
        name="tiny",
        models={"lcdm": {"sizes": (16, 8, 8)}},
        correction_sizes={"neff": (8, 4, 4)},
        priors={"Neff": (2.9, 3.2)},
        emulator=QUICK,
        correction_emulator=QUICK,
        tolerance=1.0,
        workers=4,
    )
    folder = tmp_path / "tiny"
    build.build(config, folder, check_per_model=2, check_combinations=0)
    assert build.status(config, folder)["transfer/lcdm"] == "trained"
    manifest = build.read_manifest(folder)
    assert set(manifest["components"]) == {"transfer/lcdm", "corrections/neff"}
    assert manifest["conventions"]["growth"] == "ccl" and manifest["check"]["cases"] == 2
    # used as a whole: its corrections, never the shipped set's
    family = bp.emulator.load(folder / "transfer")
    assert family.set_folder == folder.resolve()
    cosmo = bp.Cosmology(
        omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, A_s=2.1e-9, Neff=3.1, transfer_function=family
    )
    assert family.corrections(cosmo) == ["neff"]
    assert np.all(np.isfinite(np.asarray(cosmo.linear_matter_power(np.geomspace(1e-3, 1, 20), 1.0))))
    # resuming changes nothing; a set built with another growth convention is refused
    build.build(config, folder, check_per_model=2, check_combinations=0)
    other = tmp_path / "other"  # a copy: the networks are cached by folder
    shutil.copytree(folder, other)
    path = other / "transfer" / "lcdm" / "description.json"
    description = json.loads(path.read_text())
    description["conventions"]["growth_settings"]["ode_steps"] += 1
    path.write_text(json.dumps(description))
    with pytest.raises(ValueError, match="other conventions"):
        bp.Cosmology(
            omega_cdm=0.12,
            omega_b=0.0224,
            h=0.67,
            n_s=0.965,
            A_s=2.1e-9,
            transfer_function=bp.emulator.load(other / "transfer"),
        ).linear_matter_power(0.1, 1.0)
