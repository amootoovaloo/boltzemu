"""Emulators as self-describing folders: sets and families, descriptions and conventions, the write guard."""

import json
import shutil

import numpy as np
import pytest

import boltzemu as bp
from boltzemu.backends.growth import pinn
from boltzemu.emulator.core import description as descriptions
from boltzemu.emulator.core.config import GrowthConfig
from boltzemu.emulator.core.paths import DEFAULT_SET
from boltzemu.emulator.core.registry import ENVIRONMENT_VARIABLE, destination, guard, resolve
from boltzemu.emulator.growth.network import load_growth, save_growth

K, Z = np.logspace(-3, 0, 40), np.array([0.0, 1.0])
LCDM = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81)
NU = dict(LCDM, m_nu=0.1, n_massive_nu=3)


@pytest.fixture()
def copied_set(tmp_path):
    folder = tmp_path / "copy"
    shutil.copytree(DEFAULT_SET, folder)
    return folder


def test_default_set_and_its_descriptions():
    default = bp.emulator.load("default")
    assert default.names == ["corrections", "growth", "transfer"]
    assert sorted(default.transfer.models) == ["lcdm", "nu", "nu_w", "nu_w0wa"]
    summary = bp.emulator.describe("default")
    assert len(summary) == 13                     # 4 transfer emulators, 4 growth networks, 5 corrections
    for entry in summary.values():
        assert entry["conventions"] == descriptions.conventions(entry["kind"])
        assert set(entry["ranges"]) == set(entry["parameters"])


@pytest.mark.slow
def test_a_second_set_beside_the_default(copied_set):
    # the same networks, loaded from another folder, give the same spectra as the default set
    other = bp.emulator.load(copied_set)
    for parameters in (LCDM, NU):
        default = bp.Cosmology(**parameters, transfer_function="emulator",
                               growth="pinn").linear_matter_power(K, 1 / (1 + Z))
        copied = bp.Cosmology(**parameters, transfer_function=other.transfer,
                              growth=other.growth).linear_matter_power(K, 1 / (1 + Z))
        assert np.array_equal(np.asarray(default), np.asarray(copied))
    assert other.transfer != bp.emulator.load("default/transfer")              # different folders
    assert other.transfer == bp.emulator.load(copied_set / "transfer")         # the same folder


def test_names_through_the_environment(copied_set, monkeypatch):
    monkeypatch.setenv(ENVIRONMENT_VARIABLE, str(copied_set.parent))
    assert resolve("copy") == copied_set.resolve()
    assert destination("wide-box") == copied_set.parent.resolve() / "wide-box"
    with pytest.raises(FileNotFoundError, match="no emulator named"):
        resolve("no-such-set")


def test_a_family_falls_back_to_a_more_general_model(copied_set):
    for name in ("lcdm", "nu", "nu_w"):
        shutil.rmtree(copied_set / "transfer" / name)
    only = bp.emulator.load(copied_set / "transfer")
    pk = bp.Cosmology(**NU, transfer_function=only, growth="pinn").linear_matter_power(K, 1 / (1 + Z))  # by nu_w0wa
    reference = bp.Cosmology(**NU, transfer_function="emulator", growth="pinn").linear_matter_power(K, 1 / (1 + Z))
    assert np.allclose(pk, reference, rtol=2e-3, atol=0)
    with pytest.raises(NotImplementedError, match="lcdm"):
        bp.Cosmology(**LCDM, transfer_function=only).linear_matter_power(K, 1 / (1 + Z))


def test_conventions_and_format_are_checked(copied_set):
    path = copied_set / "growth" / "nu" / descriptions.FILE
    description = json.loads(path.read_text())
    description["conventions"]["N_eff"] = 3.046
    path.write_text(json.dumps(description))
    with pytest.raises(ValueError, match="N_eff"):
        load_growth("nu", copied_set / "growth")
    description["format_version"] = descriptions.FORMAT_VERSION + 1
    path.write_text(json.dumps(description))
    with pytest.raises(ValueError, match="format_version"):
        load_growth("nu", copied_set / "growth")


def test_the_default_set_is_not_overwritten(tmp_path):
    network, _ = pinn.network("lcdm")
    with pytest.raises(PermissionError, match="default set"):
        save_growth(network)
    with pytest.raises(PermissionError, match="default set"):
        guard(DEFAULT_SET / "transfer" / "lcdm")
    guard(tmp_path / "anything")                                                 # elsewhere is fine
    save_growth(network, GrowthConfig(model="lcdm"), tmp_path / "growth")
    reloaded, description = load_growth("lcdm", tmp_path / "growth")
    assert description["provenance"]["created"] is not None
    a = np.logspace(-3, 0, 20)
    assert np.allclose(bp.emulator.load(tmp_path / "growth").growth_of_a(a, [0.31, 0.67], "lcdm"),
                       pinn.growth_of_a(a, 0.31, 0.67), rtol=1e-12, atol=0)
