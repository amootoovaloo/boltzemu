"""Emulators as self-describing folders: sets and families, descriptions and conventions, the write guard."""

import json
import shutil

import numpy as np
import pytest

import boltzemu as bp
from boltzemu.emulator.core import description as descriptions
from boltzemu.emulator.core.paths import DEFAULT_SET
from boltzemu.emulator.core.registry import ENVIRONMENT_VARIABLE, destination, guard, resolve
from boltzemu.emulator.transfer import network as transfer_network

K, Z = np.logspace(-3, 0, 40), np.array([0.0, 1.0])
LCDM = dict(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81)
NU = dict(LCDM, m_nu=0.1)


@pytest.fixture()
def copied_set(tmp_path):
    folder = tmp_path / "copy"
    shutil.copytree(DEFAULT_SET, folder)
    return folder


def test_default_set_and_its_descriptions():
    default = bp.emulator.load("default")
    assert default.names == ["corrections", "transfer"]
    assert sorted(default.transfer.models) == ["lcdm", "nu", "nu_w", "nu_w0wa"]
    summary = bp.emulator.describe("default")
    assert len(summary) == 11                     # 4 transfer emulators, 7 corrections
    for entry in summary.values():
        assert entry["conventions"] == descriptions.conventions(entry["kind"])
        assert set(entry["ranges"]) == set(entry["parameters"])


@pytest.mark.slow
def test_a_second_set_beside_the_default(copied_set):
    # the same networks, loaded from another folder, give the same spectra as the default set
    other = bp.emulator.load(copied_set)
    for parameters in (LCDM, NU):
        default = bp.Cosmology(**parameters, transfer_function="emulator").linear_matter_power(K, 1 / (1 + Z))
        copied = bp.Cosmology(**parameters, transfer_function=other.transfer).linear_matter_power(K, 1 / (1 + Z))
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
    pk = bp.Cosmology(**NU, transfer_function=only).linear_matter_power(K, 1 / (1 + Z))  # by nu_w0wa
    reference = bp.Cosmology(**NU, transfer_function="emulator").linear_matter_power(K, 1 / (1 + Z))
    assert np.allclose(pk, reference, rtol=2e-3, atol=0)
    with pytest.raises(NotImplementedError, match="lcdm"):
        bp.Cosmology(**LCDM, transfer_function=only).linear_matter_power(K, 1 / (1 + Z))


def test_conventions_and_format_are_checked(copied_set):
    path = copied_set / "transfer" / "nu" / descriptions.FILE
    description = json.loads(path.read_text())
    description["conventions"]["N_eff"] = 3.046
    path.write_text(json.dumps(description))
    with pytest.raises(ValueError, match="N_eff"):
        transfer_network.load(copied_set / "transfer" / "nu")
    description["format_version"] = descriptions.FORMAT_VERSION + 1
    path.write_text(json.dumps(description))
    with pytest.raises(ValueError, match="format_version"):
        transfer_network.load(copied_set / "transfer" / "nu")


def test_the_default_set_is_not_overwritten(tmp_path):
    network, arrays, description = transfer_network.load(DEFAULT_SET / "transfer" / "lcdm")
    grids = {name: value for name, value in arrays.items() if name not in ("k", "z")}
    save = dict(network=network, pca_arrays=grids, k=arrays["k"], z=arrays["z"], species=description["species"])
    with pytest.raises(PermissionError, match="default set"):
        transfer_network.save(DEFAULT_SET / "transfer", "lcdm", **save)
    with pytest.raises(PermissionError, match="default set"):
        guard(DEFAULT_SET / "transfer" / "lcdm")
    guard(tmp_path / "anything")                                                 # elsewhere is fine
    transfer_network.save(tmp_path / "transfer", "lcdm", **save)
    reloaded, _, saved = transfer_network.load(tmp_path / "transfer" / "lcdm")
    assert saved["provenance"]["created"] is not None
    pk = bp.Cosmology(**LCDM, transfer_function=bp.emulator.load(tmp_path / "transfer")).linear_matter_power(K, 1.0)
    reference = bp.Cosmology(**LCDM, transfer_function="emulator").linear_matter_power(K, 1.0)
    assert np.allclose(pk, reference, rtol=1e-12, atol=0)
