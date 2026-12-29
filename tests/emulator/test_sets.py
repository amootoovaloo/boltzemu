"""Emulators as self-describing folders: sets and families, descriptions and conventions, the write guard."""

import json
import shutil

import numpy as np
import pytest

import boltzemu as bp
from boltzemu.emulator import build
from boltzemu.emulator.core import description as descriptions
from boltzemu.emulator.core.paths import DEFAULT_SET
from boltzemu.emulator.core.registry import ENVIRONMENT_VARIABLE, destination, guard, resolve
from boltzemu.emulator.core.setconfig import DEFAULT_CONFIG, load_set_config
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
    assert len(summary) == 13  # 4 transfer emulators, 9 corrections
    for entry in summary.values():
        assert entry["conventions"] == descriptions.current_conventions(entry["kind"], entry["conventions"])
        assert entry["conventions"]["growth"] == "ccl"
        assert set(entry["ranges"]) == set(entry["parameters"])


@pytest.mark.slow
def test_a_second_set_beside_the_default(copied_set):
    # the same networks, loaded from another folder, give the same spectra as the default set
    other = bp.emulator.load(copied_set)
    for parameters in (LCDM, NU):
        default = bp.Cosmology(**parameters, transfer_function="emulator").linear_matter_power(K, 1 / (1 + Z))
        copied = bp.Cosmology(**parameters, transfer_function=other.transfer).linear_matter_power(K, 1 / (1 + Z))
        assert np.array_equal(np.asarray(default), np.asarray(copied))
    assert other.transfer != bp.emulator.load("default/transfer")  # different folders
    assert other.transfer == bp.emulator.load(copied_set / "transfer")  # the same folder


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


def test_default_is_the_name_of_the_default_set():
    """The name "default" stands for the default set, alone or as the first part of a name."""
    assert resolve("default") == resolve(DEFAULT_SET.name) == DEFAULT_SET.resolve()
    assert resolve("default/transfer") == (DEFAULT_SET / "transfer").resolve()
    assert load_set_config().name == DEFAULT_SET.name


def test_the_shipped_sets_are_not_overwritten(tmp_path):
    with pytest.raises(PermissionError, match="shipped set"):
        guard(DEFAULT_SET / "transfer" / "lcdm")
    with pytest.raises(PermissionError, match="shipped set"):
        build.build(load_set_config(), DEFAULT_SET)  # refused before any CLASS run
    guard(tmp_path / "anything")  # elsewhere is fine


def test_a_folder_without_a_manifest_is_refused(copied_set):
    (copied_set / "set.json").unlink()
    with pytest.raises(FileNotFoundError, match="not part of an emulator set"):
        bp.emulator.load(copied_set / "transfer")


def test_log_sampled_inputs():
    """Points uniform in the logarithm of an input: the others and the hashes of uniform sets do not change."""
    ranges = {"omega_cdm": (0.05, 0.2), "h": (0.6, 0.8)}
    plain, logarithmic = build.sobol(ranges, 256, 1), build.sobol(ranges, 256, 1, ("omega_cdm",))
    np.testing.assert_array_equal(plain[:, 1], logarithmic[:, 1])
    assert 0.05 <= logarithmic[:, 0].min() and logarithmic[:, 0].max() <= 0.2
    assert np.mean(logarithmic[:, 0] < 0.1) == pytest.approx(0.5, abs=0.02)  # half of the points per factor of two
    default = load_set_config()
    assert load_set_config(log_sampled=["Neff"]).model_data_hash("nu") == default.model_data_hash("nu")
    assert load_set_config(log_sampled=["omega_cdm"]).model_data_hash("nu") != default.model_data_hash("nu")
    with pytest.raises(ValueError, match="log_sampled"):
        load_set_config(log_sampled=["omega_x"])


def test_wideprior_contains_the_default_box():
    """What the default set covers, the wide one covers too, for every model and correction."""
    default, wide = load_set_config(), load_set_config(DEFAULT_CONFIG.with_name("wideprior.toml"))
    assert set(default.models) == set(wide.models)
    for ranges in ("model_ranges", "correction_ranges"):
        for name in default.models if ranges == "model_ranges" else default.corrections():
            inner, outer = getattr(default, ranges)(name), getattr(wide, ranges)(name)
            for p, (low, high) in inner.items():
                assert outer[p][0] <= low and high <= outer[p][1], (name, p, inner[p], outer[p])


def test_a_shipped_set_is_protected_once_checked(tmp_path, monkeypatch):
    """A build that stopped before its final check can be resumed; a finished set is refused."""
    monkeypatch.setattr("boltzemu.emulator.core.registry.SHIPPED_SETS", (tmp_path,))
    (tmp_path / "set.json").write_text(json.dumps({"check": None}))
    guard(tmp_path)
    (tmp_path / "set.json").write_text(json.dumps({"check": {"passed": True}}))
    with pytest.raises(PermissionError, match="shipped set"):
        guard(tmp_path / "transfer")
