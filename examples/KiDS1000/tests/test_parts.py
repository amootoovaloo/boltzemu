"""The parts of the likelihood, each against an exact result or the data file."""

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.interpolate import interp1d

from kids1000.__main__ import main
from kids1000.band_powers import band_edges, band_power_matrix, window_functions
from kids1000.config import DEFAULT_CONFIG, KIDS, Prior, ScaleCuts, load_config
from kids1000.data import kept, load_data
from kids1000.priors import check_box, constrain, unconstrained_centre, variance
from kids1000.redshifts import RedshiftDistributions


def test_windows_of_all_angles_are_the_bands(config):
    """Measured at every angle, a band power is the mean of l^2 C_l over its band alone."""
    settings = config.band_powers.model_copy(
        update=dict(theta_range=(0.01, 20000.0), n_theta=60000, apodisation_width=0.0)
    )
    edges = band_edges(settings)
    ell = np.geomspace(20, 8000, 200)
    windows = window_functions(ell, settings) / ell**2 * np.log(edges[1] / edges[0])
    inside = (ell > 1.05 * edges[4]) & (ell < 0.95 * edges[5])
    outside = (ell > 1.5 * edges[5]) | (ell < edges[4] / 1.5)
    assert np.mean(windows[4, inside]) == pytest.approx(1, abs=2e-3)
    assert abs(np.mean(windows[4, outside])) < 2e-3


def test_band_powers_have_converged(config):
    """Finer integrals and more multipoles give the same band powers."""
    settings = config.band_powers
    finer = settings.model_copy(update=dict(n_theta=2 * settings.n_theta, n_ell_window=2 * settings.n_ell_window))

    def band_powers(settings, n_ell):
        """The band powers of a smooth spectrum."""
        ell = np.geomspace(*config.angular_spectra.ell_range, n_ell)
        return band_power_matrix(ell, settings) @ (1e-9 * (ell / 100) ** -1.2 / (1 + (ell / 800) ** 0.7))

    coarse = band_powers(settings, config.angular_spectra.n_ell)
    np.testing.assert_allclose(coarse, band_powers(finer, 200), rtol=1e-5)


def test_data_blocks_and_cuts(config):
    """The shear block of the covariance is read, and the cuts apply to data and covariance alike."""
    data = load_data(config.data, config.scale_cuts)
    assert len(data.values) == 120  # 15 pairs of redshift bins, 8 bands
    # the errors of the first block of the covariance, galaxy-galaxy lensing, reach 4e-3
    assert np.sqrt(np.diag(data.covariance)).max() < 1e-3
    cuts = ScaleCuts(ell_range=(200.0, 1500.5), cut_pairs=((5, 1), (5, 5)))
    cut = load_data(config.data, cuts)
    assert len(cut.values) == 13 * 6
    assert cut.covariance.shape == (78, 78)
    assert not np.any((cut.bin_1 == 0) & (cut.bin_2 == 4))


def test_cut_pairs_in_either_order():
    """A pair of redshift bins can be named either way round."""
    ell, first, second = np.full(3, 300.0), np.array([1, 1, 2]), np.array([1, 2, 2])
    for pair in ((1, 2), (2, 1)):
        cuts = ScaleCuts(ell_range=(100.0, 1500.0), cut_pairs=(pair,))
        np.testing.assert_array_equal(kept(ell, first, second, cuts), [True, False, True])


def test_shifted_distributions_are_scipys(config):
    """The splines in JAX are scipy's cubic interpolation, shifted."""
    data = load_data(config.data, config.scale_cuts)
    distributions = RedshiftDistributions.from_histograms(data.z, data.nz, data.shift_covariance, 300)
    u = np.array([1.0, -2.0, 0.5, 3.0, -1.0])
    shifts = np.linalg.cholesky(data.shift_covariance) @ u
    np.testing.assert_allclose(distributions.shifts(u), shifts, rtol=1e-12)
    for i, shifted in enumerate(np.asarray(distributions(u))):
        reference = interp1d(data.z, data.nz[i], kind="cubic", bounds_error=False, fill_value=0.0)
        np.testing.assert_allclose(shifted, reference(np.asarray(distributions.z) - shifts[i]), atol=1e-10)


def test_priors_are_checked(config):
    """A malformed prior, and one wider than the emulators' box, are refused."""
    with pytest.raises(ValidationError, match="exactly one"):
        Prior(uniform=(0.0, 1.0), fixed=0.5)
    check_box(config.priors, config.cosmology.transfer_function)
    with pytest.raises(ValueError, match="outside the training box"):
        check_box(config.priors, "default/transfer")


def test_priors_in_the_unconstrained_space():
    """The middle of a prior maps to its middle, and its variance is that of the distribution."""
    uniform, normal = Prior(uniform=(2.0, 6.0)), Prior(normal=(1.0, 0.5))
    assert float(constrain(uniform, unconstrained_centre(uniform)[0])) == pytest.approx(4.0)
    assert float(constrain(normal, unconstrained_centre(normal)[0])) == pytest.approx(1.0)
    assert variance(uniform) == pytest.approx(16 / 12)
    assert variance(normal) == pytest.approx(0.25)


def _config_file(folder, **replaced):
    """A copy of the settings in another folder, some of its values replaced."""
    lines = DEFAULT_CONFIG.read_text().splitlines()
    for name, value in replaced.items():
        lines = [f'{name} = "{value}"' if line.startswith(f"{name} = ") else line for line in lines]
    path = folder / "settings.toml"
    path.write_text("\n".join(lines))
    return path


def test_paths_start_at_the_example(tmp_path, monkeypatch):
    """Relative paths depend neither on the place of the settings nor on the folder the program runs in."""
    monkeypatch.chdir(tmp_path)
    config = load_config(_config_file(tmp_path, transfer_function="configs", output="chains/mine.npz"))
    assert config.data.file.is_file() and config.data.shift_covariance_file.is_file()
    assert config.sampler.output == KIDS / "chains" / "mine.npz"
    # a folder that exists is a path; anything else is a name of boltzemu's
    assert config.cosmology.transfer_function == str(KIDS / "configs")
    named = _config_file(tmp_path, transfer_function="default/transfer")
    assert load_config(named).cosmology.transfer_function == "default/transfer"


def test_chains_are_not_overwritten(tmp_path):
    """An existing file of chains stops the command before it samples."""
    (tmp_path / "chain.npz").touch()
    with pytest.raises(SystemExit, match="--overwrite"):
        main(["--config", str(_config_file(tmp_path, output=tmp_path / "chain.npz"))])
