"""The figures show the data of the likelihood, and the download puts the files where the settings look for them."""

import tarfile

import matplotlib
import numpy as np
import pytest

from kids1000.data import load_data
from kids1000.download import BAND_POWER_CHAINS, RELEASE, download_data
from kids1000.figures import pair_rows, plot_band_powers, plot_correlation, plot_redshifts, redshift_distributions

matplotlib.use("Agg")


@pytest.fixture(scope="module")
def data(config):
    """The band powers after the scale cuts."""
    return load_data(config.data, config.scale_cuts)


def test_every_band_power_has_one_panel(data):
    """The pairs of bins share out the data vector, eight bands each."""
    rows = pair_rows(data)
    assert len(rows) == 15
    np.testing.assert_array_equal(np.sort(np.concatenate(list(rows.values()))), np.arange(data.values.size))


def test_band_powers_figure(data):
    """The points and the line of a panel are the data and the prediction."""
    prediction = 2 * data.values
    axes = np.reshape(plot_band_powers(data, prediction).axes, (5, 5))
    for (i, j), rows in pair_rows(data).items():
        ax = axes[j, i]
        points, line = ax.containers[0].lines[0], ax.lines[-1]
        np.testing.assert_allclose(points.get_ydata(), 1e7 * data.values[rows] / data.ell[rows])
        np.testing.assert_allclose(line.get_ydata(), 1e7 * prediction[rows] / data.ell[rows])
    assert sum(ax.get_visible() for ax in axes.flat) == 15


def test_correlation_figure(data):
    """The image is the correlation matrix: ones on its diagonal."""
    image = np.asarray(plot_correlation(data).axes[0].images[0].get_array())
    np.testing.assert_allclose(np.diag(image), 1)
    np.testing.assert_allclose(image, image.T, atol=1e-12)


def test_redshift_figure(likelihood):
    """Five distributions of unit area."""
    z, nz = redshift_distributions(likelihood)
    np.testing.assert_allclose(np.trapezoid(nz, z, axis=1), 1)
    assert len(plot_redshifts(likelihood).axes[0].lines) == 5


def test_download(tmp_path):
    """The files of the release are put in place, and a second call downloads nothing."""
    release = tmp_path / RELEASE
    for name in ("data_fits/bp_data.fits", f"{BAND_POWER_CHAINS}/chain/a.txt", f"{BAND_POWER_CHAINS}/config/b.ini"):
        (release / name).parent.mkdir(parents=True, exist_ok=True)
        (release / name).write_text(name)
    archive = tmp_path / "release.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(release, arcname=RELEASE)
    folder = tmp_path / "data"
    download_data(folder, archive.as_uri())
    assert {str(p.relative_to(folder)) for p in folder.rglob("*.*")} == {"bp_data.fits", "chain/a.txt", "config/b.ini"}
    download_data(folder, "file:///missing")
