"""Download the public KiDS-1000 data (17 MB): the band powers, their covariance, the n(z) and the published chain."""

import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

URL = "https://kids.strw.leidenuniv.nl/DR4/data_files/KiDS1000_cosmic_shear_data_release.tgz"
RELEASE = "KiDS1000_cosmis_shear_data_release"  # spelled this way in the release
BAND_POWER_CHAINS = "chains_and_config_files/main_chains_iterative_covariance/bp"


def download_data(folder: Path, url: str = URL) -> None:
    """Put the data in a folder, as README.md does; nothing is downloaded if they are there already."""
    if any(folder.glob("bp_*.fits")) and (folder / "chain").is_dir():
        return
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        archive = Path(temporary) / "release.tgz"
        with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as file:
            shutil.copyfileobj(response, file)
        with tarfile.open(archive) as tar:
            tar.extractall(temporary, filter="data")
        release = Path(temporary) / RELEASE
        for name in ("chain", "config"):
            shutil.copytree(release / BAND_POWER_CHAINS / name, folder / name, dirs_exist_ok=True)
        for file in (release / "data_fits").glob("bp_*.fits"):
            shutil.copy(file, folder)
