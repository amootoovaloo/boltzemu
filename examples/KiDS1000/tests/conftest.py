"""What the tests share: the settings, the likelihood and the published best fit."""

import sys
from pathlib import Path

import numpy as np
import pytest

KIDS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KIDS))

from kids1000.config import load_config  # noqa: E402
from kids1000.likelihood import KiDSLikelihood  # noqa: E402
from kids1000.theory import Parameters  # noqa: E402


@pytest.fixture(scope="session")
def config():
    """The settings of the analysis."""
    return load_config()


@pytest.fixture(scope="session")
def likelihood(config):
    """The likelihood of the KiDS-1000 data."""
    return KiDSLikelihood.from_config(config)


@pytest.fixture(scope="session")
def chain_folder():
    """The folder of the published chain."""
    return KIDS / "data" / "chain"


@pytest.fixture(scope="session")
def best_fit(chain_folder):
    """The published maximum of the posterior (the last row of its file)."""
    row = np.loadtxt(chain_folder / "maxpost_multinest_start_C.txt", ndmin=2)[-1]
    return Parameters(*row[:4], S8=row[12], A_IA=row[6], u=row[7:12])
