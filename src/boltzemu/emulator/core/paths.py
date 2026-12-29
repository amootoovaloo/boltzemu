"""Where boltzemu keeps its files: the emulator sets shipped with the package, and training data."""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]  # src/boltzemu
PROJECT = PACKAGE.parents[1]  # the folder holding src/, data/, tutorials/
SETS = PACKAGE / "emulator" / "sets"  # emulator sets shipped with the package
DEFAULT_SET = SETS / "narrowprior"  # what the name "default" means
SHIPPED_SETS = (DEFAULT_SET, SETS / "wideprior")  # never overwritten unless asked for
EMULATOR_WEIGHTS = DEFAULT_SET / "transfer"  # one folder per model: network.eqx, pca.npz, description.json
DATA = PROJECT / "data"  # CLASS training sets, one folder per emulator model
