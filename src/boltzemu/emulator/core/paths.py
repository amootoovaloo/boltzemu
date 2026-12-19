"""Where boltzemu keeps its files: the emulator sets shipped with the package, and training data."""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]          # src/boltzemu
PROJECT = PACKAGE.parents[1]                           # the folder holding src/, data/, experiments/
SETS = PACKAGE / "emulator" / "sets"                   # emulator sets shipped with the package
DEFAULT_SET = SETS / "default"
EMULATOR_WEIGHTS = DEFAULT_SET / "transfer"            # one folder per model: network.eqx, pca.npz, description.json
GROWTH_WEIGHTS = DEFAULT_SET / "growth"                # one folder per model: network.eqx, description.json
DATA = PROJECT / "data"                                # CLASS training sets, one folder per emulator model
