"""Where boltzemu keeps its files: trained weights (shipped with the package) and training data."""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
PROJECT = PACKAGE.parents[1]                       # the folder holding src/, data/, experiments/
WEIGHTS = PACKAGE / "emulation" / "weights"
GROWTH_WEIGHTS = WEIGHTS / "growth"                # one network per model: <model>.eqx and <model>.json
EMULATOR_WEIGHTS = WEIGHTS / "emulator"            # one folder per emulator model
DATA = PROJECT / "data"                            # CLASS training sets, one folder per emulator model
