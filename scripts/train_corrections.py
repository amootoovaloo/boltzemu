"""Train the corrections of the transfer emulators (emulator/transfer/corrections.py) from their stored CLASS pairs and
add them to the shipped default set: uv run python scripts/train_corrections.py [names...]."""

import sys
import time

from boltzemu.emulator.core.paths import DEFAULT_SET
from boltzemu.emulator.transfer import corrections
from boltzemu.log import get

logger = get("train_corrections")

if __name__ == "__main__":
    for name in sys.argv[1:] or list(corrections.CORRECTIONS):
        start = time.perf_counter()
        network, arrays, description = corrections.train(name)
        corrections.save(DEFAULT_SET / "corrections", network, arrays, description, overwrite_default=True)
        logger.info("%s: %.0f s, largest correction %.2g %%, largest test error %.2g %%", name,
                    time.perf_counter() - start, 100 * description["largest_correction"],
                    100 * description["test_max_error"])
