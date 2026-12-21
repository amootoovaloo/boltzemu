"""Generate the CLASS pairs of every correction to the transfer emulators (emulator/transfer/corrections.py), one after
the other: uv run python scripts/generate_corrections.py [names...]."""

import sys
import time

from boltzemu.emulator.transfer import corrections
from boltzemu.log import get

logger = get("generate_corrections")

if __name__ == "__main__":
    for name in sys.argv[1:] or list(corrections.CORRECTIONS):
        start = time.perf_counter()
        path = corrections.generate(name)
        logger.info("%s: %.0f s -> %s", name, time.perf_counter() - start, path)
