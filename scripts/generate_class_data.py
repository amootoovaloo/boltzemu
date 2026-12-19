"""Kept for habit: the same as `boltzemu-emulator transfer generate ...` (see boltzemu.emulator.cli).

    uv run python scripts/generate_class_data.py --model nu
"""

import sys

from boltzemu.emulator.cli import main

if __name__ == "__main__":
    main(["transfer", "generate", *sys.argv[1:]])
