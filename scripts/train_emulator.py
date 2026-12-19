"""Kept for habit: the same as `boltzemu-emulator transfer train ...` (see boltzemu.emulator.cli).

    uv run python scripts/train_emulator.py --model nu --set wide-box
"""

import sys

from boltzemu.emulator.cli import main

if __name__ == "__main__":
    main(["transfer", "train", *sys.argv[1:]])
