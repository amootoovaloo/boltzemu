"""Kept for habit: the same as `boltzemu-emulator growth train ...` (see boltzemu.emulator.cli).

    uv run python scripts/train_growth.py --model nu --set wide-box
"""

import sys

from boltzemu.emulator.cli import main

if __name__ == "__main__":
    main(["growth", "train", *sys.argv[1:]])
