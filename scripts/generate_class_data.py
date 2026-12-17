"""Generate the CLASS training, validation and test sets of one emulator.

    uv run --extra class python scripts/generate_class_data.py --model lcdm        # or nu, nu_w
    uv run --extra class python scripts/generate_class_data.py --config configs/nu_w.toml

Settings: config.ClassDataConfig (the [class_data] table of the TOML file; --model overrides it).
"""

import argparse
import time
import warnings

from boltzemu.emulation.config import EmulatorRun, load_config
from boltzemu.emulation.transfer.data import generate

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="TOML file (defaults: src/boltzemu/config.py)")
    parser.add_argument("--model", choices=("lcdm", "nu", "nu_w", "nu_w0wa"))
    arguments = parser.parse_args()
    overrides = {"class_data.model": arguments.model} if arguments.model else {}
    config = load_config(arguments.config, EmulatorRun, **overrides).class_data
    for name, n in zip(("train", "validation", "test"), config.sizes):
        start = time.perf_counter()
        path = generate(config, name)
        print(f"{config.model} {name}: {n} CLASS runs in {time.perf_counter() - start:.0f} s -> {path}", flush=True)
