"""Train the growth network of one model on the growth equation (no data needed).

    uv run python scripts/train_growth.py --model nu_w0wa      # or lcdm, nu, nu_w
    uv run python scripts/train_growth.py --config configs/growth.toml
    uv run python scripts/train_growth.py --model nu_w0wa --resume --steps 30000   # continue a training

Settings: config.GrowthConfig (the TOML file's [growth] table; --model overrides it). The network and
its settings are stored in weights/growth/<model>.eqx and .json; the loss history in
data/growth_history_<model>.npy.
"""

import argparse
import time

import numpy as np

from boltzemu.emulation.config import GrowthConfig, load_config
from boltzemu.emulation.growth import load_growth, save_growth, train_growth
from boltzemu.paths import DATA

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="TOML file (defaults: src/boltzemu/config.py)")
    parser.add_argument("--model", choices=("lcdm", "nu", "nu_w", "nu_w0wa"))
    parser.add_argument("--steps", type=int, help="L-BFGS iterations (default: config)")
    parser.add_argument("--resume", action="store_true", help="continue from the stored network (same shape)")
    arguments = parser.parse_args()
    overrides = {key: value for key, value in (("model", arguments.model), ("max_steps", arguments.steps))
                 if value is not None}
    config = load_config(arguments.config, GrowthConfig, **overrides)
    start_from = load_growth(config.model)[0] if arguments.resume else None
    print(f"{config.model}: a_initial {config.a_initial:g}, {config.depth} x {config.width} network, "
          f"{config.n_collocation} collocation points", flush=True)
    start = time.perf_counter()
    network, history = train_growth(config, start_from)
    print(f"training: {time.perf_counter() - start:.0f} s, {len(history)} steps, final loss {history[-1]:.2e}",
          flush=True)
    save_growth(network, config)
    DATA.mkdir(exist_ok=True)
    np.save(DATA / f"growth_history_{config.model}.npy", np.array(history))
