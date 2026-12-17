"""Train one emulator on its CLASS training set (run generate_class_data.py first).

    uv run python scripts/train_emulator.py --model lcdm                     # or nu, nu_w
    uv run python scripts/train_emulator.py --config configs/nu_w.toml
    uv run python scripts/train_emulator.py --model nu_w --batch-size 1024   # mini-batch Adam

Settings: config.EmulatorRun (the TOML file's [class_data] and [emulator] tables; the options below
override it). They are stored with the weights, in weights/emulator/<model>/settings.json.
"""

import argparse
import time

import numpy as np

from boltzemu.emulation.config import EmulatorRun, load_config
from boltzemu.emulation.transfer import data
from boltzemu.emulation.transfer.network import predict, save, train
from boltzemu.emulation.transfer.pca import choose_components
from boltzemu.paths import DATA

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="TOML file (defaults: src/boltzemu/config.py)")
    parser.add_argument("--model", choices=("lcdm", "nu", "nu_w", "nu_w0wa"))
    parser.add_argument("--batch-size", type=int, help="cosmologies per Adam step (default: all); L-BFGS uses all")
    parser.add_argument("--patience", type=int,
                        help="validation checks without improvement before a stage stops (0: never)")
    arguments = parser.parse_args()
    overrides = {key: value for key, value in (("class_data.model", arguments.model),
                                               ("emulator.batch_size", arguments.batch_size),
                                               ("emulator.early_stopping.patience", arguments.patience))
                 if value is not None}
    run = load_config(arguments.config, EmulatorRun, **overrides)
    model, config = run.class_data.model, run.emulator
    tr, va = data.load(model, "train"), data.load(model, "validation")
    tr["y"] = tr["y"].reshape(len(tr["y"]), -1)       # (n, n_species, n_z, n_k) -> (n, n_species n_z n_k)
    va["y"] = va["y"].reshape(len(va["y"]), -1)
    pca, error = choose_components(tr["y"], va["y"], config.pca_tolerance, config.max_components,
                                   config.pca_max_samples)
    print(f"{model}: PCA {len(pca.scale)} components, validation compression error {error:.1e} "
          f"(explained variance {100 * pca.explained.sum():.5f} %)", flush=True)
    start = time.perf_counter()
    coefficients = pca.encode(tr["y"])
    del tr["y"]
    network, history = train(model, tr["params"], coefficients, pca.arrays(), va["params"], va["y"], config)
    print(f"Adam batch size: {config.batch_size or len(tr['params'])} of {len(tr['params'])} cosmologies", flush=True)
    print(f"training: {time.perf_counter() - start:.0f} s", flush=True)
    error = np.max(np.abs(np.asarray(predict(model, network, pca.arrays(), va["params"])) - va["y"]))
    print(f"validation: max |error in ln T| over all (k, z) = {error:.2e}", flush=True)
    save(model, network, pca.arrays(), tr["k"], tr["z"], tr["species"], run)
    np.save(DATA / model / "emulator_history.npy", np.array([h[1:] for h in history]))
