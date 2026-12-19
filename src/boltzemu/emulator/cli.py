"""The boltzemu-emulator command: generate training data, train boltzemu's emulators, describe emulators.

    boltzemu-emulator transfer generate --model nu                   # CLASS sets (needs the class extra)
    boltzemu-emulator transfer train --model nu --set wide-box       # the transfer emulator of a model
    boltzemu-emulator growth train --model nu --set wide-box         # the growth network of a model
    boltzemu-emulator describe default                               # what a set (or an emulator) covers

--set names the set the new networks go to (a name, under BOLTZEMU_EMULATORS or the package's sets, or a
path); the shipped default set is refused unless --overwrite-default. Settings: emulator/core/config.py,
overridden by --config (a TOML file) and the options. The recipe's box is emulator/core/priors.py.
"""

import argparse
import json
import time
import warnings

import numpy as np

from boltzemu.emulator.api import describe
from boltzemu.emulator.core.config import EmulatorRun, GrowthConfig, load_config
from boltzemu.emulator.core.paths import DATA
from boltzemu.emulator.core.pca import choose_components
from boltzemu.emulator.core.registry import destination, resolve
from boltzemu.emulator.growth.network import load_growth, save_growth, train_growth
from boltzemu.emulator.transfer import data
from boltzemu.emulator.transfer.data import generate
from boltzemu.emulator.transfer.network import box, predict, save, train

MODELS = ("lcdm", "nu", "nu_w", "nu_w0wa")


def _generate(arguments):
    warnings.filterwarnings("ignore")
    overrides = {"class_data.model": arguments.model} if arguments.model else {}
    config = load_config(arguments.config, EmulatorRun, **overrides).class_data
    for name, n in zip(("train", "validation", "test"), config.sizes):
        start = time.perf_counter()
        path = generate(config, name)
        print(f"{config.model} {name}: {n} CLASS runs in {time.perf_counter() - start:.0f} s -> {path}", flush=True)


def _train_transfer(arguments):
    overrides = {key: value for key, value in (("class_data.model", arguments.model),
                                               ("emulator.batch_size", arguments.batch_size),
                                               ("emulator.early_stopping.patience", arguments.patience))
                 if value is not None}
    run = load_config(arguments.config, EmulatorRun, **overrides)
    model, config = run.class_data.model, run.emulator
    folder = destination(arguments.set, arguments.overwrite_default) / "transfer"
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
    names, ranges = box(model)
    error = np.max(np.abs(np.asarray(predict({"parameters": names, "ranges": ranges}, network, pca.arrays(),
                                             va["params"])) - va["y"]))
    print(f"validation: max |error in ln T| over all (k, z) = {error:.2e}", flush=True)
    save(folder, model, network, pca.arrays(), tr["k"], tr["z"], tr["species"], run,
         overwrite_default=arguments.overwrite_default)
    np.save(DATA / model / "emulator_history.npy", np.array([h[1:] for h in history]))
    print(f"saved to {folder / model}", flush=True)


def _train_growth(arguments):
    overrides = {key: value for key, value in (("model", arguments.model), ("max_steps", arguments.steps))
                 if value is not None}
    config = load_config(arguments.config, GrowthConfig, **overrides)
    folder = destination(arguments.set, arguments.overwrite_default) / "growth"
    start_from = None
    if arguments.resume:
        source = folder if (folder / config.model).exists() else resolve("default/growth")
        start_from = load_growth(config.model, source)[0]
        print(f"continuing from {source / config.model}", flush=True)
    print(f"{config.model}: a_initial {config.a_initial:g}, {config.depth} x {config.width} network, "
          f"{config.n_collocation} collocation points", flush=True)
    start = time.perf_counter()
    network, history = train_growth(config, start_from)
    print(f"training: {time.perf_counter() - start:.0f} s, {len(history)} steps, final loss {history[-1]:.2e}",
          flush=True)
    save_growth(network, config, folder, overwrite_default=arguments.overwrite_default)
    DATA.mkdir(exist_ok=True)
    np.save(DATA / f"growth_history_{config.model}.npy", np.array(history))
    print(f"saved to {folder / config.model}", flush=True)


def _describe(arguments):
    print(json.dumps(describe(arguments.name), indent=2))


def parser():
    top = argparse.ArgumentParser(prog="boltzemu-emulator", description=__doc__.splitlines()[0])
    kinds = top.add_subparsers(dest="kind", required=True)

    transfer = kinds.add_parser("transfer", help="boltzemu's emulators of CLASS's transfer function")
    transfer_actions = transfer.add_subparsers(dest="action", required=True)
    generate = transfer_actions.add_parser("generate", help="CLASS training, validation and test sets of a model")
    transfer_train = transfer_actions.add_parser("train", help="train the transfer emulator of a model")
    growth = kinds.add_parser("growth", help="boltzemu's growth networks")
    growth_actions = growth.add_subparsers(dest="action", required=True)
    growth_train = growth_actions.add_parser("train", help="train the growth network of a model (no data needed)")

    for command in (generate, transfer_train, growth_train):
        command.add_argument("--config", help="TOML file overriding emulator/core/config.py")
        command.add_argument("--model", choices=MODELS)
    for command in (transfer_train, growth_train):
        command.add_argument("--set", required=True, help="the set to write to (a name or a path)")
        command.add_argument("--overwrite-default", action="store_true",
                             help="allow writing into the shipped default set (replaces the published networks)")
    transfer_train.add_argument("--batch-size", type=int,
                                help="cosmologies per Adam step (default: all); L-BFGS uses all")
    transfer_train.add_argument("--patience", type=int,
                                help="validation checks without improvement before a stage stops")
    growth_train.add_argument("--steps", type=int, help="L-BFGS iterations (default: config)")
    growth_train.add_argument("--resume", action="store_true",
                              help="continue from the set's network of the model (or the default set's)")
    generate.set_defaults(run=_generate)
    transfer_train.set_defaults(run=_train_transfer)
    growth_train.set_defaults(run=_train_growth)

    describe_command = kinds.add_parser("describe", help="what a set or an emulator covers")
    describe_command.add_argument("name", help="a name or a path")
    describe_command.set_defaults(run=_describe)
    return top


def main(argv=None):
    arguments = parser().parse_args(argv)
    arguments.run(arguments)


if __name__ == "__main__":
    main()
