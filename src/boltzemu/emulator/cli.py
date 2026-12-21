"""The boltzemu-emulator command: generate training data, train boltzemu's emulators, describe emulators.

    boltzemu-emulator transfer generate --model nu                   # CLASS sets (needs the class extra)
    boltzemu-emulator transfer train --model nu --set wide-box       # the transfer emulator of a model
    boltzemu-emulator growth train --model nu --set wide-box         # the growth network of a model
    boltzemu-emulator correction generate --name normal              # pairs of CLASS runs of a correction
    boltzemu-emulator correction train --name normal --set wide-box  # a correction (hierarchies, N_eff)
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
from rich.console import Console
from rich.table import Table

from boltzemu.emulator.api import describe
from boltzemu.emulator.core.config import EmulatorRun, GrowthConfig, load_config
from boltzemu.emulator.core.paths import DATA
from boltzemu.emulator.core.pca import choose_components
from boltzemu.emulator.core.registry import destination, resolve
from boltzemu.emulator.growth.network import load_growth, save_growth, train_growth
from boltzemu.emulator.transfer import data
from boltzemu.emulator.transfer.data import generate
from boltzemu.emulator.transfer.network import box, predict, save, train
from boltzemu.log import get

logger = get(__name__)

MODELS = ("lcdm", "nu", "nu_w", "nu_w0wa")
CORRECTIONS = ("normal", "inverted", "single", "n_eff", "n_eff_nu")


def _generate(arguments):
    warnings.filterwarnings("ignore")
    overrides = {"class_data.model": arguments.model} if arguments.model else {}
    config = load_config(arguments.config, EmulatorRun, **overrides).class_data
    for name, n in zip(("train", "validation", "test"), config.sizes):
        start = time.perf_counter()
        path = generate(config, name)
        logger.info("%s %s: %d CLASS runs in %.0f s -> %s", config.model, name, n, time.perf_counter() - start, path)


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
    logger.info("%s: PCA %d components, validation compression error %.2g %% (explained variance %.5f %%)", model,
                len(pca.scale), 100 * error, 100 * pca.explained.sum())
    start = time.perf_counter()
    coefficients = pca.encode(tr["y"])
    del tr["y"]
    network, history = train(model, tr["params"], coefficients, pca.arrays(), va["params"], va["y"], config)
    logger.info("Adam batch size: %d of %d cosmologies", config.batch_size or len(tr["params"]), len(tr["params"]))
    logger.info("training: %.0f s", time.perf_counter() - start)
    names, ranges = box(model)
    error = np.max(np.abs(np.asarray(predict({"parameters": names, "ranges": ranges}, network, pca.arrays(),
                                             va["params"])) - va["y"]))
    logger.info("validation: max |error| in T over all (k, z) %.2g %%", 100 * error)
    save(folder, model, network, pca.arrays(), tr["k"], tr["z"], tr["species"], run,
         overwrite_default=arguments.overwrite_default)
    np.save(DATA / model / "emulator_history.npy", np.array([h[1:] for h in history]))
    logger.info("saved to %s", folder / model)


def _train_growth(arguments):
    overrides = {key: value for key, value in (("model", arguments.model), ("max_steps", arguments.steps))
                 if value is not None}
    config = load_config(arguments.config, GrowthConfig, **overrides)
    folder = destination(arguments.set, arguments.overwrite_default) / "growth"
    start_from = None
    if arguments.resume:
        source = folder if (folder / config.model).exists() else resolve("default/growth")
        start_from = load_growth(config.model, source)[0]
        logger.info("continuing from %s", source / config.model)
    logger.info("%s: a_initial %g, %d x %d network, %d collocation points", config.model, config.a_initial,
                config.depth, config.width, config.n_collocation)
    start = time.perf_counter()
    network, history = train_growth(config, start_from)
    logger.info("training: %.0f s, %d steps, final loss %.2e", time.perf_counter() - start, len(history), history[-1])
    save_growth(network, config, folder, overwrite_default=arguments.overwrite_default)
    DATA.mkdir(exist_ok=True)
    np.save(DATA / f"growth_history_{config.model}.npy", np.array(history))
    logger.info("saved to %s", folder / config.model)


def _generate_correction(arguments):
    from boltzemu.emulator.transfer import corrections  # noqa: PLC0415 (imports the CLASS machinery)

    start = time.perf_counter()
    path = corrections.generate(arguments.name)
    logger.info("%s: %.0f s -> %s", arguments.name, time.perf_counter() - start, path)


def _train_correction(arguments):
    from boltzemu.emulator.transfer import corrections  # noqa: PLC0415

    folder = destination(arguments.set, arguments.overwrite_default) / "corrections"
    network, arrays, description = corrections.train(arguments.name)
    corrections.save(folder, network, arrays, description, overwrite_default=arguments.overwrite_default)
    logger.info("saved to %s", folder / arguments.name)


def _describe(arguments):
    summary = describe(arguments.name)
    if arguments.json:
        print(json.dumps(summary, indent=2))
        return
    table = Table(title=f"emulators at {arguments.name}", title_justify="left")
    for column in ("emulator", "kind", "training box", "created"):
        table.add_column(column)
    for key, info in summary.items():
        box_lines = "\n".join(f"{p} [{lo:g}, {hi:g}]" for p, (lo, hi) in (info["ranges"] or {}).items())
        created = (info.get("provenance") or {}).get("created") or "unknown (see --json)"
        table.add_row(key, info["kind"], box_lines, created)
    Console().print(table)                     # the command's output: stdout, unlike the log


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

    correction = kinds.add_parser("correction", help="corrections of the transfer emulators: hierarchies, N_eff")
    correction_actions = correction.add_subparsers(dest="action", required=True)
    for action, run in (("generate", _generate_correction), ("train", _train_correction)):
        command = correction_actions.add_parser(action, help=f"{action} a correction")
        command.add_argument("--name", required=True, choices=CORRECTIONS)
        if action == "train":
            command.add_argument("--set", required=True, help="the set to write to (a name or a path)")
            command.add_argument("--overwrite-default", action="store_true",
                                 help="allow writing into the shipped default set")
        command.set_defaults(run=run)

    describe_command = kinds.add_parser("describe", help="what a set or an emulator covers")
    describe_command.add_argument("name", help="a name or a path")
    describe_command.add_argument("--json", action="store_true", help="print the descriptions as JSON")
    describe_command.set_defaults(run=_describe)
    return top


def main(argv=None):
    arguments = parser().parse_args(argv)
    arguments.run(arguments)


if __name__ == "__main__":
    main()
