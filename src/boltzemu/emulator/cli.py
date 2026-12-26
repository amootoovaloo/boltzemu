"""The boltzemu-emulator command: build emulator sets, and describe them.

    boltzemu-emulator set build --config my-set.toml       # a whole set: CLASS runs, training, final check
    boltzemu-emulator set status --config my-set.toml      # what is built and what is left
    boltzemu-emulator describe default                     # what a set (or an emulator) covers

A set is configured by one TOML file (emulator/core/setconfig.py; the shipped set's is emulator/configs/default.toml)
and built as a whole (emulator/build.py); --folder says where it goes (default: under BOLTZEMU_EMULATORS or the
package's sets, by its name). The shipped default set is refused unless --overwrite-default. Building needs classy
(the class extra).
"""

import argparse
import json
import warnings

from rich.console import Console
from rich.table import Table

from boltzemu.emulator.api import describe
from boltzemu.log import get

logger = get(__name__)


def _describe(arguments):
    summary = describe(arguments.name)
    if arguments.json:
        print(json.dumps(summary, indent=2))
        return
    table = Table(title=f"emulators at {arguments.name}", title_justify="left")
    for column in ("emulator", "kind", "training box", "test error", "created"):
        table.add_column(column)
    for key, info in summary.items():
        box_lines = "\n".join(f"{p} [{lo:g}, {hi:g}]" for p, (lo, hi) in (info["ranges"] or {}).items())
        created = (info.get("provenance") or {}).get("created") or "unknown (see --json)"
        error = info.get("test_max_error")
        table.add_row(key, info["kind"], box_lines, "" if error is None else f"{100 * error:.3g} %", created)
    Console().print(table)                     # the command's output: stdout, unlike the log


def _build_set(arguments):
    from boltzemu.emulator import build  # noqa: PLC0415 (imports the CLASS machinery)
    from boltzemu.emulator.core.setconfig import load_set_config  # noqa: PLC0415

    warnings.filterwarnings("ignore")
    config = load_set_config(arguments.config)
    folder = build.build(config, arguments.folder, overwrite_default=arguments.overwrite_default)
    logger.info("set %s built in %s", config.name, folder)


def _status_set(arguments):
    from boltzemu.emulator import build  # noqa: PLC0415
    from boltzemu.emulator.core.setconfig import load_set_config  # noqa: PLC0415

    config = load_set_config(arguments.config)
    table = Table(title=f"emulator set {config.name}", title_justify="left")
    table.add_column("component")
    table.add_column("state")
    for component, state in build.status(config, arguments.folder).items():
        table.add_row(component, state)
    Console().print(table)


def parser():
    top = argparse.ArgumentParser(prog="boltzemu-emulator", description=__doc__.splitlines()[0])
    kinds = top.add_subparsers(dest="kind", required=True)

    emulator_set = kinds.add_parser("set", help="emulator sets, configured, built and used as a whole")
    set_actions = emulator_set.add_subparsers(dest="action", required=True)
    for action, run, text in (("build", _build_set, "build a set: CLASS runs, training, final check (resumes)"),
                              ("status", _status_set, "what is built and what is left")):
        command = set_actions.add_parser(action, help=text)
        command.add_argument("--config", help="the set's TOML file (default: the shipped default set's)")
        command.add_argument("--folder", help="where the set goes (default: the registry's place for its name)")
        if action == "build":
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
