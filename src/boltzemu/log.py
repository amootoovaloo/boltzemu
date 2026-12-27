"""boltzemu's messages: Python's logging module, shown with rich.

Every module logs to a child of the "boltzemu" logger (log.get(__name__)): training, data generation and the
command line at INFO, loading at DEBUG. By default boltzemu shows INFO and above through rich (coloured, with
times; in a terminal, long jobs also get a progress bar). It stays a standard logger, so an application can
take it over:

    bp.set_logging("DEBUG")          # more detail
    bp.set_logging("WARNING")        # only problems
    bp.set_logging(None)             # silent
    bp.set_logging(rich=False)       # no handler of boltzemu's: messages go to the application's logging

BOLTZEMU_LOG_LEVEL (a level name, or "off") sets the level at import.
"""

import logging
import os

from rich.console import Console
from rich.logging import RichHandler
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

ROOT = "boltzemu"
ENVIRONMENT_VARIABLE = "BOLTZEMU_LOG_LEVEL"
# plain text on stderr, also in Jupyter (whose HTML rendering would otherwise put the log into a notebook's outputs)
console = Console(stderr=True, force_jupyter=False)
if not console.is_terminal and not console.is_jupyter:
    console.width = 120  # files and pipes: wrap less than rich's default 80 columns
_handler = None


def get(name=ROOT):
    """The logger of a module (its __name__), under "boltzemu"."""
    return logging.getLogger(name if name == ROOT or name.startswith(ROOT + ".") else f"{ROOT}.{name}")


def set_logging(level="INFO", *, rich=True):
    """Show boltzemu's messages from level on (a name such as "INFO", a number, or None for none). With
    rich=False boltzemu adds no handler and its messages propagate to the application's logging set-up."""
    global _handler
    logger = get()
    if _handler is not None:
        logger.removeHandler(_handler)
        _handler = None
    if level is None or str(level).lower() in ("off", "none"):
        logger.setLevel(logging.CRITICAL + 1)
        logger.propagate = False
        return
    logger.setLevel(level.upper() if isinstance(level, str) else level)
    logger.propagate = not rich
    if rich:
        _handler = RichHandler(
            console=console, show_path=False, markup=False, log_time_format="[%H:%M:%S]", rich_tracebacks=False
        )
        logger.addHandler(_handler)


def progress(items, description, total=None, logger=None):
    """Iterate over items, showing progress: a rich bar in a terminal, otherwise a log line about every 10%
    (notebooks, files, or a level above INFO)."""
    logger = logger or get()
    total = len(items) if total is None else total
    live = _handler is not None and logger.isEnabledFor(logging.INFO) and console.is_terminal and not console.is_jupyter
    if live:
        columns = (
            TextColumn("{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TextColumn("left"),
            TimeRemainingColumn(),
        )
        with Progress(*columns, console=console, transient=False) as bar:
            task = bar.add_task(description, total=total)
            for item in items:
                yield item
                bar.advance(task)
        return
    step = max(1, -(-total // 10))  # ceil: at most ten lines
    for done, item in enumerate(items, start=1):
        yield item
        if done % step == 0 or done == total:
            logger.info("%s: %d/%d", description, done, total)


set_logging(os.environ.get(ENVIRONMENT_VARIABLE, "INFO"))
