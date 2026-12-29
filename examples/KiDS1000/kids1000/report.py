"""What a run tells its user: the log, the progress of the chains, and the table of the results.

The messages go through boltzemu's own log (`boltzemu.log`), so they look the same and `BOLTZEMU_LOG_LEVEL` sets their
level too.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from threading import Lock
from typing import Self

import jax
import numpy as np
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS
from numpyro.infer.hmc import HMCState
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.table import Table

from boltzemu import log

logger = log.get("kids1000")
# for the file of the log alone: what the terminal shows in another form, as a bar or a table
file_logger = log.get("kids1000.file")
file_logger.propagate = False

# a parameter has converged below this Gelman-Rubin statistic
R_HAT_TARGET = 1.01
# the number of messages about each phase of the chains, where there is no progress bar
N_MESSAGES = 10


@contextmanager
def log_file(path: Path) -> Iterator[None]:
    """Write the messages of a run to a file too, as plain text."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, mode="w")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    for each in (logger, file_logger):
        each.addHandler(handler)
    try:
        yield
    finally:
        for each in (logger, file_logger):
            each.removeHandler(handler)
        handler.close()


def duration(seconds: float) -> str:
    """A time for people: "42 s", "3 min 05 s" or "1 h 12 min"."""
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"


class ChainProgress:
    """The progress of the chains, all together: the warm-up, then the sampling.

    A live bar for each phase in a terminal; the log has a message about every tenth of a phase. Use it as a context
    manager around the run of a `ReportingNUTS`.

    Attributes:
        totals: The steps of each phase, over all the chains.
        done: Those already made.
        evaluations: Likelihood evaluations of each phase, each with its gradient.
        divergences: Divergent trajectories of each phase.
    """

    def __init__(self, num_warmup: int, num_samples: int, num_chains: int, live: bool = True) -> None:
        """Prepare the counts; `live=False` leaves the bars out."""
        self.num_warmup = num_warmup
        self.totals = {"warm-up": num_warmup * num_chains, "sampling": num_samples * num_chains}
        self.done = dict.fromkeys(self.totals, 0)
        self.evaluations = dict.fromkeys(self.totals, 0)
        self.divergences = dict.fromkeys(self.totals, 0)
        self._lock = Lock()  # parallel chains report from their own threads
        self._bar = None
        if live and log.console.is_terminal and logger.isEnabledFor(logging.INFO):
            self._bar = Progress(
                TextColumn("[bold blue]{task.description:<9}"),
                BarColumn(bar_width=None),
                MofNCompleteColumn(),
                TextColumn("[dim]{task.fields[note]}"),
                TimeElapsedColumn(),
                TextColumn("left"),
                TimeRemainingColumn(),
                console=log.console,
                expand=True,
            )
            self._tasks = {
                phase: self._bar.add_task(phase, total=total, start=False, note="")
                for phase, total in self.totals.items()
            }

    def __enter__(self) -> Self:
        """Show the bars."""
        if self._bar is not None:
            self._bar.start()
            self._bar.start_task(self._tasks["warm-up"])
        return self

    def __exit__(self, *error: object) -> None:
        """Wait for the last reports, and leave the bars as they are."""
        jax.effects_barrier()
        if self._bar is not None:
            self._bar.stop()

    def update(self, iteration: np.ndarray, num_steps: np.ndarray, diverging: np.ndarray) -> None:
        """Count one step of a chain, or of several run together; `iteration` starts at one."""
        with self._lock:
            for i, steps, diverged in zip(*map(np.atleast_1d, (iteration, num_steps, diverging))):
                phase = "warm-up" if i <= self.num_warmup else "sampling"
                self.done[phase] += 1
                self.evaluations[phase] += int(steps)
                self.divergences[phase] += int(diverged)
                self._show(phase)

    def _show(self, phase: str) -> None:
        """Move the bar of a phase, and log every tenth of it."""
        done, total = self.done[phase], self.totals[phase]
        note = f"{self.evaluations[phase] / done:.1f} evaluations per step, {self.divergences[phase]} divergences"
        if self._bar is not None:
            self._bar.start_task(self._tasks[phase])
            self._bar.update(self._tasks[phase], completed=done, note=note)
        if done * N_MESSAGES // total > (done - 1) * N_MESSAGES // total:
            destination = logger if self._bar is None else file_logger
            destination.info("%s: %d/%d steps, %s", phase, done, total, note)


class ReportingNUTS(NUTS):
    """NUTS that tells a `ChainProgress` about each step. The samples are those of NUTS."""

    def __init__(self, *arguments: object, progress: ChainProgress, **options: object) -> None:
        """The arguments of NUTS, and the progress to update."""
        super().__init__(*arguments, **options)
        self._progress = progress

    def sample(self, state: HMCState, model_args: tuple, model_kwargs: dict) -> HMCState:
        """One step of NUTS, reported."""
        state = super().sample(state, model_args, model_kwargs)
        jax.debug.callback(self._progress.update, state.i, state.num_steps, state.diverging)
        return state


def results_table(samples: dict[str, np.ndarray], statistics: dict[str, dict[str, float]]) -> Table:
    """The mean, the 68% interval and the convergence of each parameter, those that have not converged in red.

    `n_eff` is the number of independent samples the chains are worth.
    """
    table = Table(title="KiDS-1000 posterior", title_style="bold", header_style="bold blue")
    table.add_column("parameter")
    for name in ("mean", "sd", "16%", "84%", "n_eff", "R-hat"):
        table.add_column(name, justify="right")
    for name, values in statistics.items():
        low, high = np.percentile(samples[name], [16, 84])
        table.add_row(
            name,
            *(f"{x:.4f}" for x in (values["mean"], values["std"], low, high)),
            f"{values['n_eff']:.0f}",
            f"{values['r_hat']:.3f}",
            style=None if values["r_hat"] < R_HAT_TARGET else "red",
        )
    return table


def show_results(mcmc: MCMC) -> None:
    """Print the table of the results, and warn about what may be wrong with the chains."""
    by_chain = {name: np.asarray(values) for name, values in mcmc.get_samples(group_by_chain=True).items()}
    samples = {name: values for name, values in by_chain.items() if values.ndim == 2}  # one number per sample
    statistics = summary(samples)
    table = results_table(samples, statistics)
    Console().print(table)  # the result of the command: stdout, unlike the log
    plain = Console(width=100, color_system=None, file=StringIO())
    plain.print(table)
    file_logger.info("results\n%s", plain.file.getvalue())

    divergences = int(np.sum(mcmc.get_extra_fields()["diverging"]))
    if divergences:
        logger.warning("%d divergent trajectories: raise target_accept, or look at the posterior there", divergences)
    worst = max(statistics, key=lambda name: statistics[name]["r_hat"])
    r_hat = statistics[worst]["r_hat"]
    if r_hat < R_HAT_TARGET:
        logger.info("the chains have converged: R-hat is at most %.3f (%s)", r_hat, worst)
    else:
        logger.warning("R-hat reaches %.3f (%s), above %s: run longer chains", r_hat, worst, R_HAT_TARGET)
