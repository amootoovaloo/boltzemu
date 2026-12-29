"""The command: `python -m kids1000 [--config my-config.toml]` samples the posterior and saves the chains."""

import argparse
from pathlib import Path
from time import perf_counter

import numpyro

from kids1000.config import DEFAULT_CONFIG, load_config


def parse(arguments: list[str] | None = None) -> argparse.Namespace:
    """The options of the command line."""
    parser = argparse.ArgumentParser(prog="python -m kids1000", description="Sample the KiDS-1000 posterior.")
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG, help="the settings (default: configs/kids1000.toml)"
    )
    parser.add_argument("--overwrite", action="store_true", help="replace the chains of an earlier run")
    parser.add_argument("--no-progress", action="store_true", help="log the progress instead of showing bars")
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> None:
    """Read the settings, run the chains, save them and show the results.

    The log goes to the terminal and to a file next to the chains, of the same name and ending in .log.
    """
    begin = perf_counter()
    options = parse(arguments)
    config = load_config(options.config)
    output = config.sampler.output
    if output.exists() and not options.overwrite:
        raise SystemExit(f"{output} exists: change `output` in the settings, or pass --overwrite")
    if config.sampler.chain_method == "parallel":
        numpyro.set_host_device_count(config.sampler.num_chains)
    # importing boltzemu starts JAX, which reads the number of devices then: these imports cannot be at the top
    from kids1000 import report, sample  # noqa: PLC0415

    log_path = output.with_suffix(".log")
    with report.log_file(log_path):
        report.logger.info("settings: %s", options.config)
        mcmc = sample.run(config, progress_bar=not options.no_progress)
        sample.save(mcmc, config)
        report.logger.info("chains saved to %s", output)
        report.show_results(mcmc)
        report.logger.info("done in %s; this log is in %s", report.duration(perf_counter() - begin), log_path)


if __name__ == "__main__":
    main()
