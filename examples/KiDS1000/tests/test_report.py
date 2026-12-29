"""The reports of a run: they count every step, and leave the samples as they are."""

import jax
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.infer import MCMC, NUTS

from kids1000.report import ChainProgress, ReportingNUTS, duration, log_file, logger, show_results

WARMUP, SAMPLES, CHAINS = 30, 50, 2


def _model():
    """A Gaussian."""
    numpyro.sample("x", dist.Normal(1.0, 2.0))


def _run(kernel, method):
    """The chains of a kernel."""
    mcmc = MCMC(
        kernel,
        num_warmup=WARMUP,
        num_samples=SAMPLES,
        num_chains=CHAINS,
        chain_method=method,
        progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(0), extra_fields=("num_steps", "diverging"))
    return mcmc


@pytest.mark.parametrize("method", ["sequential", "vectorized"])
def test_reports_count_the_steps_and_leave_the_samples(method):
    """The samples are those of NUTS, and every step is counted in its phase."""
    with ChainProgress(WARMUP, SAMPLES, CHAINS, live=False) as progress:
        reported = _run(ReportingNUTS(_model, progress=progress), method)
    np.testing.assert_array_equal(reported.get_samples()["x"], _run(NUTS(_model), method).get_samples()["x"])
    assert progress.done == progress.totals == {"warm-up": WARMUP * CHAINS, "sampling": SAMPLES * CHAINS}
    assert progress.evaluations["sampling"] == int(reported.get_extra_fields()["num_steps"].sum())


def test_log_file_holds_the_messages_and_the_results(tmp_path, capsys):
    """The file has the messages and the table, as plain text."""
    path = tmp_path / "run" / "chain.log"
    with log_file(path):
        logger.info("a message")
        with ChainProgress(WARMUP, SAMPLES, CHAINS, live=False) as progress:
            show_results(_run(ReportingNUTS(_model, progress=progress), "sequential"))
    text = path.read_text()
    assert "INFO     a message" in text and "sampling: 100/100 steps" in text and "KiDS-1000 posterior" in text
    assert "\x1b[" not in text  # no colours
    assert "KiDS-1000 posterior" in capsys.readouterr().out


def test_durations():
    """Times are written for people."""
    assert [duration(s) for s in (41.7, 185, 4320)] == ["42 s", "3 min 05 s", "1 h 12 min"]
