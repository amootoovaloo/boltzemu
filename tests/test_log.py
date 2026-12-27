"""boltzemu's messages: a standard logger under "boltzemu", shown with rich by default, silenced or handed to the
application on request."""

import logging
import os
import subprocess
import sys

import pytest
from rich.logging import RichHandler

import boltzemu as bp
from boltzemu import log


@pytest.fixture
def plain_logging():
    """boltzemu's messages through the root logger (where caplog listens); the default restored after."""
    bp.set_logging("INFO", rich=False)
    yield
    bp.set_logging()


def test_progress_and_modules_log_under_boltzemu(plain_logging, caplog):
    with caplog.at_level(logging.INFO, logger="boltzemu"):
        assert list(log.progress(range(25), "work")) == list(range(25))
        log.get("boltzemu.emulator.cli").info("from a module")
    lines = [r.getMessage() for r in caplog.records]
    assert "work: 25/25" in lines and len([m for m in lines if m.startswith("work")]) <= 10
    assert {r.name for r in caplog.records} == {"boltzemu", "boltzemu.emulator.cli"}


def test_levels_and_silence():
    try:
        bp.set_logging("WARNING")
        assert not log.get().isEnabledFor(logging.INFO) and log.get().isEnabledFor(logging.WARNING)
        bp.set_logging(None)
        assert not log.get().isEnabledFor(logging.CRITICAL)
    finally:
        bp.set_logging()
    assert log.get().isEnabledFor(logging.INFO)
    assert sum(isinstance(h, RichHandler) for h in log.get().handlers) == 1  # never stacked


def test_environment_variable():
    code = "import logging, boltzemu as bp; print(logging.getLogger('boltzemu').isEnabledFor(logging.CRITICAL))"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "BOLTZEMU_LOG_LEVEL": "off"},
    )
    assert result.stdout.strip() == "False"
