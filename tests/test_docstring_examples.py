"""The examples in the docstrings, run: the API reference shows them, so they must give what they print."""

import doctest
import importlib

import pytest

MODULES = [
    "boltzemu.cosmology",
    "boltzemu.jaxccl.names",
    "boltzemu.jaxccl.distances",
    "boltzemu.jaxccl.pk2d",
    "boltzemu.jaxccl.halos.pk",
    "boltzemu.emulator.api",
    "boltzemu.pyccl_bridge",
]


@pytest.mark.slow
@pytest.mark.parametrize("name", MODULES)
def test_examples_give_what_they_print(name):
    if name == "boltzemu.pyccl_bridge":
        pytest.importorskip("pyccl")
    module = importlib.import_module(name)
    finder = doctest.DocTestFinder()
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    tests = [t for t in finder.find(module) if t.examples]
    assert tests, f"{name} has no examples"
    for test in tests:
        runner.run(test)
    results = runner.summarize(verbose=False)
    assert results.failed == 0, f"{results.failed} of {results.attempted} examples failed in {name}"
