"""Run CCL's own tests and benchmarks with boltzemu in pyccl's place, and summarise the results per file.

    uv run python scripts/ccl_suite.py                 # both, into data/ccl_suite/
    uv run python scripts/ccl_suite.py --only tests    # CCL's unit tests only (they ship with pyccl)
    uv run python scripts/ccl_suite.py --check scripts/ccl_suite_baseline.json   # fail if fewer pass than recorded

CCL's unit tests are copied from the installed pyccl; its benchmarks, which compare CCL with independent codes, are
fetched from CCL's repository at the installed version (git, a sparse clone of `benchmarks/`). In both, `import
pyccl` gives `boltzemu.jaxccl`, and the files run unchanged except for these adaptations:

- CCL's `conftest.py`, which decorates CCL's internal classes, keeps only its command-line option;
- the benchmarks that run CCL's Boltzmann codes (CLASS, CAMB) run boltzemu's CLASS emulator in their place
  (`EMULATED`), which checks the emulator against those codes' results;
- `test_bcm.py` takes `transfer_function="eisenstein_hu"`: it tests a ratio of spectra, independent of it, and the
  emulator refuses its `Omega_g=0`;
- `test_ia_profile.py` calls boltzemu's `_satellite_fourier` in place of CCL's private `_usat_fourier`.

Writes `report_tests.xml` and `report_benchmarks.xml` (JUnit) and `summary.json`: for each file, the tests passed,
failed and in error, with the first line of each distinct failure.
"""

import argparse
import collections
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPOSITORY = "https://github.com/LSSTDESC/CCL.git"
EMULATED = (
    "test_power_nu.py",
    "test_power_mg.py",
    "test_sz.py",
    "test_timing.py",
    "test_correlation_3drsd.py",
    "test_correlation_MG.py",
    "test_camb_class_consistent.py",
    "test_ptpk_lpt.py",
    "test_cosmicemu.py",
)

SHIM = '''"""Runs CCL's tests with boltzemu in pyccl's place: `pyccl` and its submodules resolve to boltzemu's."""
import sys
import types
import warnings

import jax

jax.config.update("jax_enable_x64", True)
warnings.filterwarnings("ignore")

from boltzemu import jaxccl  # noqa: E402
from boltzemu import modified_gravity  # noqa: E402
from boltzemu.jaxccl import compat, methods, names  # noqa: E402

sys.modules["pyccl"] = jaxccl
for sub in ("halos", "nl_pt", "baryons", "cells", "correlations", "covariances", "pk2d", "power"):
    if hasattr(jaxccl, sub):
        sys.modules[f"pyccl.{sub}"] = getattr(jaxccl, sub)
sys.modules["pyccl.modified_gravity"] = modified_gravity
sys.modules["pyccl.errors"] = compat
sys.modules["pyccl.cosmology"] = sys.modules["boltzemu.cosmology"]
pyutils = types.ModuleType("pyccl.pyutils")
pyutils.get_pk_spline_a, pyutils.get_pk_spline_lk = names.get_pk_spline_a, names.get_pk_spline_lk
sys.modules["pyccl.pyutils"] = pyutils
boltzmann = types.ModuleType("pyccl.boltzmann")
boltzmann.get_isitgr_pk_lin = methods.get_isitgr_pk_lin
sys.modules["pyccl.boltzmann"] = boltzmann
'''

OPTION_ONLY = """def pytest_addoption(parser):
    parser.addoption("--use-cache", action="store_true", help="CCL's option (no effect).")
"""


def pyccl_folder_and_version():
    found = subprocess.run(
        [sys.executable, "-c", "import pyccl, os; print(os.path.dirname(pyccl.__file__)); print(pyccl.__version__)"],
        capture_output=True,
        text=True,
        check=True,
    )
    folder, version = found.stdout.split()
    return Path(folder), version


def prepare_tests(work, folder):
    root = work / "tests"
    shutil.rmtree(root, ignore_errors=True)
    shutil.copytree(folder / "tests", root / "ccl_tests")
    (root / "ccl_tests" / "conftest.py").write_text(OPTION_ONLY)
    (root / "conftest.py").write_text(SHIM)
    return root, "ccl_tests"


def prepare_benchmarks(work, version):
    clone = work / "ccl_repository"
    if not (clone / "benchmarks").exists():
        shutil.rmtree(clone, ignore_errors=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--depth",
                "1",
                "--branch",
                f"v{version}",
                "--filter=blob:none",
                "--sparse",
                REPOSITORY,
                str(clone),
            ],
            check=True,
        )
        subprocess.run(["git", "sparse-checkout", "set", "benchmarks"], cwd=clone, check=True)
    root = work / "benchmarks"
    shutil.rmtree(root, ignore_errors=True)
    shutil.copytree(clone / "benchmarks", root / "benchmarks", ignore=shutil.ignore_patterns("*.c", "*.h"))
    (root / "benchmarks" / "conftest.py").write_text(OPTION_ONLY)
    (root / "conftest.py").write_text(SHIM)
    for name in EMULATED:
        path = root / "benchmarks" / name
        text = path.read_text()
        for code in ("boltzmann_class", "boltzmann_camb"):
            text = text.replace(f"'{code}'", "'emulator'").replace(f'"{code}"', '"emulator"')
        path.write_text(text)
    path = root / "benchmarks" / "test_bcm.py"
    fit = "        w0=-1,\n        wa=0,\n        transfer_function='eisenstein_hu')"
    path.write_text(path.read_text().replace("        w0=-1,\n        wa=0)", fit))
    path = root / "benchmarks" / "test_ia_profile.py"
    path.write_text(path.read_text().replace("._usat_fourier(", "._satellite_fourier("))
    return root, "benchmarks"


def run(root, target, report, workers):
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        f"--rootdir={root}",
        target,
        "-o",
        "addopts=",
        f"--junitxml={report}",
    ]
    if workers > 1:
        command[3:3] = ["-n", str(workers)]
    subprocess.run(command, cwd=root, check=False)


def summary(report):
    files = collections.defaultdict(
        lambda: {"passed": 0, "failed": 0, "error": 0, "skipped": 0, "reasons": collections.Counter()}
    )
    for case in ET.parse(report).getroot().iter("testcase"):
        entry = files[case.get("classname", "").split(".")[-1] or "collection"]
        outcome = "passed"
        for tag, name in (("failure", "failed"), ("error", "error"), ("skipped", "skipped")):
            node = case.find(tag)
            if node is not None:
                outcome = name
                if name != "skipped":
                    lines = (node.get("message") or "").strip().splitlines()
                    entry["reasons"][lines[0][:160] if lines else ""] += 1
        entry[outcome] += 1
    return {
        name: {**{k: v for k, v in entry.items() if k != "reasons"}, "reasons": entry["reasons"].most_common(5)}
        for name, entry in sorted(files.items())
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", default="data/ccl_suite", help="where to copy, fetch and report")
    parser.add_argument("--only", choices=("tests", "benchmarks"))
    parser.add_argument("--workers", type=int, default=8, help="pytest-xdist workers")
    parser.add_argument("--write-baseline", metavar="FILE", help="record the tests passed per file, for --check")
    parser.add_argument("--check", metavar="FILE", help="fail if a file passes fewer tests than this baseline records")
    arguments = parser.parse_args()
    work = Path(arguments.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    folder, version = pyccl_folder_and_version()
    previous = work / "summary.json"
    results = json.loads(previous.read_text()) if arguments.only and previous.exists() else {}
    results["pyccl"] = version  # with --only, the other part's results are kept
    for kind in ("tests", "benchmarks"):
        if arguments.only not in (None, kind):
            continue
        root, target = prepare_tests(work, folder) if kind == "tests" else prepare_benchmarks(work, version)
        report = work / f"report_{kind}.xml"
        run(root, target, report, arguments.workers)
        results[kind] = summary(report)
        totals = collections.Counter()
        for entry in results[kind].values():
            totals.update({k: entry[k] for k in ("passed", "failed", "error", "skipped")})
        print(f"CCL {version} {kind}: " + ", ".join(f"{totals[k]} {k}" for k in ("passed", "failed", "error")))
    (work / "summary.json").write_text(json.dumps(results, indent=1))
    if arguments.write_baseline:
        Path(arguments.write_baseline).write_text(json.dumps(baseline(results), indent=1, sort_keys=True) + "\n")
    if arguments.check:
        sys.exit(check(results, json.loads(Path(arguments.check).read_text())))


def baseline(results):
    """The tests passed in each file of each kind, and the pyccl version they were counted with."""
    kinds = ("tests", "benchmarks")
    counts = {kind: {name: entry["passed"] for name, entry in results[kind].items()} for kind in kinds}
    return {"pyccl": results["pyccl"], **counts}


def check(results, recorded):
    """0 if every file passes at least as many tests as the baseline records; files that are new are reported."""
    status = 0
    for kind in ("tests", "benchmarks"):
        now = {name: entry["passed"] for name, entry in results.get(kind, {}).items()}
        for name, passed in sorted(recorded.get(kind, {}).items()):
            if now.get(name, 0) < passed:
                print(f"FEWER {kind}/{name}: {now.get(name, 0)} passed, {passed} recorded (pyccl {recorded['pyccl']})")
                status = 1
        for name in sorted(set(now) - set(recorded.get(kind, {}))):
            print(f"NEW {kind}/{name}: {now[name]} passed (not in the baseline)")
    verdict = "fewer pass" if status else "as many or more pass"
    print(f"pyccl {results['pyccl']} against the baseline of pyccl {recorded['pyccl']}: {verdict}")
    return status


if __name__ == "__main__":
    main()
