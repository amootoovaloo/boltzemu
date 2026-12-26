"""Train an emulator of the linear matter power spectrum on a box of your own, from the command line.

The same steps as the notebook 03_train_your_own.ipynb:

    1. priors: the box the emulator should cover (PRIORS below, or --priors a TOML file)
    2. a design: Sobol points in the box, for training, validation and test sets
    3. spectra: CLASS's linear P(k, z) at each point (any other source works the same way)
    4. training: bp.emulator.train
    5. saving: emulator.save(folder)
    6. using it: bp.Cosmology(..., transfer_function=bp.emulator.load(folder)), checked against the test set

    uv run --extra class python tutorials/emulation/train_your_own.py --out my-emulators/linear_power
    uv run --extra class python tutorials/emulation/train_your_own.py --n-train 2000 --priors my_box.toml

A priors file names a range per input, the inputs being any a Cosmology supplies (bp.emulator.core.inputs):

    omega_cdm = [0.10, 0.14]
    omega_b = [0.021, 0.024]
    h = [0.62, 0.74]
    n_s = [0.94, 0.99]
    ln10_10_A_s = [2.9, 3.2]
"""

import argparse
import tomllib
from pathlib import Path

import numpy as np
from scipy.stats import qmc

import boltzemu as bp
from boltzemu.backends import class_runs
from boltzemu.emulator.core.config import EmulatorConfig
from boltzemu.log import get

logger = get("train_your_own")

PRIORS = {"omega_cdm": (0.11, 0.13), "omega_b": (0.0215, 0.0235), "h": (0.64, 0.72), "n_s": (0.94, 0.99),
          "ln10_10_A_s": (2.95, 3.15)}
K = np.logspace(-4, np.log10(50), 1000)       # 1/Mpc: to 50 (sigma8, halofit); dense enough for the BAO
Z = np.linspace(0, 3, 13)
SEEDS = {"train": 0, "validation": 1, "test": 2}


def design(priors, n, seed):
    """n scrambled Sobol points in the box: {input: (n,) array}."""
    names = list(priors)
    lower, upper = (np.array([priors[p][i] for p in names]) for i in (0, 1))
    unit = qmc.Sobol(len(names), scramble=True, seed=seed).random(n)
    return dict(zip(names, (lower + unit * (upper - lower)).T))


def class_inputs(points):
    """CLASS's parameters for the design (CLASS takes A_s; the emulator takes ln(10^10 A_s))."""
    return {"omega_cdm": points["omega_cdm"], "omega_b": points["omega_b"], "h": points["h"],
            "n_s": points["n_s"], "A_s": np.exp(points["ln10_10_A_s"]) / 1e10}


def spectra(priors, sizes, folder, workers=None):
    """The training, validation and test sets, {name: (points, P)}, computed once and kept in folder."""
    sets = {}
    for name, n in sizes.items():
        path = Path(folder) / f"class_{name}.npz"
        if path.exists() and np.load(path)["P"].shape == (n, len(Z), len(K)):        # the same sets
            stored = np.load(path)
            sets[name] = ({p: stored[p] for p in priors}, stored["P"])
            logger.info("%s set: %d spectra read from %s", name, n, path)
            continue
        points = design(priors, n, SEEDS[name])
        power = class_runs.linear_power_set(class_inputs(points), K, Z, workers)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, P=power, **points)
        sets[name] = (points, power)
    return sets


def test_errors(emulator, points, power):
    """Errors of the emulator on the test set, in per cent, (n, n_z, n_k): through Cosmology, as it is used."""
    errors = []
    for i in range(len(power)):
        cosmo = bp.Cosmology(omega_cdm=points["omega_cdm"][i], omega_b=points["omega_b"][i], h=points["h"][i],
                             n_s=points["n_s"][i], A_s=np.exp(points["ln10_10_A_s"][i]) / 1e10, transfer_function=emulator)
        errors.append(100 * (np.asarray(cosmo.linear_matter_power(K, 1 / (1 + Z))) / power[i] - 1))
    return np.array(errors)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--priors", help="a TOML file with a range per input (default: PRIORS in this script)")
    parser.add_argument("--n-train", type=int, default=512)
    parser.add_argument("--n-validation", type=int, default=128)
    parser.add_argument("--n-test", type=int, default=128)
    parser.add_argument("--out", default="my-emulators/linear_power", help="the folder the emulator is saved to")
    parser.add_argument("--data", default="my-emulators/data", help="where the CLASS spectra are kept")
    parser.add_argument("--workers", type=int, help="parallel CLASS runs (default: one per core)")
    parser.add_argument("--overwrite", action="store_true", help="replace an emulator already in --out")
    arguments = parser.parse_args(argv)

    priors = PRIORS
    if arguments.priors:
        with open(arguments.priors, "rb") as file:
            priors = {name: tuple(bounds) for name, bounds in tomllib.load(file).items()}
    logger.info("priors: %s", ", ".join(f"{p} [{lo:g}, {hi:g}]" for p, (lo, hi) in priors.items()))
    sizes = {"train": arguments.n_train, "validation": arguments.n_validation, "test": arguments.n_test}
    sets = spectra(priors, sizes, arguments.data, arguments.workers)

    emulator = bp.emulator.train("linear_power", sets["train"][0], K, sets["train"][1], Z,
                                 validation=sets["validation"], ranges=priors, config=EmulatorConfig(log_every=1000),
                                 note=f"tutorials/emulation/train_your_own.py, {arguments.n_train} CLASS spectra",
                                 physics={"Neff": 3.044, "T_CMB": 2.7255})     # the CLASS runs: no massive neutrinos
    emulator.save(arguments.out, overwrite=arguments.overwrite)
    logger.info("saved to %s", Path(arguments.out).resolve())

    errors = np.abs(test_errors(bp.emulator.load(arguments.out), *sets["test"]))
    logger.info("test set (%d cosmologies, all k and z): max |error| %.3f %%, 99th percentile %.3f %%, median %.4f %%",
                len(errors), errors.max(), np.percentile(errors, 99), np.median(errors))
    logger.info("use it: bp.Cosmology(..., A_s=..., transfer_function=bp.emulator.load(%r))", arguments.out)


if __name__ == "__main__":
    main()
