"""CLASS runs, the reference: training data, tests and notebooks (optional dependency: classy).

CLASS is run with the same universe as boltzemu's background (background.py): curvature Omega_k, T_CMB,
N_eff neutrino species of which n_massive are massive (of equal masses or under a hierarchy, with temperature
(4/11)^(1/3) (N_eff / 3)^(1/4) T_CMB each), and dark energy with w(a) = w0 + wa (1 - a). The
amplitude is irrelevant here (Cosmology normalises P(k, z) itself), so A_s is fixed.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial

import numpy as np

from boltzemu.background import massless_species
from boltzemu.constants import CLASS, PHYSICS
from boltzemu.log import get, progress
from boltzemu.neutrinos import nu_masses

logger = get(__name__)


def settings(
    omega_cdm,
    omega_b,
    h,
    n_s,
    A_s=CLASS.a_s,
    m_nu=0.0,
    n_massive=0,
    w0=-1.0,
    wa=0.0,
    N_eff=PHYSICS.n_eff,
    T_cmb=PHYSICS.t_cmb,
    Omega_k=0.0,
    mass_split="equal",
    masses=None,
    T_ncdm=None,
):
    """The CLASS input dictionary for these parameters. T_ncdm: the massive species' temperature in units of T_cmb
    (default 0.71637, PHYSICS.neutrino_temperature_ratio); the massless species make up N_eff, as in CCL."""
    t_ncdm = PHYSICS.neutrino_temperature_ratio if T_ncdm is None else float(T_ncdm)
    relativistic = float(massless_species(N_eff, n_massive, t_ncdm))
    if relativistic < -1e-12:
        raise ValueError(f"N_eff = {N_eff} is below what {n_massive} massive species at T_ncdm = {t_ncdm} carry")
    n_ur = relativistic if abs(relativistic) > 1e-10 else 0.0  # exactly none when the massive carry N_eff
    s = {
        "output": "mPk",
        "omega_cdm": omega_cdm,
        "omega_b": omega_b,
        "h": h,
        "n_s": n_s,
        "A_s": A_s,
        "T_cmb": T_cmb,
        "N_ur": n_ur,
        "N_ncdm": n_massive,
        "P_k_max_1/Mpc": CLASS.k_max,
        "z_max_pk": CLASS.z_max,
    }
    if n_massive:
        if masses is None:
            equal = mass_split in ("equal", "single")
            masses = [m_nu / n_massive] * n_massive if equal else nu_masses(m_nu=m_nu, mass_split=mass_split)
        s["m_ncdm"] = ",".join(repr(float(m)) for m in masses)
        s["T_ncdm"] = ",".join([repr(t_ncdm)] * n_massive)
    if Omega_k != 0:
        s["Omega_k"] = Omega_k
    if (w0, wa) != (-1.0, 0.0):
        s.update({"Omega_Lambda": 0.0, "w0_fld": w0, "wa_fld": wa})
    return s


@lru_cache(maxsize=16)
def run(omega_cdm, omega_b, h, n_s, A_s=CLASS.a_s, m_nu=0.0, n_massive=0, w0=-1.0, wa=0.0, **extensions):
    """A computed CLASS run; the arguments are those of settings."""
    from classy import Class  # noqa: PLC0415 (optional dependency)

    c = Class()
    c.set(settings(omega_cdm, omega_b, h, n_s, A_s, m_nu, n_massive, w0, wa, **extensions))
    c.compute()
    return c


def for_cosmology(cosmo, A_s=CLASS.a_s):
    return run(
        float(cosmo.omega_cdm),
        float(cosmo.omega_b),
        float(cosmo.h),
        float(cosmo.n_s),
        A_s,
        float(cosmo.m_nu),
        cosmo.n_massive_nu,
        float(cosmo.w0),
        float(cosmo.wa),
        N_eff=float(cosmo.Neff),
        T_cmb=float(cosmo.T_CMB),
        Omega_k=float(cosmo.Omega_k),
        mass_split=cosmo.mass_split,
        masses=None if cosmo.masses is None else tuple(float(m) for m in np.asarray(cosmo.masses)),
        T_ncdm=float(cosmo.T_ncdm),
    )


def linear_power(c, k, z, cb=False):
    """Linear P(k, z) in Mpc^3 from a computed CLASS run c, for k in 1/Mpc (a number or an array) and one
    redshift: of cold dark matter and baryons if cb (only with massive neutrinos), otherwise of all matter."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    # "accurate": CLASS evaluates every k itself, as its per-point functions did (no interpolation)
    return np.asarray(c.get_pk_all(k, float(z), pk_output="linear", cdmbar=cb, interpolation="accurate"))


def nonlinear_power(c, k, z, cb=False):
    """As linear_power, for the nonlinear P(k, z) of a CLASS run computed with "non linear" set."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    return np.asarray(c.get_pk_all(k, float(z), pk_output="non_linear", cdmbar=cb, interpolation="accurate"))


def linear_power_set(samples, k, z, workers=None):
    """CLASS's linear P(k, z) of all matter for many cosmologies, run in parallel processes (workers: how many;
    default, one per core). samples: {name: (n,) array} with omega_cdm, omega_b, h, n_s and A_s, and optionally
    m_nu with n_massive, w0, wa, N_eff, T_cmb and Omega_k (the arguments of settings).
    Returns (n, n_z, n_k) in Mpc^3, k in 1/Mpc."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    z = np.atleast_1d(np.asarray(z, dtype=float))
    if k.max() > CLASS.k_max or z.max() > CLASS.z_max:
        raise ValueError(f"CLASS is run to k = {CLASS.k_max} 1/Mpc and z = {CLASS.z_max}")
    names = list(samples)
    n = len(np.atleast_1d(samples[names[0]]))
    rows = [{name: _value(np.atleast_1d(samples[name])[i]) for name in names} for i in range(n)]
    for row in rows:
        if "n_massive" in row:
            row["n_massive"] = int(row["n_massive"])
    logger.info("running CLASS for %d cosmologies (%d k x %d z each)", n, len(k), len(z))
    with ProcessPoolExecutor(max_workers=workers, initializer=_one_thread) as pool:
        runs = pool.map(partial(_linear_power_row, k=k, z=z), rows, chunksize=4)
        return np.array(list(progress(runs, "CLASS runs", total=n, logger=logger)))


def _value(value):
    """A number as a float, a name (mass_split) as a string."""
    return str(value) if isinstance(value, (str, np.str_)) else float(value)


def _linear_power_row(row, k, z):
    from classy import Class  # noqa: PLC0415 (optional dependency)

    c = Class()
    c.set(settings(**row))
    c.compute()
    table = np.array([linear_power(c, k, zi) for zi in z])
    c.struct_cleanup()
    return table


def _one_thread():
    """Worker set-up: one thread per CLASS run (the pool runs them in parallel)."""
    os.environ["OMP_NUM_THREADS"] = "1"
