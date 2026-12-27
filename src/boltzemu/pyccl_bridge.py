r"""From a boltzemu `Cosmology` to pyccl: the same cosmology in CCL, or CCL running on boltzemu's $P(k, z)$.

```python
cc = bp.to_ccl(cosmo)            # (1)!
cc = bp.ccl_calculator(cosmo)    # (2)!
```

1. A `pyccl.Cosmology` with every parameter as in `cosmo`; CCL computes $P(k)$ itself.
2. A `pyccl.CosmologyCalculator` on the linear and nonlinear $P(k, z)$ of `cosmo`: CCL's observables from
   boltzemu's emulators.

pyccl is optional (the `dev` extra); it is imported only when these functions are called. CCL's CLASS
(`transfer_function="boltzmann_class"`, the default of `to_ccl` for the emulators) needs classy too, which pyccl
does not install (the `class` extra, or `pip install classy`); `ccl_calculator` needs neither.
"""

import importlib.util

import numpy as np

from boltzemu.constants import LIMBER


def _number(value):
    return None if value is None else float(np.asarray(value))


def _mass_split(cosmo):
    """CCL's mass_split for cosmo's neutrinos (both codes' default is `"normal"`)."""
    return cosmo.mass_split


def _mg(cosmo):
    mg = cosmo.mg_parametrization
    if mg is None:
        return None
    import pyccl  # noqa: PLC0415 (optional dependency)

    return pyccl.modified_gravity.MuSigmaMG(
        mu_0=_number(mg.mu_0), sigma_0=_number(mg.sigma_0), c1_mg=mg.c1_mg, c2_mg=mg.c2_mg, lambda_mg=mg.lambda_mg
    )


def ccl_parameters(cosmo):
    r"""The keyword arguments of `pyccl.Cosmology` that describe the same universe as `cosmo`.

    Every parameter is set explicitly, so that CCL's defaults, which differ from boltzemu's in places, play no part:
    the neutrino temperature `T_ncdm` is boltzemu's (0.71637 by default, where CCL's is 0.71611), and the neutrino
    masses are split as in boltzemu.

    Args:
        cosmo: A boltzemu `Cosmology` (its values must be concrete, not traced inside `jit`).

    Returns:
        A dict with `Omega_c`, `Omega_b`, `h`, `n_s`, `sigma8` or `A_s`, `m_nu`, `mass_split`, `w0`, `wa`, `Omega_k`,
        `Neff`, `T_CMB`, `T_ncdm` and `mg_parametrization`.
    """
    h = _number(cosmo.h)
    n_eff = _number(cosmo.Neff)
    return dict(
        Omega_c=_number(cosmo.omega_cdm) / h**2,
        Omega_b=_number(cosmo.omega_b) / h**2,
        h=h,
        n_s=_number(cosmo.n_s),
        sigma8=_number(cosmo.sigma8),
        A_s=_number(cosmo.A_s),
        m_nu=_number(cosmo.m_nu) if cosmo.masses is None else [float(m) for m in np.asarray(cosmo.masses)],
        mass_split=_mass_split(cosmo),
        w0=_number(cosmo.w0),
        wa=_number(cosmo.wa),
        Omega_k=_number(cosmo.Omega_k),
        Neff=n_eff,
        T_CMB=_number(cosmo.T_CMB),
        T_ncdm=_number(cosmo.T_ncdm),
        mg_parametrization=_mg(cosmo),
    )


def _named(backend, name):
    """True if a backend (a name or a callable) is the one called name."""
    return isinstance(backend, str) and backend == name


def to_ccl(cosmo, **options):
    r"""The same cosmology as a `pyccl.Cosmology`, which computes $P(k)$ itself.

    Args:
        cosmo: A boltzemu `Cosmology`.
        **options: Passed to `pyccl.Cosmology`, such as `transfer_function` and `matter_power_spectrum`. By default the
            transfer function is the analytic fit `cosmo` uses (`"eisenstein_hu"`, `"eisenstein_hu_nowiggles"`,
            `"bbks"`), and CLASS otherwise (what the emulators reproduce); `matter_power_spectrum="linear"` is passed
            on.

    Returns:
        A `pyccl.Cosmology`.

    Raises:
        ImportError: For CCL's CLASS without classy, which pyccl does not install.

    Notes:
        CCL's $P(k)$ is that of all matter: cold dark matter, baryons and massive neutrinos. With massive neutrinos,
        compare it with `cosmo.with_matter("total")`. CCL's call to CLASS does not pass `T_ncdm`, so CLASS uses its
        own default there, 0.71611, while the emulators assume 0.71637: with massive neutrinos CCL's $P(k)$ is then
        about 0.07% from the emulators' CLASS.

    Examples:
        >>> import boltzemu as bp
        >>> import numpy as np
        >>> cosmo = bp.Cosmology(
        ...     omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81
        ... )
        >>> import pyccl
        >>> theirs = bp.to_ccl(cosmo)  # the same universe in pyccl
        >>> print(f"{pyccl.comoving_radial_distance(theirs, 0.5):.1f}")  # Mpc
        3416.9
    """
    import pyccl  # noqa: PLC0415 (optional dependency)

    analytic = [
        name for name in ("eisenstein_hu", "eisenstein_hu_nowiggles", "bbks") if _named(cosmo.transfer_function, name)
    ]
    default = analytic[0] if analytic else "boltzmann_class"
    nonlinear = {"matter_power_spectrum": "linear"} if _named(cosmo.matter_power_spectrum, "linear") else {}
    options = {"transfer_function": default, **nonlinear, **options}
    if options["transfer_function"] == "boltzmann_class" and importlib.util.find_spec("classy") is None:
        raise ImportError(
            'CCL\'s transfer_function="boltzmann_class" needs classy, which pyccl does not install: '
            "pip install classy (or uv sync --extra class); or pass transfer_function=... yourself, "
            "or use bp.ccl_calculator(cosmo), CCL on boltzemu's own P(k, z)"
        )
    return pyccl.Cosmology(**{**ccl_parameters(cosmo), **options})


def ccl_calculator(cosmo, nonlinear="boltzemu", k=None, z=None):
    r"""A `pyccl.CosmologyCalculator` on the own $P(k, z)$ of `cosmo`: every function of CCL, on boltzemu's spectra.

    CCL computes the background and the growth from the parameters (the same as those of `cosmo`), and interpolates
    the linear and nonlinear $P(k, z)$ it is given, with CCL's extrapolations outside the table.

    Args:
        cosmo: A boltzemu `Cosmology`, with an emulator or any other backend.
        nonlinear: `"boltzemu"` for the nonlinear $P(k, z)$ of `cosmo` (its `matter_power_spectrum`), `"halofit"` for
            CCL's halofit applied to the linear $P(k, z)$ of `cosmo`, or None for the linear spectrum only.
        k: Wavenumbers of the table, $\mathrm{Mpc}^{-1}$; by default those of boltzemu's own angular spectra.
        z: Redshifts of the table; by default 100 from 0 to 10, uniform in $\ln(1 + z)$.

    Returns:
        A `pyccl.CosmologyCalculator`.

    Notes:
        The spectrum is that of `cosmo.matter` (`"cb"` by default); for CCL's convention, all matter, pass
        `cosmo.with_matter("total")`. CCL's own growth factor approximates the effect of massive neutrinos (about 1%
        off CLASS's at $\sum m_\nu = 0.15$ eV, where boltzemu's agrees with CLASS); it enters only CCL's functions of
        the growth (`growth_factor`, `growth_rate`, intrinsic alignments), not the spectra it is given.
    """
    import pyccl  # noqa: PLC0415 (optional dependency)

    if nonlinear not in ("boltzemu", "halofit", None):
        raise ValueError('nonlinear must be "boltzemu", "halofit" or None')
    k = np.geomspace(LIMBER.k_min, LIMBER.k_max, LIMBER.n_k) if k is None else np.asarray(k, dtype=float)
    if z is None:
        z = np.minimum(np.expm1(np.linspace(np.log1p(LIMBER.z_power), 0.0, 100)), LIMBER.z_power)
    else:
        z = np.sort(np.asarray(z, dtype=float))[::-1]
    table = {"a": 1 / (1 + z), "k": k}
    tables = {"pk_linear": {**table, "delta_matter:delta_matter": np.asarray(cosmo._linear_power(k, z))}}
    if nonlinear == "boltzemu":
        tables["pk_nonlin"] = {**table, "delta_matter:delta_matter": np.asarray(cosmo._nonlinear_power(k, z))}
    elif nonlinear == "halofit":
        tables["nonlinear_model"] = "halofit"
    return pyccl.CosmologyCalculator(**ccl_parameters(cosmo), **tables)
