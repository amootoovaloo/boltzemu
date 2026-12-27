r"""CCL's methods of `Cosmology`: its functions called on the cosmology, its parameters by name, and its YAML files.

CCL lets every function be called either way, `ccl.angular_cl(cosmo, t1, t2, ell)` or `cosmo.angular_cl(t1, t2, ell)`,
and reads parameters as `cosmo["Omega_m"]`. boltzemu does the same: `attach` gives `Cosmology` a method for each of
CCL's functions that boltzemu has, the same function with the cosmology first, so it stays differentiable and can be
compiled. Also, as CCL:

- `cosmo[name]`: CCL's parameters by CCL's names (`"Omega_c"`, `"Omega_m"`, `"Omega_nu_mass"`, `"H0"`, ...);
- `cosmo.to_dict()`: the arguments that rebuild the cosmology, `bp.Cosmology(**cosmo.to_dict())`;
- `cosmo.write_yaml(filename)` and `bp.Cosmology.read_yaml(filename, **overrides)`;
- `cosmo.update_parameters(...)`: refused, as in CCL, where a cosmology cannot be changed.
"""

import functools

import jax.numpy as jnp
import numpy as np

from boltzemu.constants import CCL_PHYSICAL_CONSTANTS
from boltzemu.jaxccl.compat import get_pk_spline_a, get_pk_spline_lk

# CCL's methods of Cosmology that are its functions with the cosmology first (CCL 3.3); boltzemu's functions of the
# same names, in boltzemu (`bp.`), `bp.halos` or `bp.nl_pt`
FUNCTIONS = (
    "CIBTracer",
    "CMBLensingTracer",
    "ISWTracer",
    "NumberCountsTracer",
    "WeakLensingTracer",
    "tSZTracer",
    "age_of_universe",
    "angular_diameter_distance",
    "comoving_angular_distance",
    "comoving_radial_distance",
    "comoving_volume",
    "comoving_volume_element",
    "distance_modulus",
    "h_over_h0",
    "hubble_distance",
    "lookback_time",
    "luminosity_distance",
    "omega_x",
    "rho_x",
    "scale_factor_of_chi",
    "sigma_critical",
    "angular_cl",
    "angular_cl_cov_SSC",
    "angular_cl_cov_cNG",
    "sigma2_B_disc",
    "sigma2_B_from_mask",
    "get_density_kernel",
    "get_kappa_kernel",
    "get_lensing_kernel",
    "correlation",
    "correlation_3d",
    "correlation_3dRsd",
    "correlation_3dRsd_avgmu",
    "correlation_multipole",
    "correlation_pi_sigma",
    "kNL",
    "linear_power",
    "nonlin_power",
    "sigmaM",
    "sigmaR",
    "sigmaV",
    "convert_concentration",
    "get_delta_c",
    "mass2radius_lagrangian",
    "halomod_Pk2D",
    "halomod_Tk3D_1h",
    "halomod_Tk3D_2h",
    "halomod_Tk3D_3h",
    "halomod_Tk3D_4h",
    "halomod_Tk3D_SSC",
    "halomod_Tk3D_SSC_linear_bias",
    "halomod_Tk3D_cNG",
    "halomod_bias_1pt",
    "halomod_mean_profile_1pt",
    "halomod_power_spectrum",
    "halomod_trispectrum_1h",
    "halomod_trispectrum_2h_13",
    "halomod_trispectrum_2h_22",
    "halomod_trispectrum_3h",
    "halomod_trispectrum_4h",
    "translate_IA_norm",
    "get_pk_spline_a",
    "get_pk_spline_lk",
)

# CCL's methods that compute and store something inside its cosmology; boltzemu computes on demand
COMPUTE = ("compute_distances", "compute_growth", "compute_linear_power", "compute_nonlin_power", "compute_sigma")

# CCL's methods that run its Boltzmann codes, which boltzemu does not have (it emulates CLASS instead)
BOLTZMANN = ("get_camb_pk_lin", "get_class_pk_lin", "get_isitgr_pk_lin")


def _method(function):
    """function(cosmo, ...) as a method of the cosmology."""

    @functools.wraps(function)
    def method(self, *args, **kwargs):
        return function(self, *args, **kwargs)

    method.__doc__ = f"`{function.__name__}(cosmo, ...)` called on this cosmology, as CCL's method.\n\n" + (
        function.__doc__ or ""
    )
    return method


def attach(cosmology, *modules):
    """Give `cosmology` (the class) CCL's methods: each name of FUNCTIONS, from the first module that has it."""
    for name in FUNCTIONS:
        if hasattr(cosmology, name):
            continue
        function = next((getattr(m, name) for m in modules if hasattr(m, name)), None)
        if function is None:
            raise AttributeError(f"boltzemu has no {name}, which FUNCTIONS lists")
        setattr(cosmology, name, _method(function))
    cosmology.__getitem__ = parameter
    cosmology.to_dict = to_dict
    cosmology.write_yaml = write_yaml
    cosmology.read_yaml = classmethod(read_yaml)
    cosmology.update_parameters = update_parameters
    cosmology.get_linear_power = get_linear_power
    cosmology.get_nonlin_power = get_nonlin_power
    cosmology.parse_pk = parse_pk
    cosmology.parse_pk2d = parse_pk2d
    for name in COMPUTE:
        setattr(cosmology, name, _nothing_to_compute)
    for name in BOLTZMANN:
        setattr(cosmology, name, _no_boltzmann_code)


def parameter(cosmo, name):
    r"""`cosmo[name]`: one of CCL's parameters, by CCL's name.

    The densities are today's: `"Omega_c"`, `"Omega_b"`, `"Omega_m"` (cold dark matter, baryons and massive
    neutrinos, as CCL's), `"Omega_l"`, `"Omega_g"`, `"Omega_k"`, `"Omega_nu_mass"`, `"Omega_nu_rel"`; and `"h"`,
    `"H0"` (km/s/Mpc), `"n_s"`, `"sigma8"` and `"A_s"` (NaN for the one not given, as in CCL), `"m_nu"` (the masses),
    `"sum_nu_masses"`, `"N_nu_mass"`, `"N_nu_rel"`, `"Neff"`, `"T_CMB"`, `"T_ncdm"`, `"w0"`, `"wa"`,
    `"extra_parameters"`; and CCL's curvature, `"sqrtk"` ($\sqrt{|\Omega_k|}\, H_0/c$, $\mathrm{Mpc}^{-1}$) and
    `"k_sign"` (-1 open, 0 flat, +1 closed).
    """
    from boltzemu.jaxccl import nu_masses, omega_x  # noqa: PLC0415 (the CCL port imports this module's caller)

    densities = {
        "Omega_m": "matter",
        "Omega_l": "dark_energy",
        "Omega_g": "radiation",
        "Omega_nu_mass": "neutrinos_massive",
        "Omega_nu_rel": "neutrinos_rel",
    }
    h2 = cosmo.h**2
    if name in densities:
        return omega_x(cosmo, 1.0, densities[name])
    simple = {
        "Omega_c": lambda: cosmo.omega_cdm / h2,
        "Omega_b": lambda: cosmo.omega_b / h2,
        "Omega_k": lambda: cosmo.Omega_k,
        "h": lambda: cosmo.h,
        "H0": lambda: 100 * cosmo.h,
        "n_s": lambda: cosmo.n_s,
        "w0": lambda: cosmo.w0,
        "wa": lambda: cosmo.wa,
        "Neff": lambda: cosmo.Neff,
        "T_CMB": lambda: cosmo.T_CMB,
        "T_ncdm": lambda: cosmo.T_ncdm,
        "N_nu_mass": lambda: cosmo.n_massive_nu,
        "sum_nu_masses": lambda: cosmo.m_nu,
        "extra_parameters": lambda: _extra(cosmo),
        "sigma8": lambda: jnp.nan if cosmo.sigma8 is None else cosmo.sigma8,
        "A_s": lambda: jnp.nan if cosmo.A_s is None else cosmo.A_s,
        "m_nu": lambda: _masses(cosmo, nu_masses),
        "N_nu_rel": lambda: cosmo.Neff - cosmo.n_massive_nu * (cosmo.T_ncdm / (4 / 11) ** (1 / 3)) ** 4,
        "sqrtk": lambda: jnp.sqrt(jnp.abs(cosmo.Omega_k)) * cosmo.h / CCL_PHYSICAL_CONSTANTS.CLIGHT_HMPC,
        "k_sign": lambda: -jnp.sign(cosmo.Omega_k),
    }  # CCL's: -1 open, +1 closed
    if name not in simple:
        raise KeyError(f"{name!r} is not one of CCL's parameters that boltzemu knows: {sorted([*densities, *simple])}")
    return simple[name]()


def _masses(cosmo, nu_masses):
    """The neutrino masses, eV: those of a list, or of the split (CCL's), or none."""
    if cosmo.masses is not None:
        return cosmo.masses
    if cosmo.n_massive_nu == 0:
        return jnp.zeros(0)
    if cosmo.mass_split == "single":
        return jnp.atleast_1d(cosmo.m_nu)
    return nu_masses(m_nu=cosmo.m_nu, mass_split=cosmo.mass_split)


def _extra(cosmo):
    """CCL's extra_parameters as given, HMCode_logT_AGN put back in."""
    extra = {key: dict(values) for key, values in cosmo.extra.items()}
    if cosmo.HMCode_logT_AGN is not None:
        extra.setdefault("hmcode2020", {})["HMCode_logT_AGN"] = cosmo.HMCode_logT_AGN
    return extra


def to_dict(cosmo):
    """The arguments that rebuild the cosmology, as CCL's `to_dict`: `bp.Cosmology(**cosmo.to_dict())` is the same
    cosmology. Backends given as objects (an emulator, a function, a baryon model) are kept as they are."""
    arguments = dict(
        omega_cdm=cosmo.omega_cdm,
        omega_b=cosmo.omega_b,
        h=cosmo.h,
        n_s=cosmo.n_s,
        sigma8=cosmo.sigma8,
        A_s=cosmo.A_s,
        m_nu=cosmo.m_nu if cosmo.masses is None else cosmo.masses,
        w0=cosmo.w0,
        wa=cosmo.wa,
        Omega_k=cosmo.Omega_k,
        Neff=cosmo.Neff,
        T_CMB=cosmo.T_CMB,
        T_ncdm=cosmo.T_ncdm,
        mass_split=cosmo.mass_split,
        transfer_function=cosmo.transfer_function,
        matter=cosmo.matter,
        matter_power_spectrum=cosmo.matter_power_spectrum,
        mg_parametrization=cosmo.mg_parametrization,
        baryonic_effects=cosmo.baryonic_effects,
        Omega_g=cosmo.Omega_g,
        extra_parameters=_extra(cosmo) or None,
    )
    if cosmo.masses is not None:
        arguments.pop("mass_split")  # a list of masses says it
    return arguments


def _plain(value):
    """A number, a list of numbers or a string, for YAML."""
    if isinstance(value, dict):
        return {key: _plain(v) for key, v in value.items()}
    if value is None or isinstance(value, (str, bool)):
        return value
    array = np.asarray(value)
    if array.dtype == object:
        raise TypeError(f"{value!r} cannot be written to YAML")
    return array.item() if array.ndim == 0 else array.tolist()


def write_yaml(cosmo, filename, *, sort_keys=False):
    """Write the arguments of the cosmology to a YAML file (a name or an open stream), as CCL's `write_yaml`.

    Only cosmologies whose backends are named can be written: an emulator, a function, a baryon model or modified
    gravity given as an object are refused."""
    import yaml  # noqa: PLC0415 (only for this)

    arguments = {key: value for key, value in to_dict(cosmo).items() if value is not None}
    objects = [
        key
        for key, value in arguments.items()
        if not isinstance(value, (str, dict)) and callable(value) or key in ("mg_parametrization", "baryonic_effects")
    ]
    if objects:
        raise TypeError(f"write_yaml: {objects} are objects, which YAML cannot hold; write the cosmology without them")
    plain = {key: _plain(value) for key, value in arguments.items()}
    if isinstance(filename, str):
        with open(filename, "w") as stream:
            return yaml.dump(plain, stream, sort_keys=sort_keys)
    return yaml.dump(plain, filename, sort_keys=sort_keys)


def read_yaml(cls, filename, **kwargs):
    """A cosmology from a YAML file of `write_yaml` (or CCL's), arguments in `kwargs` superseding the file's."""
    import yaml  # noqa: PLC0415 (only for this)

    if isinstance(filename, str):
        with open(filename) as stream:
            arguments = yaml.safe_load(stream)
    else:
        arguments = yaml.safe_load(filename)
    return cls(**{**arguments, **kwargs})


def update_parameters(cosmo, **kwargs):
    """Refused, as in CCL: a cosmology cannot be changed. Build another one,
    `bp.Cosmology(**{**cosmo.to_dict(), **changes})`."""
    raise NotImplementedError(
        "Cosmology objects are immutable, as in CCL: build another one, bp.Cosmology(**{**cosmo.to_dict(), **changes})"
    )


def _nothing_to_compute(cosmo):
    """CCL's `compute_*`, which fill CCL's tables in place: boltzemu computes everything when it is asked for, so
    there is nothing to do."""


def _no_boltzmann_code(cosmo, *args, **kwargs):
    """CCL's calls to CAMB, CLASS and ISiTGR: not available (boltzemu emulates CLASS: transfer_function="emulator")."""
    raise NotImplementedError(
        'boltzemu runs no Boltzmann code: its linear spectrum is the CLASS emulator (transfer_function="emulator")'
    )


def _table(cosmo, function):
    r"""`function(k, a)` on CCL's sampling of $\ln k$ and $a$ (`get_pk_spline_lk`, `get_pk_spline_a`, from $a = 0.01$).
    Where the model stops at `LIMBER.z_power` = 10 (the emulators), the spectrum above it follows the growth factor,
    as in `cells`:

    $$
    P(k, a) = P(k, a_p) \left[\frac{D(a)}{D(a_p)}\right]^2, \qquad a_p = \frac{1}{11}.
    $$
    """
    from boltzemu.constants import LIMBER  # noqa: PLC0415
    from boltzemu.jaxccl.pk2d import Pk2D  # noqa: PLC0415

    a, ln_k = np.asarray(get_pk_spline_a()), np.asarray(get_pk_spline_lk())
    k = np.exp(ln_k)
    try:
        p = function(k, a)
    except ValueError:  # outside the emulator's redshifts
        a_p = 1 / (1 + LIMBER.z_power)
        early = a < a_p * (1 - 1e-12)
        late = function(k, np.concatenate([[a_p], a[~early]]))  # (1 + n_late, n_k)
        growth = cosmo._growth(1 / np.concatenate([[a_p], a[early]]) - 1)
        p = jnp.concatenate([late[0] * (growth[1:] / growth[0])[:, None] ** 2, late[1:]])
    return Pk2D(a_arr=a, lk_arr=ln_k, pk_arr=jnp.log(p), is_logp=True)


def _named(name):
    if name != "delta_matter:delta_matter":
        raise KeyError(
            f"Power spectrum {name} does not exist: boltzemu's cosmology holds the matter spectrum, "
            '"delta_matter:delta_matter"'
        )


def get_linear_power(cosmo, name="delta_matter:delta_matter"):
    """CCL's: the linear matter spectrum as a `Pk2D`, a table of `linear_matter_power` (see `_table`)."""
    _named(name)
    return _table(cosmo, cosmo.linear_matter_power)


def get_nonlin_power(cosmo, name="delta_matter:delta_matter"):
    """CCL's: the nonlinear matter spectrum (the cosmology's `matter_power_spectrum`) as a `Pk2D`."""
    _named(name)
    return _table(cosmo, cosmo.nonlin_matter_power)


def parse_pk(cosmo, p_of_k_a=None):
    """CCL's: a `Pk2D` (or function) as it is, the linear spectrum for None or "linear", the nonlinear one for
    "nonlinear"."""
    if p_of_k_a is None or p_of_k_a == "linear":
        return get_linear_power(cosmo)
    if p_of_k_a == "nonlinear":
        return get_nonlin_power(cosmo)
    if callable(p_of_k_a):
        return p_of_k_a
    raise TypeError("p_of_k_a must be None, 'linear', 'nonlinear' or a Pk2D")


def parse_pk2d(cosmo, p_of_k_a="delta_matter:delta_matter", *, is_linear=False):
    """CCL's, which returns the C spline of a spectrum: here the `Pk2D` itself, or the cosmology's linear
    (`is_linear`) or nonlinear spectrum for its name."""
    if callable(p_of_k_a):
        return p_of_k_a
    _named("delta_matter:delta_matter" if p_of_k_a is None else p_of_k_a)
    return get_linear_power(cosmo) if is_linear else get_nonlin_power(cosmo)


def compute_distances(cosmo):
    """CCL's function form of `cosmo.compute_distances()`: nothing to compute."""


def get_camb_pk_lin(cosmo, *, nonlin=False):
    """CCL's call to CAMB: not available."""
    _no_boltzmann_code(cosmo)


def get_class_pk_lin(cosmo):
    """CCL's call to CLASS: not available (boltzemu's emulator stands in for it)."""
    _no_boltzmann_code(cosmo)


def get_isitgr_pk_lin(cosmo):
    """CCL's call to ISiTGR: not available."""
    _no_boltzmann_code(cosmo)
