r"""Baccoemu (Angulo et al. 2021, Aricò et al. 2021), CCL's emulators of the linear and nonlinear matter power
spectrum and of the baryonic boost, in JAX.

| boltzemu | CCL | |
|---|---|---|
| `transfer_function=bp.BaccoemuLinear()` | `ccl.BaccoemuLinear()` | linear $P(k)$ of all matter |
| `matter_power_spectrum=bp.BaccoemuNonlinear()` | `ccl.BaccoemuNonlinear()` | nonlinear $P(k)$ of all matter |
| `baryonic_effects=bp.BaccoemuBaryons(...)` | `ccl.BaccoemuBaryons(...)` | the baryonic boost (Aricò et al. 2021) |

Baccoemu's networks are already written with `jax.numpy`, but the code around them uses NumPy and SciPy (parameter
checks, interpolation, the BAO smearing), so it cannot be compiled or differentiated. Here the same steps are written
in JAX, on the same weights, in baccoemu's units ($k$ in $h\,\mathrm{Mpc}^{-1}$) and in single precision, as baccoemu
evaluates its networks:

- $\sigma_8$ of cold matter and of all matter, per $A_s = 10^{-9}$, from the cosmology (one network); CCL's
  $\sigma_8$ (all matter) becomes $A_s$, and $A_s$ becomes baccoemu's $\sigma_{8,\mathrm{cold}}$;
- the linear spectrum of cold matter and of all matter at $A_s = 10^{-9}$, $n_s = 1$ (two networks), rescaled by
  $A_s / 10^{-9}\, (k h / 0.05)^{n_s - 1}$;
- the nonlinear spectrum: a network gives $Q = P_\mathrm{NL} / P_\mathrm{smeared}$ for cold matter, where the smeared
  spectrum damps the BAO of the linear one, $G P_\mathrm{L} + (1 - G) P_\mathrm{nw}$, $G = e^{-k^2\sigma_*^2/2}$,
  $\sigma_*^2 = \int k P_\mathrm{L}\, d\ln k / 3\pi^2$, with the no-wiggle spectrum from a fourth network; the
  massive neutrinos are added linearly, $P_\mathrm{NL} = (1 - f_\nu)^2 Q P_\mathrm{smeared} + P_\mathrm{L,tot} - (1 -
  f_\nu)^2 P_\mathrm{L,cold}$;
- the baryonic boost, a network of the cosmology and of seven baryonic parameters.

Between the networks' wavenumbers, $\ln P$ is interpolated as CCL's splines do, and beyond them it is extrapolated
linearly in $\ln k$ with the slopes of CCL's natural splines (the nonlinear network starts at $0.01\
h\,\mathrm{Mpc}^{-1}$: below, the spectrum is that extrapolation, in both codes); before the networks' earliest scale
factor the spectra follow the growth factor, as in CCL; the boost is one below its smallest wavenumber. Cosmologies
outside a network's box are refused, as baccoemu does.

The weights are baccoemu's (MIT licence). They are read from the installed `baccoemu` package if it has them, or
downloaded once from bacco.dipc.org into `~/.cache/boltzemu/baccoemu` over HTTPS with the certificate checked. (The
`baccoemu` package itself switches certificate checks off for the whole Python process when it downloads them.)
Their details files hold only numbers and are read by an unpickler that refuses any class.
"""

import functools
import os
import pickle
import tarfile
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import PHYSICS
from boltzemu.interpolation import cubic
from boltzemu.jaxccl.baryons import _Baryons
from boltzemu.jaxccl.pk2d import _natural_end_slopes

SOURCE = "https://bacco.dipc.org"
VERSIONS = {"sigma8": "sigma8_emu_2.0.2", "linear_cold": "cold_matter_linear_emu_1.0.2",
            "linear_total": "total_matter_linear_emu_1.0.2", "no_wiggles": "no_wiggles_emu_1.0.2",
            "nonlinear": "nonlinear_emu_1.0.3", "baryon": "baryon_emu_1.0.2"}
# the inputs of each network, in order (baccoemu's)
_COSMOLOGY = ("omega_cold", "omega_baryon", "hubble", "neutrino_mass", "w0", "wa", "expfactor")
KEYS = {"sigma8": ("omega_cold", "omega_baryon", "ns", "hubble", "neutrino_mass", "w0", "wa"),
        "linear_cold": _COSMOLOGY, "linear_total": _COSMOLOGY, "no_wiggles": _COSMOLOGY,
        "nonlinear": ("omega_cold", "sigma8_cold", "omega_baryon", "ns", "hubble", "neutrino_mass", "w0", "wa",
                      "expfactor"),
        "baryon": ("omega_cold", "sigma8_cold", "omega_baryon", "ns", "hubble", "neutrino_mass", "w0", "wa", "M_c",
                   "eta", "beta", "M1_z0_cen", "theta_inn", "M_inn", "theta_out", "expfactor")}
A_S_UNIT, K_PIVOT, NO_WIGGLE_K_MAX = 1e-9, 0.05, 0.8          # baccoemu's normalisation, pivot (1/Mpc), cut (h/Mpc)
BARYON_PARAMETERS = ("M_c", "eta", "beta", "M1_z0_cen", "theta_out", "theta_inn", "M_inn")


class _NumbersOnly(pickle.Unpickler):
    """An unpickler that refuses every class: the details files hold only lists, numbers and None."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refused {module}.{name}: baccoemu's details hold only numbers")


def _folder(version):
    """The folder of one network's weights: the installed baccoemu's, or boltzemu's cache, downloaded if missing."""
    import importlib.util  # noqa: PLC0415

    spec = importlib.util.find_spec("baccoemu")
    if spec is not None and (Path(spec.origin).parent / version / f"{version}.h5").exists():
        return Path(spec.origin).parent / version
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "boltzemu" / "baccoemu"
    if not (cache / version / f"{version}.h5").exists():
        import urllib.request  # noqa: PLC0415

        cache.mkdir(parents=True, exist_ok=True)
        archive = cache / f"{version}.tar"
        urllib.request.urlretrieve(f"{SOURCE}/{version}.tar", archive)          # the default context checks the
        with tarfile.open(archive) as tar:                                       # certificate
            tar.extractall(cache, filter="data")
        archive.unlink()
    return cache / version


def _network(version):
    """(layers, details) of one network: [(weights, biases)] in single precision, and its details."""
    import h5py  # noqa: PLC0415

    folder = _folder(version)
    with h5py.File(folder / f"{version}.h5", "r") as f:
        group = f["model_weights"]
        layers = [(np.asarray(group[name][name]["kernel:0"], dtype=np.float32),
                   np.asarray(group[name][name]["bias:0"], dtype=np.float32))
                  for name in group.attrs["layer_names"]]
    with open(folder / "details.pickle", "rb") as stream:
        details = _NumbersOnly(stream).load()
    return layers, details


class _Arrays:
    """Fixed data held as attributes, not pytree leaves (no arrays in static fields)."""

    def __init__(self, **values):
        self.__dict__.update(values)


@functools.cache
def _emulators():
    """Every network, loaded once."""
    out = {}
    for name, version in VERSIONS.items():
        layers, details = _network(version)
        out[name] = _Arrays(layers=layers, bounds=np.asarray(details["bounds"], dtype=float),
                            k=np.asarray(details.get("k", []), dtype=float),
                            mean=np.asarray(details.get("scaler_mean", []), dtype=np.float32))
    return out


def _mlp(layers, x):
    """baccoemu's `load_model.predict`: ReLU after every layer but the last, in single precision."""
    a = x.astype(jnp.float32)
    for w, b in layers[:-1]:
        a = jnp.maximum(0, a @ w + b)
    w, b = layers[-1]
    return (a @ w + b).astype(float)


def _check(name, values):
    """Refuse parameters outside a network's box (when they are known numbers), as baccoemu."""
    try:
        concrete = [float(v) for v in values]
    except (TypeError, jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        return
    for key, value, (low, high) in zip(KEYS[name], concrete, _emulators()[name].bounds):
        if not low <= value <= high:
            raise ValueError(f"Baccoemu: {key} = {value:.6g} is outside the emulator's range [{low}, {high}]")


def _inputs(name, p, a=None):
    values = [p[key] if key != "expfactor" else a for key in KEYS[name]]
    _check(name, values)
    return jnp.stack([jnp.asarray(v, dtype=float) for v in values])


def parameters(cosmo):
    r"""Baccoemu's parameters of a cosmology, as CCL passes them: $\Omega_\mathrm{cold} = \Omega_c + \Omega_b$, the
    sum of the masses, and the amplitude as $A_s$ (from CCL's $\sigma_8$ of all matter, if that is what is given)
    and as $\sigma_{8,\mathrm{cold}}$."""
    h2 = cosmo.h**2
    p = dict(omega_cold=(cosmo.omega_cdm + cosmo.omega_b) / h2, omega_baryon=cosmo.omega_b / h2, ns=cosmo.n_s,
             hubble=cosmo.h, neutrino_mass=cosmo.m_nu if cosmo.n_massive_nu else 0.0, w0=cosmo.w0, wa=cosmo.wa)
    unit = _mlp(_emulators()["sigma8"].layers, _inputs("sigma8", p))          # sigma8 per A_s = 1e-9: (cold, total)
    a_s = cosmo.A_s if cosmo.A_s is not None else A_S_UNIT * (cosmo.sigma8 / unit[1]) ** 2
    return dict(p, A_s=a_s, sigma8_cold=unit[0] * jnp.sqrt(a_s / A_S_UNIT))


def linear(p, a, cold):
    """The linear spectrum on the network's wavenumbers (h/Mpc): (n_k,), (Mpc/h)^3."""
    e = _emulators()["linear_cold" if cold else "linear_total"]
    y = _mlp(e.layers, _inputs("linear_cold", p, a)) + e.mean
    return jnp.exp(y) * p["A_s"] / A_S_UNIT * (e.k / K_PIVOT * p["hubble"]) ** (p["ns"] - 1)


def _log_log(x_new, x, y):
    """ln y interpolated linearly in ln x, continued linearly beyond the ends (scipy's interp1d, 'extrapolate')."""
    from boltzemu.interpolation import linear_extrapolated  # noqa: PLC0415

    return jnp.exp(linear_extrapolated(jnp.log(x_new), jnp.log(x), jnp.log(y)))


def nonlinear(p, a):
    """The nonlinear spectrum of all matter on the network's wavenumbers (h/Mpc), as baccoemu's
    get_nonlinear_pk(cold=False): (n_k,), (Mpc/h)^3."""
    em = _emulators()
    nl, nw = em["nonlinear"], em["no_wiggles"]
    k_lin, k_nl = em["linear_cold"].k, nl.k
    x = _inputs("nonlinear", p, a)
    q = jnp.exp(_mlp(nl.layers, (x - nl.bounds[:, 0]) / (nl.bounds[:, 1] - nl.bounds[:, 0])) + nl.mean)
    cold, total = linear(p, a, True), linear(p, a, False)
    cold_nl, total_nl = _log_log(k_nl, k_lin, cold), _log_log(k_nl, k_lin, total)
    y = (_mlp(nw.layers, _inputs("no_wiggles", p, a)) + nw.mean) * (nw.k <= NO_WIGGLE_K_MAX)
    lk = jnp.log(k_nl)
    inside = (lk >= np.log(nw.k[0])) & (lk <= np.log(nw.k[-1]))
    ratio = jnp.exp(jnp.where(inside, jnp.interp(lk, jnp.log(nw.k), y), 0.0))
    no_wiggle = ratio * cold_nl
    sigma_star2 = jnp.trapezoid(k_lin * cold, jnp.log(k_lin)) / (3 * np.pi**2)
    damping = jnp.exp(-0.5 * k_nl**2 * sigma_star2)
    smeared = cold_nl * damping + no_wiggle * (1 - damping)
    omega_nu = p["neutrino_mass"] / PHYSICS.neutrino_ev_per_omega_h2 / p["hubble"] ** 2
    f_nu = omega_nu / (p["omega_cold"] + omega_nu)
    return (q * smeared * (1 - f_nu) ** 2 + total_nl - (1 - f_nu) ** 2 * cold_nl)


def baryon_boost(p, bcm, a):
    """The baryonic boost on the network's wavenumbers (h/Mpc): (n_k,)."""
    e = _emulators()["baryon"]
    x = _inputs("baryon", {**p, **bcm}, a)
    return jnp.exp(_mlp(e.layers, (x - e.bounds[:, 0]) / (e.bounds[:, 1] - e.bounds[:, 0])) + e.mean)


def _at(spectrum_on_grid, k_grid, cosmo, k, a, a_min, growth_before=True):
    """A spectrum computed on the network's wavenumbers (h/Mpc), at k (1/Mpc) and scale factors a, in Mpc^3:
    (n_a, *k.shape); ln P cubic in ln k between the nodes, linear beyond them; before a_min, the spectrum at a_min
    scaled by the growth factor (CCL)."""
    p = parameters(cosmo)
    h = cosmo.h
    a = jnp.atleast_1d(jnp.asarray(a, dtype=float))
    k = jnp.asarray(k, dtype=float)
    lk_grid = jnp.log(jnp.asarray(k_grid) * h)
    lk = jnp.log(k).ravel()

    def one(aa):
        early = aa < a_min
        values = jnp.log(spectrum_on_grid(p, jnp.maximum(aa, a_min)) / h**3)
        inside = cubic(jnp.clip(lk, lk_grid[0], lk_grid[-1]), lk_grid, values)
        slopes = _natural_end_slopes(lk_grid, values[None, :])[:, 0]           # CCL's Pk2D extrapolates with these
        result = jnp.where(lk < lk_grid[0], values[0] + slopes[0] * (lk - lk_grid[0]),
                           jnp.where(lk > lk_grid[-1], values[-1] + slopes[1] * (lk - lk_grid[-1]), inside))
        if growth_before:
            ratio = cosmo._growth(jnp.atleast_1d(1 / aa - 1))[0] / cosmo._growth(jnp.atleast_1d(1 / a_min - 1))[0]
            result = result + jnp.where(early, 2 * jnp.log(ratio), 0.0)
        return jnp.exp(result)

    return jax.vmap(one)(a).reshape(a.shape + k.shape)


class BaccoemuLinear(eqx.Module):
    r"""Baccoemu's linear $P(k)$ of all matter, as CCL's `BaccoemuLinear`: `transfer_function=bp.BaccoemuLinear()`
    (module docstring). Called as `(k, a, cosmo)`, in $\mathrm{Mpc}^{-1}$ and $\mathrm{Mpc}^3$."""

    kind: str = eqx.field(static=True, default="linear_power")

    def __call__(self, k, a, cosmo):
        a_min = float(_emulators()["linear_total"].bounds[-1][0])
        values = _at(lambda p, aa: linear(p, aa, False), _emulators()["linear_total"].k, cosmo, k, a, a_min)
        return values[0] if np.ndim(a) == 0 else values


class BaccoemuNonlinear(eqx.Module):
    r"""Baccoemu's nonlinear $P(k)$ of all matter, as CCL's `BaccoemuNonlinear`:
    `matter_power_spectrum=bp.BaccoemuNonlinear()` (module docstring). Called as `(k, a, cosmo)`."""

    def __call__(self, k, a, cosmo):
        a_min = float(_emulators()["nonlinear"].bounds[-1][0])
        values = _at(nonlinear, _emulators()["nonlinear"].k, cosmo, k, a, a_min)
        return values[0] if np.ndim(a) == 0 else values


class BaccoemuBaryons(_Baryons):
    r"""Baccoemu's baryonic boost (Aricò et al. 2021), as CCL's `BaccoemuBaryons`: `baryonic_effects=` of a
    cosmology, or a spectrum `(k, a, cosmo)` boosting `base` (halofit by default), with CCL's parameters (masses in
    $M_\odot$, $\log_{10}$). The boost is one below the network's smallest wavenumber and continued linearly in
    $\ln k$ above its largest, as baccoemu does."""

    log10_M_c: float = 14.174                     # noqa: N815 (CCL's names)
    log10_eta: float = -0.3
    log10_beta: float = -0.22
    log10_M1_z0_cen: float = 10.674               # noqa: N815
    log10_theta_out: float = 0.25
    log10_theta_inn: float = -0.86
    log10_M_inn: float = 13.574                   # noqa: N815
    base: object = None

    def _boost(self, cosmo, k, z):
        e = _emulators()["baryon"]
        p = parameters(cosmo)
        l10h = jnp.log10(cosmo.h)
        bcm = dict(M_c=self.log10_M_c + l10h, eta=self.log10_eta, beta=self.log10_beta,
                   M1_z0_cen=self.log10_M1_z0_cen + l10h, theta_out=self.log10_theta_out,
                   theta_inn=self.log10_theta_inn, M_inn=self.log10_M_inn + l10h)
        lk = jnp.log(k / cosmo.h).ravel()
        from boltzemu.interpolation import linear_extrapolated  # noqa: PLC0415

        def one(zz):
            boost = baryon_boost(p, bcm, 1 / (1 + zz))
            return jnp.where(lk < np.log(e.k[0]), 1.0, linear_extrapolated(lk, jnp.log(e.k), boost))

        z = jnp.atleast_1d(z)
        return jax.vmap(one)(z).reshape(z.shape + k.shape)
