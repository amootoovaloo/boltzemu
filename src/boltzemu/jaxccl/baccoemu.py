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
- the nonlinear spectrum: a network gives $Q = P_\mathrm{NL} / P_\mathrm{smeared}$ for cold matter. The smeared
    spectrum damps the BAO of the linear one, with the no-wiggle spectrum $P_\mathrm{nw}$ from a fourth network:

    $$
    P_\mathrm{smeared} = G P_\mathrm{L} + (1 - G) P_\mathrm{nw}, \qquad G = e^{-k^2\sigma_*^2/2}, \qquad
    \sigma_*^2 = \frac{1}{3\pi^2} \int k P_\mathrm{L}\, d\ln k.
    $$

    The massive neutrinos are added linearly,

    $$
    P_\mathrm{NL} = (1 - f_\nu)^2 Q P_\mathrm{smeared} + P_\mathrm{L,tot} - (1 - f_\nu)^2 P_\mathrm{L,cold};
    $$

- the baryonic boost, a network of the cosmology and of seven baryonic parameters.

Between the networks' wavenumbers, $\ln P$ is interpolated as CCL's splines do, and beyond them it is extrapolated
linearly in $\ln k$ with the slopes of CCL's natural splines (the nonlinear network starts at $0.01\
h\,\mathrm{Mpc}^{-1}$: below, the spectrum is that extrapolation, in both codes); before the networks' earliest scale
factor the spectra follow the growth factor, as in CCL; the boost is one below its smallest wavenumber. Cosmologies
outside a network's box are refused, as baccoemu does.

The weights are baccoemu's (MIT licence). They are read from the installed `baccoemu` package if it has them, or
downloaded once from bacco.dipc.org into `~/.cache/boltzemu/baccoemu` over HTTPS with the certificate checked. (The
`baccoemu` package itself switches certificate checks off for the whole Python process when it downloads them.)
Their details files hold only numbers and are read by an unpickler that refuses any class but NumPy's arrays, scalars
and dtypes.
"""

import functools
import importlib.util
import os
import pickle
import shutil
import ssl
import tarfile
import urllib.request
from pathlib import Path

import certifi
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import BACCOEMU, PHYSICS
from boltzemu.interpolation import cubic
from boltzemu.jaxccl.baryons import _Baryons
from boltzemu.jaxccl.compat import get_pk_spline_a
from boltzemu.jaxccl.pk2d import _natural_end_slopes

SOURCE = "https://bacco.dipc.org"
INTERMEDIATE = Path(__file__).with_name("certificates") / "sectigo_public_server_dv_r36.pem"
VERSIONS = {
    "sigma8": "sigma8_emu_2.0.2",
    "linear_cold": "cold_matter_linear_emu_1.0.2",
    "linear_total": "total_matter_linear_emu_1.0.2",
    "no_wiggles": "no_wiggles_emu_1.0.2",
    "nonlinear": "nonlinear_emu_1.0.3",
    "baryon": "baryon_emu_1.0.2",
}
# the inputs of each network, in order (baccoemu's)
_COSMOLOGY = ("omega_cold", "omega_baryon", "hubble", "neutrino_mass", "w0", "wa", "expfactor")
KEYS = {
    "sigma8": ("omega_cold", "omega_baryon", "ns", "hubble", "neutrino_mass", "w0", "wa"),
    "linear_cold": _COSMOLOGY,
    "linear_total": _COSMOLOGY,
    "no_wiggles": _COSMOLOGY,
    "nonlinear": (
        "omega_cold",
        "sigma8_cold",
        "omega_baryon",
        "ns",
        "hubble",
        "neutrino_mass",
        "w0",
        "wa",
        "expfactor",
    ),
    "baryon": (
        "omega_cold",
        "sigma8_cold",
        "omega_baryon",
        "ns",
        "hubble",
        "neutrino_mass",
        "w0",
        "wa",
        "M_c",
        "eta",
        "beta",
        "M1_z0_cen",
        "theta_inn",
        "M_inn",
        "theta_out",
        "expfactor",
    ),
}
BARYON_PARAMETERS = ("M_c", "eta", "beta", "M1_z0_cen", "theta_out", "theta_inn", "M_inn")


class _NumbersOnly(pickle.Unpickler):
    """An unpickler of numbers only: lists, numbers and None, and NumPy's arrays, scalars and dtypes (their
    reconstructors build data, they call nothing else); any other class is refused."""

    ALLOWED = {
        (module, name)
        for module in ("numpy.core.multiarray", "numpy._core.multiarray")
        for name in ("scalar", "_reconstruct")
    } | {("numpy", "dtype"), ("numpy", "ndarray")}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused {module}.{name}: baccoemu's details hold only numbers")


def _download(url, path):
    """url saved to path over HTTPS, the server's certificate checked.

    The authorities are certifi's, together with Sectigo's intermediate "Public Server Authentication CA DV R36"
    (shipped in `certificates/`, valid to 2036, SHA-256 8C:54:C3:34:...:EF:22:E0), which bacco.dipc.org does not send
    with its own certificate: without it no chain reaches a root, which is why the `baccoemu` package switches the
    check off. The intermediate is itself signed by Sectigo's root R46, one of certifi's.
    """
    context = ssl.create_default_context(cafile=certifi.where())
    context.load_verify_locations(cafile=INTERMEDIATE)
    with urllib.request.urlopen(url, context=context) as response, open(path, "wb") as out:
        shutil.copyfileobj(response, out)


def _folder(version, marker=None):
    """The folder of one network's weights (marker: a file it holds, relative to it): the installed baccoemu's, or
    boltzemu's cache, downloaded if missing."""

    marker = marker or f"{version}.h5"
    spec = importlib.util.find_spec("baccoemu")
    if spec is not None and (Path(spec.origin).parent / version / marker).exists():
        return Path(spec.origin).parent / version
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "boltzemu" / "baccoemu"
    if not (cache / version / marker).exists():
        cache.mkdir(parents=True, exist_ok=True)
        archive = cache / f"{version}.tar"
        _download(f"{SOURCE}/{version}.tar", archive)
        with tarfile.open(archive) as tar:
            tar.extractall(cache, filter="data")
        archive.unlink()
    return cache / version


def _layers(path):
    """[(weights, biases)] of one network's h5 file, in single precision."""
    import h5py  # noqa: PLC0415

    with h5py.File(path, "r") as f:
        group = f["model_weights"]
        return [
            (
                np.asarray(group[name][name]["kernel:0"], dtype=np.float32),
                np.asarray(group[name][name]["bias:0"], dtype=np.float32),
            )
            for name in group.attrs["layer_names"]
        ]


def _details(path):
    with open(path, "rb") as stream:
        return _NumbersOnly(stream).load()


def _network(version):
    """(layers, details) of one network: [(weights, biases)] in single precision, and its details."""
    import h5py  # noqa: PLC0415

    folder = _folder(version)
    with h5py.File(folder / f"{version}.h5", "r") as f:
        group = f["model_weights"]
        layers = [
            (
                np.asarray(group[name][name]["kernel:0"], dtype=np.float32),
                np.asarray(group[name][name]["bias:0"], dtype=np.float32),
            )
            for name in group.attrs["layer_names"]
        ]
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
        out[name] = _Arrays(
            layers=layers,
            bounds=np.asarray(details["bounds"], dtype=float),
            k=np.asarray(details.get("k", []), dtype=float),
            mean=np.asarray(details.get("scaler_mean", []), dtype=np.float32),
        )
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
    p = dict(
        omega_cold=(cosmo.omega_cdm + cosmo.omega_b) / h2,
        omega_baryon=cosmo.omega_b / h2,
        ns=cosmo.n_s,
        hubble=cosmo.h,
        neutrino_mass=cosmo.m_nu if cosmo.n_massive_nu else 0.0,
        w0=cosmo.w0,
        wa=cosmo.wa,
    )
    unit = _mlp(_emulators()["sigma8"].layers, _inputs("sigma8", p))  # sigma8 per A_s = 1e-9: (cold, total)
    a_s = cosmo.A_s if cosmo.A_s is not None else BACCOEMU.a_s_unit * (cosmo.sigma8 / unit[1]) ** 2
    return dict(p, A_s=a_s, sigma8_cold=unit[0] * jnp.sqrt(a_s / BACCOEMU.a_s_unit))


def linear(p, a, cold):
    """The linear spectrum on the network's wavenumbers (h/Mpc): (n_k,), (Mpc/h)^3."""
    e = _emulators()["linear_cold" if cold else "linear_total"]
    y = _mlp(e.layers, _inputs("linear_cold", p, a)) + e.mean
    return jnp.exp(y) * p["A_s"] / BACCOEMU.a_s_unit * (e.k / BACCOEMU.k_pivot * p["hubble"]) ** (p["ns"] - 1)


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
    y = (_mlp(nw.layers, _inputs("no_wiggles", p, a)) + nw.mean) * (nw.k <= BACCOEMU.no_wiggle_k_max)
    lk = jnp.log(k_nl)
    inside = (lk >= np.log(nw.k[0])) & (lk <= np.log(nw.k[-1]))
    ratio = jnp.exp(jnp.where(inside, jnp.interp(lk, jnp.log(nw.k), y), 0.0))
    no_wiggle = ratio * cold_nl
    sigma_star2 = jnp.trapezoid(k_lin * cold, jnp.log(k_lin)) / (3 * np.pi**2)
    damping = jnp.exp(-0.5 * k_nl**2 * sigma_star2)
    smeared = cold_nl * damping + no_wiggle * (1 - damping)
    omega_nu = p["neutrino_mass"] / PHYSICS.neutrino_ev_per_omega_h2 / p["hubble"] ** 2
    f_nu = omega_nu / (p["omega_cold"] + omega_nu)
    return q * smeared * (1 - f_nu) ** 2 + total_nl - (1 - f_nu) ** 2 * cold_nl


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
        slopes = _natural_end_slopes(lk_grid, values[None, :])[:, 0]  # CCL's Pk2D extrapolates with these
        result = jnp.where(
            lk < lk_grid[0],
            values[0] + slopes[0] * (lk - lk_grid[0]),
            jnp.where(lk > lk_grid[-1], values[-1] + slopes[1] * (lk - lk_grid[-1]), inside),
        )
        if growth_before:
            ratio = cosmo._growth(jnp.atleast_1d(1 / aa - 1))[0] / cosmo._growth(jnp.atleast_1d(1 / a_min - 1))[0]
            result = result + jnp.where(early, 2 * jnp.log(ratio), 0.0)
        return jnp.exp(result)

    return jax.vmap(one)(a).reshape(a.shape + k.shape)


class _Tabulated(eqx.Module):
    """CCL's `EmulatorPk` methods of the two spectra: the network's own wavenumbers, and a `Pk2D` of them."""

    def _network(self):
        raise NotImplementedError

    def _a_min(self):
        return float(_emulators()[self._network()[0]].bounds[-1][0])

    def get_pk_at_a(self, cosmo, a):
        r"""CCL's: (k, P) on the network's wavenumbers, k in $\mathrm{Mpc}^{-1}$ (n_k,), P in $\mathrm{Mpc}^3$,
        (n_a, n_k), or (n_k,) for a number a."""
        name, spectrum = self._network()
        p, h = parameters(cosmo), cosmo.h
        values = jax.vmap(lambda aa: spectrum(p, aa))(jnp.atleast_1d(jnp.asarray(a, dtype=float))) / h**3
        return jnp.asarray(_emulators()[name].k) * h, values[0] if np.ndim(a) == 0 else values

    def get_pk2d(self, cosmo):
        r"""CCL's: the spectrum on `n_sampling_a` scale factors from the network's first to 1, as a `Pk2D` of
        $\ln P$ (orders 1 and 2 beyond the wavenumbers), as CCL's."""
        from boltzemu.jaxccl.pk2d import Pk2D  # noqa: PLC0415

        a = np.linspace(self._a_min(), 1.0, self.n_sampling_a)
        k, p = self.get_pk_at_a(cosmo, a)
        return Pk2D(a_arr=a, lk_arr=jnp.log(k), pk_arr=jnp.log(p), is_logp=True, extrap_order_lok=1, extrap_order_hik=2)

    def __call__(self, k, a, cosmo):
        name, spectrum = self._network()
        values = _at(spectrum, _emulators()[name].k, cosmo, k, a, self._a_min())
        return values[0] if np.ndim(a) == 0 else values


def _no_path(path, details):
    if path is not None or details is not None:
        raise NotImplementedError(
            "boltzemu reads baccoemu's own weights (module docstring); networks of one's own are not supported"
        )


class BaccoemuLinear(_Tabulated):
    r"""Baccoemu's linear $P(k)$ of all matter, as CCL's `BaccoemuLinear`: `transfer_function=bp.BaccoemuLinear()`
    (module docstring). Called as `(k, a, cosmo)`, in $\mathrm{Mpc}^{-1}$ and $\mathrm{Mpc}^3$, at any scale factor:
    `get_pk2d` gives CCL's table of `n_sampling_a` scale factors."""

    kind: str = eqx.field(static=True, default="linear_power")
    n_sampling_a: int = eqx.field(static=True, default=100)

    def _network(self):
        return "linear_total", lambda p, aa: linear(p, aa, False)


class BaccoemuNonlinear(_Tabulated):
    r"""Baccoemu's nonlinear $P(k)$ of all matter, as CCL's `BaccoemuNonlinear`:
    `matter_power_spectrum=bp.BaccoemuNonlinear()` (module docstring). Called as `(k, a, cosmo)` at any scale
    factor; `get_pk2d` gives CCL's table of `n_sampling_a` scale factors. `nonlinear_emu_path` and
    `nonlinear_emu_details` (networks of one's own) must be None."""

    nonlinear_emu_path: object = eqx.field(static=True, default=None)
    nonlinear_emu_details: object = eqx.field(static=True, default=None)
    n_sampling_a: int = eqx.field(static=True, default=100)

    def __check_init__(self):
        _no_path(self.nonlinear_emu_path, self.nonlinear_emu_details)

    def _network(self):
        return "nonlinear", nonlinear


class BaccoemuBaryons(_Baryons):
    r"""Baccoemu's baryonic boost (Aricò et al. 2021), as CCL's `BaccoemuBaryons`: `baryonic_effects=` of a
    cosmology, or a spectrum `(k, a, cosmo)` boosting `base` (halofit by default), with CCL's parameters (masses in
    $M_\odot$, $\log_{10}$). The boost is one below the network's smallest wavenumber and continued linearly in
    $\ln k$ above its largest, as baccoemu does."""

    name = "BaccoemuBaryons"  # CCL's

    log10_M_c: float = 14.174  # noqa: N815 (CCL's names)
    log10_eta: float = -0.3
    log10_beta: float = -0.22
    log10_M1_z0_cen: float = 10.674  # noqa: N815
    log10_theta_out: float = 0.25
    log10_theta_inn: float = -0.86
    log10_M_inn: float = 13.574  # noqa: N815
    base: object = None

    def _boost(self, cosmo, k, z):
        e = _emulators()["baryon"]
        p = parameters(cosmo)
        l10h = jnp.log10(cosmo.h)
        bcm = dict(
            M_c=self.log10_M_c + l10h,
            eta=self.log10_eta,
            beta=self.log10_beta,
            M1_z0_cen=self.log10_M1_z0_cen + l10h,
            theta_out=self.log10_theta_out,
            theta_inn=self.log10_theta_inn,
            M_inn=self.log10_M_inn + l10h,
        )
        lk = jnp.log(k / cosmo.h).ravel()
        from boltzemu.interpolation import linear_extrapolated  # noqa: PLC0415

        def one(zz):
            boost = baryon_boost(p, bcm, 1 / (1 + zz))
            return jnp.where(lk < np.log(e.k[0]), 1.0, linear_extrapolated(lk, jnp.log(e.k), boost))

        z = jnp.atleast_1d(z)
        return jax.vmap(one)(z).reshape(z.shape + k.shape)


# ------------------------------------------------------------------------------------------------------------
# the hybrid Lagrangian bias expansion (Zennaro et al. 2021), CCL's BaccoLbiasCalculator

BIAS_VERSIONS = {"lpt": "lpt_emulator_v2.0.2", "smeared_bao": "smeared_bao_emu_1.0.2", "nonlinear": "lbias_real_1.0.1"}
N_TERMS = 15  # 1 1, 1 d, 1 d2, 1 s2, 1 lap, d d, d d2, d s2, d lap, d2 d2, d2 s2,
N_LOG, N_SWITCH, N_LOW = (0, 1, 5, 9, 12, 14), (10, 11), 25  # d2 lap, s2 s2, s2 lap, lap lap (baccoemu's order)
_BIAS_KEYS = KEYS["nonlinear"]


@functools.cache
def BaryonsBaccoemu(
    log10_M_c=14.174,
    log10_eta=-0.3,
    log10_beta=-0.22,
    log10_M1_z0_cen=10.674,
    log10_theta_out=0.25,
    log10_theta_inn=-0.86,
    log10_M_inn=13.574,
    verbose=False,
):
    """CCL's older name of `BaccoemuBaryons`, with its arguments (`verbose`, baccoemu's messages, has no effect)."""
    return BaccoemuBaryons(
        log10_M_c=log10_M_c,
        log10_eta=log10_eta,
        log10_beta=log10_beta,
        log10_M1_z0_cen=log10_M1_z0_cen,
        log10_theta_out=log10_theta_out,
        log10_theta_inn=log10_theta_inn,
        log10_M_inn=log10_M_inn,
    )


def _bias_emulators():
    """The three networks of the bias expansion, loaded once."""
    lpt_folder = _folder(BIAS_VERSIONS["lpt"], "lpt_emu_field0/lpt_emu_field0.h5")
    lpt = []
    for n in range(N_TERMS):
        d = _details(lpt_folder / f"lpt_emu_field{n}" / "details.pickle")
        lpt.append(
            _Arrays(
                layers=_layers(lpt_folder / f"lpt_emu_field{n}" / f"lpt_emu_field{n}.h5"),
                mean=np.asarray(d["scaler_mean"], dtype=np.float32),
                sub=float(d["subtract"]),
                k=np.asarray(d["k"], dtype=float),
                bounds=np.asarray(d["bounds"], dtype=float),
            )
        )
    bao_folder = _folder(BIAS_VERSIONS["smeared_bao"])
    d = _details(bao_folder / "details.pickle")
    bao = _Arrays(
        layers=_layers(bao_folder / f"{BIAS_VERSIONS['smeared_bao']}.h5"),
        mean=np.asarray(d["scaler_mean"], dtype=np.float32),
        k=np.asarray(d["k"], dtype=float),
        bounds=np.asarray(d["bounds"], dtype=float),
    )
    nl_folder = _folder(BIAS_VERSIONS["nonlinear"], "lbias_emu_field0/lbias_emu_field0.h5")
    d = _details(nl_folder / "details.pickle")
    nl = _Arrays(
        layers=[_layers(nl_folder / f"lbias_emu_field{n}" / f"lbias_emu_field{n}.h5") for n in range(N_TERMS)],
        mean=np.asarray(d["scaler_mean"], dtype=np.float32),
        k=np.asarray(d["k"], dtype=float),
        bounds=np.asarray(d["bounds"], dtype=float),
    )
    return _Arrays(lpt=tuple(lpt), bao=bao, nonlinear=nl)


def _check_bias(bounds, values, label):
    try:
        concrete = [float(v) for v in values]
    except (TypeError, jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        return
    for key, value, (low, high) in zip(_BIAS_KEYS, concrete, bounds):
        if not low <= value <= high:
            raise ValueError(f"Baccoemu ({label}): {key} = {value:.6g} is outside the emulator's range [{low}, {high}]")


def _cubic_spline(x, y, x_new):
    """scipy's interp1d(kind='cubic', fill_value='extrapolate'): the not-a-knot spline, its end pieces beyond."""
    from boltzemu.jaxccl.lpt import _second_derivatives, _spline  # noqa: PLC0415

    return _spline(x, y, _second_derivatives(x, y, "not-a-knot"), x_new)


def nonlinear_pnn(p, a):
    """baccoemu's get_nonlinear_pnn at one scale factor: the fifteen spectra of the bias expansion on the network's
    wavenumbers (h/Mpc), (15, n_k), (Mpc/h)^3."""
    e = _bias_emulators()
    x = _inputs_from(p, a)
    for label, bounds in (("l-bias", e.nonlinear.bounds), ("lpt", e.lpt[0].bounds), ("smeared BAO", e.bao.bounds)):
        _check_bias(bounds, x, label)
    k = e.nonlinear.k
    lpt = []
    for term in e.lpt:
        y = _mlp(term.layers, x) + term.mean
        if not np.array_equal(term.k, k):
            y = _cubic_spline(jnp.log(term.k), y, jnp.log(k))
        lpt.append(jnp.exp(y) - term.sub)
    bao = jnp.exp(_cubic_spline(jnp.log(e.bao.k), _mlp(e.bao.layers, x) + e.bao.mean, jnp.log(k)))
    lpt[0] = lpt[1] = lpt[5] = bao
    lpt[4] = lpt[8] = -bao * k**2
    lpt[14] = bao * k**4
    x_std = (x - e.nonlinear.bounds[:, 0]) / (e.nonlinear.bounds[:, 1] - e.nonlinear.bounds[:, 0])
    out = []
    for n in range(N_TERMS):
        prediction = _mlp(e.nonlinear.layers[n], x_std) + e.nonlinear.mean[n]
        term = lpt[n + 2] if n in N_SWITCH else lpt[n]
        value = (jnp.exp(prediction) if n in N_LOG else prediction) * term
        if n in N_SWITCH:
            low = jnp.arange(len(k)) < N_LOW
            value = jnp.where(low, value * lpt[n] / jnp.where(low, term, 1.0), value)
        out.append(value)
    return jnp.stack(out)


def _inputs_from(p, a):
    return jnp.stack([jnp.asarray(p[key] if key != "expfactor" else a, dtype=float) for key in _BIAS_KEYS])


# CCL's templates: name -> (index of the fifteen spectra, factor); None: zero (no b3nl in this expansion)
_BACCO_TEMPLATES = {
    "m:m": (0, 1.0),
    "m:b1": (1, 1.0),
    "m:b2": (2, 0.5),
    "m:b3nl": None,
    "m:bs": (3, 0.5),
    "m:bk2": (4, 0.5),
    "b1:b1": (5, 1.0),
    "b1:b2": (6, 0.5),
    "b1:b3nl": None,
    "b1:bs": (7, 0.5),
    "b1:bk2": (8, 0.5),
    "b2:b2": (9, 0.25),
    "b2:b3nl": None,
    "b2:bs": (10, 0.25),
    "b2:bk2": (11, 0.25),
    "b3nl:b3nl": None,
    "b3nl:bs": None,
    "b3nl:bk2": None,
    "bs:bs": (12, 0.25),
    "bs:bk2": (13, 0.25),
    "bk2:bk2": (14, 0.25),
}


class BaccoLbiasCalculator(eqx.Module):
    r"""Baccoemu's hybrid Lagrangian bias expansion (Zennaro et al. 2021), as CCL's `BaccoLbiasCalculator`: the
    second-order Lagrangian bias expansion

    $$
    w_g = 1 + b_1\delta + \frac{b_2}{2}\delta^2 + \frac{b_s}{2}s^2 + \frac{b_{k^2}}{2}\nabla^2\delta,
    $$

    advected by the displacements of N-body simulations, emulated as fifteen
    spectra; the galaxy spectra combine them as CCL does, with $b_1^L = b_1 - 1$ (no $b_{3\mathrm{nl}}$).

    Like CCL: wavenumbers up to $0.75\ h\,\mathrm{Mpc}^{-1}$ (`log10k_max=-0.47` in $\mathrm{Mpc}^{-1}$); CCL's
    sampling of the scale factor (`get_pk_spline_a`) from 0.4, the emulator's first; the fifteen spectra interpolated
    by cubic splines in $\ln k$ of $P$ itself (baccoemu means $\ln P$ for some, but its test `np.any(...) is False` is
    never true); with `extrap_lin`, joined to the linear cold-matter spectrum below $k_t = 0.01\,h\,\mathrm{Mpc}^{-1}$
    by $e^{-(k/k_t)^5}$. In JAX: compiled and differentiated in the cosmology and the biases. Calculators are
    immutable: `update_ingredients` returns a new one.
    """

    k_s: np.ndarray
    a_s: np.ndarray
    k_cutoff: float
    n_exp_cutoff: float
    extrap_lin: bool = eqx.field(static=True)
    table: jax.Array  # (15, n_a, n_k), Mpc^3
    linear: jax.Array  # (n_a, n_k), Mpc^3: the linear cold-matter spectrum
    transition: jax.Array  # (n_k,)

    def __init__(
        self,
        *,
        cosmo=None,
        log10k_min=-4,
        log10k_max=-0.47,
        nk_per_decade=20,
        a_arr=None,
        k_cutoff=None,
        n_exp_cutoff=4,
        extrap_lin=True,
    ):
        self.k_s = np.logspace(log10k_min, log10k_max, int((log10k_max - log10k_min) * nk_per_decade))
        a_min = float(_bias_emulators().nonlinear.bounds[-1][0])
        if a_arr is None:  # CCL's: its spline's, from the network's
            a_arr = get_pk_spline_a()
        a = np.asarray(a_arr, dtype=float)
        self.a_s = a[a >= a_min]
        self.k_cutoff, self.n_exp_cutoff, self.extrap_lin = k_cutoff, n_exp_cutoff, extrap_lin
        self.table, self.linear, self.transition = None, None, None
        if cosmo is not None:
            self.table, self.linear, self.transition = self._ingredients(cosmo)

    def _ingredients(self, cosmo):
        p = parameters(cosmo)
        h = cosmo.h
        k_h = jnp.asarray(self.k_s) / h
        lk = jnp.log(jnp.asarray(_bias_emulators().nonlinear.k))
        k_lin = _emulators()["linear_cold"].k

        def one(a):
            terms = nonlinear_pnn(p, a)
            at_k = jax.vmap(lambda row: _cubic_spline(lk, row, jnp.log(k_h)))(terms)
            return at_k / h**3, _log_log(k_h, k_lin, linear(p, a, True)) / h**3

        tables, linears = zip(*(one(a) for a in self.a_s))
        transition = (
            jnp.exp(-((jnp.asarray(self.k_s) / (0.01 * h)) ** 5.0)) if self.extrap_lin else jnp.zeros(len(self.k_s))
        )
        return jnp.stack(tables, axis=1), jnp.stack(linears), transition

    def update_ingredients(self, cosmo):
        r"""The calculator for another cosmology, as CCL's: updated in place and returned (under jit or grad, a new
        calculator is returned instead; use the returned one)."""
        from boltzemu.jaxccl.nl_pt import _updated  # noqa: PLC0415 (nl_pt imports this module)

        return _updated(self, ("table", "linear", "transition"), self._ingredients(cosmo), cosmo)

    def _smooth(self, p, leading):
        t = self.transition[None, :]
        p = leading * self.linear * t + p * (1 - t)
        if self.k_cutoff is not None:
            p = p * jnp.exp(-((self.k_s / self.k_cutoff) ** self.n_exp_cutoff))
        return p

    def _pgg(self, tr1, tr2):
        z = jnp.asarray(1 / self.a_s - 1)
        b11, b21, bs1, bk21 = (tr1.bias(n, z) for n in ("b1", "b2", "bs", "bk2"))
        b12, b22, bs2, bk22 = (tr2.bias(n, z) for n in ("b1", "b2", "bs", "bk2"))
        bl11, bl12 = b11 - 1, b12 - 1
        t = self.table
        half, quarter = 0.5, 0.25
        terms = (
            (1.0, t[0]),
            (bl11 + bl12, t[1]),
            (bl11 * bl12, t[5]),
            (b21 + b22, half * t[2]),
            (bs1 + bs2, half * t[3]),
            (bl11 * b22 + bl12 * b21, half * t[6]),
            (bl11 * bs2 + bl12 * bs1, half * t[7]),
            (b21 * b22, quarter * t[9]),
            (b21 * bs2 + b22 * bs1, quarter * t[10]),
            (bs1 * bs2, quarter * t[12]),
            (bk21 + bk22, half * t[4]),
            (bl12 * bk21 + bl11 * bk22, half * t[8]),
            (b22 * bk21 + b21 * bk22, quarter * t[11]),
            (bs2 * bk21 + bs1 * bk22, quarter * t[13]),
            (bk21 * bk22, quarter * t[14]),
        )
        total = sum(jnp.asarray(c)[..., None] * term if jnp.ndim(c) else c * term for c, term in terms)
        return self._smooth(total, (b11 * b12)[:, None])

    def _pgm(self, trg):
        z = jnp.asarray(1 / self.a_s - 1)
        b1, b2, bs, bk2 = (trg.bias(n, z) for n in ("b1", "b2", "bs", "bk2"))
        t = self.table
        total = (
            t[0]
            + (b1 - 1)[:, None] * t[1]
            + b2[:, None] * 0.5 * t[2]
            + bs[:, None] * 0.5 * t[3]
            + bk2[:, None] * 0.5 * t[4]
        )
        return self._smooth(total, b1[:, None])

    def get_pk2d_template(self, kind, *, extrap_order_lok=1, extrap_order_hik=2):
        r"""The spectrum multiplying a pair of biases, such as "b1:bs", as a `Pk2D` of $P$ (CCL's templates); None for
        a pair with $b_{3\mathrm{nl}}$, which this expansion lacks. "m:m" is joined to the linear spectrum at low k
        and cut off as in `get_biased_pk2d`; the others are the networks' spectra, as in CCL."""
        from boltzemu.jaxccl.lpt import _template_name  # noqa: PLC0415
        from boltzemu.jaxccl.pk2d import Pk2D  # noqa: PLC0415

        name = _template_name(kind, _BACCO_TEMPLATES)
        if name is None:
            return None
        if self.table is None:
            raise ValueError("no cosmology yet: give cosmo=, or use update_ingredients(cosmo)")
        index, factor = _BACCO_TEMPLATES[name]
        p = self._smooth(self.table[0], 1.0) if name == "m:m" else factor * self.table[index]
        return Pk2D(
            a_arr=self.a_s,
            lk_arr=jnp.log(self.k_s),
            pk_arr=p,
            is_logp=False,
            extrap_order_lok=extrap_order_lok,
            extrap_order_hik=extrap_order_hik,
        )

    def get_biased_pk2d(self, tracer1, *, tracer2=None, extrap_order_lok=1, extrap_order_hik=2):
        r"""$P(k, a)$ of two tracers (`PTNumberCountsTracer` or `PTMatterTracer`) as a `Pk2D`, as CCL's."""
        from boltzemu.jaxccl.pk2d import Pk2D  # noqa: PLC0415

        if self.table is None:
            raise ValueError("no cosmology yet: give cosmo=, or use update_ingredients(cosmo)")
        tracer2 = tracer1 if tracer2 is None else tracer2
        types = (tracer1.type, tracer2.type)
        if "IA" in types:
            raise ValueError("Intrinsic alignments not implemented in BaccoLbiasCalculator (as in CCL)")
        if types == ("NC", "NC"):
            p = self._pgg(tracer1, tracer2)
        elif "NC" in types:
            p = self._pgm(tracer1 if tracer1.type == "NC" else tracer2)
        else:
            p = self._smooth(self.table[0], 1.0)
        return Pk2D(
            a_arr=self.a_s,
            lk_arr=jnp.log(self.k_s),
            pk_arr=p,
            is_logp=False,
            extrap_order_lok=extrap_order_lok,
            extrap_order_hik=extrap_order_hik,
        )
