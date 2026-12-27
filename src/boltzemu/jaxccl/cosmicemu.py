r"""CosmicEmu (Mira-Titan II, Lawrence et al. 2017; Mira-Titan IV, Moran et al. 2023), CCL's emulators of the
nonlinear matter power spectrum, in JAX.

CosmicEmu interpolates the nonlinear $P(k)$ of the Mira-Titan N-body simulations with a Gaussian process over eight
parameters, $(\omega_m, \omega_b, \sigma_8, h, n_s, w_0, \tilde w, \omega_\nu)$ with
$\tilde w = (-w_0 - w_a)^{1/4}$ and $\omega_\nu$ the massive neutrinos, at eight redshifts from 0 to 2.02 and 351
wavenumbers from $10^{-3}$ to $5\ \mathrm{Mpc}^{-1}$. The prediction is a weighted sum over the simulations,

$$
\log_{10}\left[\frac{k^{3/2} P(k, z)}{2\pi^2}\right] = \mu + s \sum_i K_i(k, z)\, w_i(x),
\qquad
w_i(x) = \sum_j \frac{e^{-\sum_p \beta_{ip} (x_{jp} - x_p)^2}}{\lambda_{z,i}}\, b_{ij},
$$

with $x$ the parameters standardised to the simulations' box and $b$ the kriging basis, solved once from the
simulations' covariance. CCL computes it in NumPy and hands the table to a `Pk2D`; here the same sums are written in
JAX, so the spectrum is differentiable in the cosmology, and the table is interpolated by boltzemu's `Pk2D` (in
$\ln P$, natural cubic splines in $a$ and $\ln k$; extrapolated as CCL's: linearly in $\ln k$ below the table and
above it, and with the growth before $z = 2.02$).

The emulators' data are CCL's (`pyccl/emulators/data`, from github.com/lanl/CosmicEmu): they are read from the
installed pyccl, not copied into boltzemu, so pyccl is needed.

Use: `bp.Cosmology(..., sigma8=..., matter_power_spectrum=bp.CosmicemuMTIVPk())`, as CCL's
`matter_power_spectrum=ccl.CosmicemuMTIVPk()`. As in CCL, $\sigma_8$ must be given, and parameters outside the
simulations' box are refused.
"""

import importlib.metadata
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

PARAMETERS = ("omega_m", "omega_b", "sigma8", "h", "n_s", "w_0", "wtild", "omega_nu")


def _data_path(version, kind):
    """The npz file of a CosmicEmu version in the installed pyccl."""
    if kind not in ("tot", "cb"):
        raise ValueError('kind must be "tot" (all matter) or "cb" (cold dark matter and baryons), as CCL\'s')
    try:  # the installed distribution, whatever `import pyccl` gives
        path = Path(
            importlib.metadata.distribution("pyccl").locate_file(
                f"pyccl/emulators/data/CosmicEmu_{version}_P{kind}.npz"
            )
        )
    except importlib.metadata.PackageNotFoundError:
        raise ImportError("CosmicEmu's data come with pyccl (pyccl/emulators/data): pip install pyccl") from None
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: this pyccl has no CosmicEmu {version}")
    return path


def _kriging_basis(x, w, beta, lamws, lamz):
    """CCL's KrigBasis: the simulations' covariance solved for the weights, (n_eta, n_sims)."""
    x2diff = (x[:, None, :] - x[None, :, :]) ** 2
    sigma = np.exp(-np.sum(x2diff[None] * beta[:, None, None, :], axis=-1)) / lamz[:, None, None]
    sigma = sigma + np.eye(len(x))[None] / lamws[:, None, None]
    return np.linalg.solve(sigma, w[:, :, None])[..., 0]


class _Arrays:
    """NumPy arrays held as attributes: fixed data, not leaves of a pytree (equinox warns of arrays in static
    fields, and Cosmology keeps its backends in static fields)."""

    def __init__(self, **arrays):
        self.__dict__.update(arrays)


def _weights(block, x_std):
    """One Gaussian process's weights at the standardised parameters x_std, (n_eta,)."""
    sigma_star = (
        jnp.exp(-jnp.sum(block.beta[:, None, :] * (block.x - x_std[None, :]) ** 2, axis=-1)) / block.lamz[:, None]
    )
    return jnp.sum(sigma_star * block.basis, axis=-1)


class _CosmicEmu(eqx.Module):
    """A CosmicEmu version: `(k, a, cosmo) -> P(k, a)`, a nonlinear spectrum for `Cosmology`.

    Attributes:
        kind: `"tot"` or `"cb"`.
        blocks: Each Gaussian process: the simulations' standardised parameters `x`, scales `beta` and `lamz`, and
            kriging basis `basis`.
        grid: The emulator's redshifts `z`, wavenumbers `ks` (1/Mpc), principal components `K`, `mean` and `sd`, and
            box `xmin`, `xmax`, `xrange`.
    """

    kind: str = eqx.field(static=True)
    blocks: tuple = eqx.field(static=True)
    grid: _Arrays = eqx.field(static=True)

    def parameters(self, cosmo):
        r"""CosmicEmu's eight parameters of a cosmology, CCL's way: $\omega_m$ and $\omega_\nu$ with the massive
        neutrinos, $\sigma_8$ as given, $\tilde w = (-w_0 - w_a)^{1/4}$."""
        from boltzemu.jaxccl import omega_x  # noqa: PLC0415 (the package imports this module)

        if cosmo.sigma8 is None:
            raise ValueError("sigma8 must be provided to use CosmicEmu, as in CCL")
        h2 = cosmo.h**2
        return jnp.stack(
            [
                omega_x(cosmo, 1.0, "matter") * h2,
                cosmo.omega_b,
                cosmo.sigma8,
                cosmo.h,
                cosmo.n_s,
                cosmo.w0,
                (-cosmo.w0 - cosmo.wa) ** 0.25,
                omega_x(cosmo, 1.0, "neutrinos_massive") * h2,
            ]
        )

    def check(self, x):
        """Refuse parameters outside the simulations' box (when they are known numbers), as CCL."""
        if isinstance(x, jax.core.Tracer):
            return
        x = np.asarray(x)
        for name, value, low, high in zip(PARAMETERS, x, self.grid.xmin, self.grid.xmax):
            if not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high} for CosmicEmu (it is {value:.6g})")

    def table(self, cosmo):
        """(z, k, P) on the emulator's grid: z (n_z,) decreasing, k (n_k,) in 1/Mpc, P (n_z, n_k) in Mpc^3."""
        x = self.parameters(cosmo)
        self.check(x)
        g = self.grid
        x_std = (x - g.xmin) / g.xrange
        weights = jnp.concatenate([_weights(block, x_std) for block in self.blocks])
        y = (jnp.asarray(g.K) @ weights * g.sd + g.mean).reshape(len(g.z), len(g.ks))
        return g.z, g.ks, 10**y * 2 * np.pi**2 / g.ks**1.5

    def pk2d(self, cosmo):
        """The table as a `Pk2D`, as CCL's `get_pk2d`."""
        from boltzemu.jaxccl.pk2d import Pk2D  # noqa: PLC0415

        z, ks, p = self.table(cosmo)
        order = np.argsort(1 / (1 + z))
        return Pk2D(
            a_arr=1 / (1 + z[order]),
            lk_arr=np.log(ks),
            pk_arr=jnp.log(p[order]),
            is_logp=True,
            extrap_order_lok=1,
            extrap_order_hik=2,
        )

    def get_pk2d(self, cosmo):
        """CCL's name for `pk2d`."""
        return self.pk2d(cosmo)

    def get_pk_at_a(self, cosmo, a):
        r"""CCL's: (k, P) on the emulator's wavenumbers, k in $\mathrm{Mpc}^{-1}$ (n_k,), P in $\mathrm{Mpc}^3$
        (n_a, n_k), or (n_k,) for a number a; between its redshifts, CCL's not-a-knot cubic spline of $P$ in $z$."""
        from boltzemu.jaxccl.lpt import _second_derivatives, _spline  # noqa: PLC0415

        z, ks, p = self.table(cosmo)
        order = np.argsort(z)
        z, p = jnp.asarray(z[order]), p[order]
        z_new = jnp.atleast_1d(1 / jnp.asarray(a, dtype=float) - 1)
        values = jax.vmap(
            lambda column: _spline(z, column, _second_derivatives(z, column, "not-a-knot"), z_new),
            in_axes=1,
            out_axes=1,
        )(p)
        return ks, values[0] if np.ndim(a) == 0 else values

    def __call__(self, k, a, cosmo):
        return self.pk2d(cosmo)(k, a, cosmo)


def _grid(d, z):
    """The emulator's grid and box from its npz file, with its redshifts in the order of its rows."""
    return _Arrays(
        z=z,
        ks=d["mode"],
        K=d["K"],
        mean=d["mean"],
        sd=float(d["sd"]),
        xmin=d["xmin"],
        xmax=d["xmax"],
        xrange=d["xrange"],
    )


def CosmicemuMTIIPk(kind="tot"):
    """CosmicEmu, Mira-Titan II (Lawrence et al. 2017), as CCL's `CosmicemuMTIIPk`.

    Args:
        kind: `"tot"` for the spectrum of all matter, `"cb"` for cold dark matter and baryons.

    Returns:
        The nonlinear spectrum, for `Cosmology(matter_power_spectrum=...)`.
    """
    d = np.load(_data_path("MTII_2017", kind))
    x = d["x"]
    blocks = []
    for j in (1, 2):
        w, beta, lamws, lamz = d[f"w{j}"], d[f"beta{j}"], d[f"lamws{j}"], d[f"lamz{j}"]
        n_eta, n_sims = w.shape
        xs = x[:n_sims]
        blocks.append(
            _Arrays(x=xs, beta=beta[:n_eta], lamz=lamz, basis=_kriging_basis(xs, w, beta[:n_eta], lamws, lamz))
        )
    return _CosmicEmu(kind, tuple(blocks), _grid(d, d["z"][::-1]))


def CosmicemuMTIVPk(kind="tot"):
    """CosmicEmu, Mira-Titan IV (Moran et al. 2023), as CCL's `CosmicemuMTIVPk`.

    Args:
        kind: `"tot"` for the spectrum of all matter, `"cb"` for cold dark matter and baryons.

    Returns:
        The nonlinear spectrum, for `Cosmology(matter_power_spectrum=...)`.
    """
    d = np.load(_data_path("MTIV_2022", kind))
    x, w, beta, lamws, lamz = d["x"], d["w"], d["beta"], d["lamws"], d["lamz"]
    block = _Arrays(x=x, beta=beta, lamz=lamz, basis=_kriging_basis(x, w, beta, lamws, lamz))
    return _CosmicEmu(kind, (block,), _grid(d, d["z"]))
