r"""The Mira-Titan mass function emulator (Bocquet et al. 2020), CCL's `MassFuncBocquet20`, in JAX.

The emulator predicts $dn/d\ln M$ of the Mira-Titan simulations for 200c masses, $10^{13}$ to $10^{16}\,h^{-1}
M_\odot$, at eight redshifts from 0 to 2.02, over eight parameters $(\omega_m, \omega_b, \omega_\nu, n_s, h,
\sigma_8, w_0, w_b)$ with $w_b = (-w_0 - w_a)^{1/4}$. At each redshift, a Gaussian process gives the weights of a few
principal components of $\ln(dn/d\ln M)$ on a grid of $\log_{10} M$:

$$
w_i(x) = \sum_j \frac{\prod_p \rho_{ip}^{4 (x_p - x_{jp})^2}}{\lambda_i}\, b_{ij},
\qquad
\ln \frac{dn}{d\ln M} = \mu + \sum_i (w_i \sigma_i + m_i)\, \phi_i(\log_{10} M),
$$

with $x$ the parameters scaled to the simulations' box and $b$ the kriging basis, solved once. Between redshifts and
masses, $\ln(dn/d\ln M)$ is interpolated linearly, as the reference code does. CCL adds the rest, which is kept here:
below $10^{13}\,h^{-1} M_\odot$ a power law of the slope between $10^{13}$ and $10^{13.1}$, above $10^{16}$ zero, and
the conversion to $dn/d\log_{10} M$ in $\mathrm{Mpc}^{-3}$ and masses in $M_\odot$.

The data are those of the `MiraTitanHMFemulator` package, read from its installation (not copied into boltzemu); it
is needed, as in CCL. Written in JAX, the mass function is differentiable in the cosmology; being linear in
$\log_{10} M$ between the grid's nodes (0.001 dex apart), it has kinks there, so derivatives in $h$, which moves the
masses in $h^{-1} M_\odot$ along the grid, are those of a piecewise-linear function.
"""

import functools
import importlib.util
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from boltzemu.jaxccl.halos.hmfunc import MassFunc
from boltzemu.jaxccl.halos.massdef import MassDef, _mass_def

# the emulator's box, in the order of its design: Ommh2, Ombh2, Omnuh2, n_s, h, sigma_8, w_0, w_b
LIMITS = (("omega_m", 0.12, 0.155), ("omega_b", 0.0215, 0.0235), ("omega_nu", 0.0, 0.01), ("n_s", 0.85, 1.05),
          ("h", 0.55, 0.85), ("sigma8", 0.7, 0.9), ("w0", -1.3, -0.7), ("w_b", 0.3, 1.3))
REDSHIFTS = np.array([2.02, 1.61, 1.01, 0.656, 0.434, 0.242, 0.101, 0.0])     # the emulator's, in its order
LOG10_M = np.linspace(13.0, 16.0, 3001)                                        # its grid, h^-1 Msun


class _Arrays:
    """NumPy arrays held as attributes: fixed data, not leaves of a pytree (no arrays in static fields)."""

    def __init__(self, **arrays):
        self.__dict__.update(arrays)


@functools.cache
def _load():
    """The emulator's design, Gaussian processes and principal components, from the installed package."""
    from scipy import linalg  # noqa: PLC0415 (only to build the kriging basis, once)

    spec = importlib.util.find_spec("MiraTitanHMFemulator")
    if spec is None:
        raise ImportError("MassFuncBocquet20 needs the Mira-Titan emulator's data: pip install MiraTitanHMFemulator "
                          "(as CCL's)")
    data = Path(spec.origin).parent / "data"
    design = np.load(data / "params_design_w0wb.npy")
    hyper, means, cov_n = (np.load(data / name) for name in ("hyperparams.npy", "means.npy", "cov_n.npy"))
    gp_means, gp_std, n_pc = np.load(data / "GP_params_mean.npy"), np.load(data / "GP_params_std.npy"), means.shape[2]
    n_data = len(design)
    blocks = []
    for i in range(len(REDSHIFTS)):
        prec, rho = hyper[i, :n_pc], hyper[i, n_pc:].reshape(n_pc, -1)
        corr = np.zeros((n_pc * n_data, n_pc * n_data))
        for j in range(n_pc):
            log_corr = 4 * np.sum((design[:, None, :] - design[None, :, :]) ** 2 * np.log(rho[j]), axis=-1)
            corr[j * n_data:(j + 1) * n_data, j * n_data:(j + 1) * n_data] = np.exp(log_corr) / prec[j]
        basis = linalg.cho_solve(linalg.cho_factor(corr + cov_n[i]), means[i].flatten(order="F"))
        pca = np.load(data / f"PCA_mean_std_transform_{i}.npy")
        blocks.append(_Arrays(log_rho=np.log(rho), prec=prec, basis=basis.reshape(n_pc, n_data), gp_mean=gp_means[i],
                              gp_std=gp_std[i], pca_mean=pca[0], pca_transform=pca[1:]))
    return _Arrays(design=design, blocks=tuple(blocks))


class MassFuncBocquet20(MassFunc):
    r"""The mass function emulator of Bocquet et al. (2020), for 200c masses, as CCL's `MassFuncBocquet20`.

    $\sigma_8$ must be given, and the cosmology must lie in the emulator's box (refused otherwise, when the parameters
    are known numbers), as in CCL. Needs `MiraTitanHMFemulator` for its data.

    Attributes:
        mass_def: `"200c"`, the only definition of the emulator.
        mass_def_strict: If False, any mass definition is accepted (and treated as 200c), as CCL's.
    """

    mass_def: MassDef = eqx.field(static=True, converter=_mass_def, default="200c", kw_only=True)
    mass_def_strict: bool = eqx.field(static=True, default=True)
    emulator: _Arrays = eqx.field(static=True, default=None)

    def __post_init__(self):
        if self.emulator is None:
            object.__setattr__(self, "emulator", _load())

    def __check_init__(self):
        if self.mass_def_strict and self.mass_def.name != "200c":
            raise ValueError("Bocquet et al. (2020) is defined for 200c masses only")

    def parameters(self, cosmo):
        """The emulator's eight parameters, CCL's way (omega_m and omega_nu with the massive neutrinos)."""
        from boltzemu.jaxccl import omega_x  # noqa: PLC0415 (the CCL port imports the halos package)

        if cosmo.sigma8 is None:
            raise ValueError("sigma8 must be provided to use the MiraTitan mass function emulator, as in CCL")
        h2 = cosmo.h**2
        return jnp.stack([omega_x(cosmo, 1.0, "matter") * h2, cosmo.omega_b,
                          omega_x(cosmo, 1.0, "neutrinos_massive") * h2, cosmo.n_s, cosmo.h, cosmo.sigma8,
                          cosmo.w0, (-cosmo.w0 - cosmo.wa) ** 0.25])

    def _check(self, x, z):
        try:
            values, z = np.asarray(x, dtype=float), float(z)
        except Exception:                                      # traced: nothing to check
            return
        for (name, low, high), value in zip(LIMITS, values):
            if not low <= value <= high:
                raise ValueError(f"{name} is {value:.4g} but must be between {low} and {high} for "
                                 "MassFuncBocquet20")
        if not 0.0 <= z <= REDSHIFTS[0] * (1 + 1e-12):
            raise ValueError(f"MassFuncBocquet20 is defined for 0 <= z <= 2.02, not z = {z:.4g}")

    def _ln_hmf_grid(self, x):
        """ln(dn/dlnM) on (the emulator's redshifts, increasing; LOG10_M), (h/Mpc)^3; ln of the smallest float
        beyond each redshift's masses, as the reference."""
        lows = np.array([low for _, low, _ in LIMITS])
        x_std = (x - lows) / (np.array([high for _, _, high in LIMITS]) - lows)
        rows = []
        for block in self.emulator.blocks:
            log_corr = 4 * jnp.sum((x_std[None, None, :] - self.emulator.design[None, :, :]) ** 2
                                   * block.log_rho[:, None, :], axis=-1)            # (n_pc, n_data)
            weights = jnp.sum(jnp.exp(log_corr) / block.prec[:, None] * block.basis, axis=-1)
            ln_hmf = (weights * block.gp_std + block.gp_mean) @ block.pca_transform + block.pca_mean
            pad = np.full(len(LOG10_M) - len(block.pca_mean), np.log(np.nextafter(0, 1)))
            rows.append(jnp.concatenate([ln_hmf, pad]))
        return jnp.stack(rows[::-1])                                                  # z increasing

    def _ln_hmf(self, grid, z, log10_m):
        """Bilinear interpolation of the grid at one z and at log10 M (masses inside the grid)."""
        z_up = REDSHIFTS[::-1]
        weights = jnp.interp(z, z_up, jnp.arange(len(z_up), dtype=float))
        low = jnp.clip(jnp.floor(weights).astype(int), 0, len(z_up) - 2)
        t = weights - low
        row = grid[low] * (1 - t) + grid[low + 1] * t
        return jnp.interp(log10_m, LOG10_M, row)

    def __call__(self, cosmo, M, a):  # noqa: N803 (CCL's names)
        x = self.parameters(cosmo)
        z = 1 / jnp.asarray(a, dtype=float) - 1
        self._check(x, z)
        grid = self._ln_hmf_grid(x)
        m = jnp.atleast_1d(jnp.asarray(M, dtype=float))
        log10_mh = jnp.log10(m * cosmo.h)
        anchors = self._ln_hmf(grid, z, jnp.array([13.0, 13.1]))
        slope = (anchors[1] - anchors[0]) / 0.1                                   # d ln n / d log10 M
        inside = self._ln_hmf(grid, z, jnp.clip(log10_mh, 13.0, 16.0))
        below = anchors[0] + slope * (log10_mh - 13.0)
        ln_n = jnp.where(log10_mh < 13.0, below, inside)
        hmf = jnp.where(log10_mh > 16.0, 0.0, jnp.exp(ln_n)) * cosmo.h**3 * np.log(10.0)
        return hmf[0] if jnp.ndim(M) == 0 else hmf
