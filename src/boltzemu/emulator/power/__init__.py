r"""Emulators of the matter power spectrum itself, linear or nonlinear, trained from arrays from any source (CLASS,
CAMB, simulations): a table emulator (`core.table`) of $\ln P$ on a $(z, k)$ grid.

```python
emu = bp.emulator.train("linear_power", inputs={"omega_cdm": oc, "h": h, "sigma8": s8},
                        k=k, z=z, values=p)    # p: (n_samples, n_z, n_k), or (n_samples, n_k) at one z
emu.save("my_runs/plin")
cosmo = bp.Cosmology(..., transfer_function=bp.emulator.load("my_runs/plin"))              # as CCL's transfer_function
cosmo = bp.Cosmology(..., matter_power_spectrum=bp.emulator.load("my_runs/pnl"))  # as CCL's
```

An emulator is a function `(cosmo, k, z) -> P(k, z)`, in $\mathrm{Mpc}^3$ for $k$ in $\mathrm{Mpc}^{-1}$, of shape
(n_z, *k.shape), as a backend; passed as a spectrum of one's own (`p_of_k_a=`), it is called as CCL's spectra,
`(k, a, cosmo)`. Its inputs come from the cosmology (`core.inputs`) and must lie inside its training box. $\ln P$
is interpolated linearly in $\ln k$ and $z$. Beyond the $k$ grid it is extrapolated linearly in $\ln k$ from the
two end points, so that $\sigma_8$ and the Limber integrals, which reach beyond most emulators, stay defined; $z$
must lie inside the $z$ grid. It is stored as one folder: `network.eqx`, `pca.npz` (with the grids) and
`description.json`.
"""

from boltzemu.emulator.power.emulator import KINDS, PowerEmulator, train

__all__ = ["KINDS", "PowerEmulator", "train"]
