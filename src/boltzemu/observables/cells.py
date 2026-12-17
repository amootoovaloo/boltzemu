"""Tracers and their angular power spectra in the Limber approximation (CCL's tracers and cells).

A tracer holds only arrays: a redshift distribution n(z) and, as needed, galaxy bias b(z), intrinsic-
alignment amplitude A_IA(z) and magnification bias s(z), each on the tracer's own z array. Kernels
are built inside angular_cl from the cosmology, so derivatives reach every parameter: cosmological
ones and the arrays of the tracers (bias, A_IA, s, n(z) itself).

With chi the comoving distance and nu = ell + 1/2, the Limber approximation reads

    C_ell^{ij} = sum over the terms a of tracer i and b of tracer j of
                 f_ell^a f_ell^b int dchi / chi^2  W_a(chi) W_b(chi)  P_ab(nu / chi, z(chi)),

with, following CCL's conventions (n normalised to unit integral in z, H in 1/Mpc, c = 1):

    galaxy density      W = b(z) n(z) H(z)                                    f_ell = 1
    magnification       W = q[n (5 s - 2)](chi)                               f_ell = ell (ell + 1) / nu^2
    cosmic shear        W = q[n](chi)                                         f_ell = sqrt((ell+2)!/(ell-2)!) / nu^2
    intrinsic align.    W = -A_IA(z) C1 rho_crit Omega_m / D(z) n(z) H(z)     f_ell = as for shear  (NLA)
    q[w](chi) = (3/2) H0^2 Omega_m (chi / a) int_z^inf dz' w(z') (1 - chi / chi(z')),

Omega_m including the massive neutrinos and D normalised today. Redshift-space distortions (galaxy
density only) add -f(z) n(z) H(z) j_ell''; in the Limber approximation j_ell'' is expanded into
j_{ell-2}, j_ell and j_{ell+2} (an exact recurrence), each evaluated at its own distance
chi (nu + 2i) / nu, i = -1, 0, 1 (Padmanabhan et al. 2007), with the growth ratio D(z') / D(z) between
the shifted and the central redshift.

Spectra: galaxy density and RSD trace cold dark matter and baryons (P_cb); lensing, magnification and
intrinsic alignments trace all matter (P_m); cross terms use sqrt(P_cb P_m), exact in linear theory.
Without massive neutrinos the two are the same. P is nonlinear (halofit) unless nonlinear=False, or
any function power(cosmo, k, z) -> P of shape (n_z, n_k) (CCL's p_of_k_a): it is called with the
cosmology of each spectrum (cosmo.with_matter("cb") and ("total")), so it can tell them apart; the
baryon models of boltzemu.observables.baryons are such functions. The
integral runs over CELL_N_Z redshifts from CELL_Z_MIN to the largest redshift of the tracers' n(z)
(concrete arrays, so that the grid is known when the function is compiled).
"""

from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import CELL_K_MAX, CELL_K_MIN, CELL_N_K, CELL_N_Z, CELL_Z_MIN, IA_C1_RHO_CRIT
from boltzemu.observables import distances

_K = jnp.logspace(np.log10(CELL_K_MIN), np.log10(CELL_K_MAX), CELL_N_K)


class WeakLensing(eqx.Module):
    """Cosmic shear of sources with redshift distribution nz(z); optional NLA intrinsic alignments
    with amplitude ia_amplitude(z), on the same z array."""

    z: jax.Array
    nz: jax.Array
    ia_amplitude: Optional[jax.Array] = None


class NumberCounts(eqx.Module):
    """Galaxy clustering of a sample with redshift distribution nz(z) and linear bias bias(z); optional
    magnification bias magnification(z) = s(z) = d log10 N / dm, and redshift-space distortions."""

    z: jax.Array
    nz: jax.Array
    bias: jax.Array
    magnification: Optional[jax.Array] = None
    rsd: bool = eqx.field(static=True, default=False)


class _Grid(eqx.Module):
    """Everything the kernels need on the redshift grid of the Limber integral."""

    z: jax.Array
    chi: jax.Array
    hubble: jax.Array           # H(z) in 1/Mpc
    growth: jax.Array           # D(z) / D(0)
    rate: jax.Array             # f(z) = d ln D / d ln a
    omega_m: jax.Array          # Omega_m today, with the massive neutrinos
    h0: jax.Array               # H0 in 1/Mpc


def _grid(cosmo, z_max):
    z = jnp.linspace(CELL_Z_MIN, z_max, CELL_N_Z)
    a = 1 / (1 + z)
    d = cosmo.growth_factor(jnp.concatenate([jnp.zeros(1), z]))
    growth = d[1:] / d[0]
    omega_m = cosmo.omega_m + (cosmo.expansion.omega_nu(1.0) if cosmo.n_massive_nu else 0.0)
    return _Grid(z=z, chi=distances.comoving_radial_distance(cosmo, a),
                 hubble=cosmo.H0 * distances.h_over_h0(cosmo, a), growth=growth,
                 rate=jnp.gradient(jnp.log(growth), -jnp.log(1 + z)),     # d ln D / d ln a
                 omega_m=jnp.asarray(omega_m), h0=jnp.asarray(cosmo.H0))


def _on_grid(z, values, grid):
    return jnp.interp(grid.z, jnp.asarray(z, dtype=float), jnp.asarray(values, dtype=float), left=0.0, right=0.0)


def _normalised(tracer, grid):
    nz = _on_grid(tracer.z, tracer.nz, grid)
    return nz / jnp.trapezoid(nz, grid.z)


def _lensing_kernel(weight, grid):
    """q[w](chi_i) = (3/2) H0^2 Omega_m (chi_i / a_i) int_{z_i} dz' w(z') (1 - chi_i / chi(z'))."""
    efficiency = jnp.where(grid.chi[None, :] >= grid.chi[:, None], 1 - grid.chi[:, None] / grid.chi[None, :], 0.0)
    integral = jnp.trapezoid(efficiency * weight[None, :], grid.z, axis=1)
    return 1.5 * grid.h0**2 * grid.omega_m * grid.chi * (1 + grid.z) * integral


def _shear_prefactor(ell):
    return jnp.sqrt(jnp.clip((ell + 2) * (ell + 1) * ell * (ell - 1), 0.0)) / (ell + 0.5) ** 2


def _magnification_prefactor(ell):
    return ell * (ell + 1) / (ell + 0.5) ** 2


def _unit_prefactor(ell):
    return jnp.ones_like(ell)


def _terms(tracer, grid):
    """(kind, W on the grid, ell prefactor function, spectrum) for each term of a tracer."""
    nz = _normalised(tracer, grid)
    if isinstance(tracer, WeakLensing):
        terms = [("shear", _lensing_kernel(nz, grid), _shear_prefactor, "total")]
        if tracer.ia_amplitude is not None:
            amplitude = _on_grid(tracer.z, tracer.ia_amplitude, grid)
            kernel = -amplitude * IA_C1_RHO_CRIT * grid.omega_m / grid.growth * nz * grid.hubble
            terms.append(("ia", kernel, _shear_prefactor, "total"))
        return terms
    if isinstance(tracer, NumberCounts):
        bias = _on_grid(tracer.z, tracer.bias, grid)
        terms = [("density", bias * nz * grid.hubble, _unit_prefactor, "cb")]
        if tracer.rsd:
            terms.append(("rsd", grid.rate * grid.growth * nz * grid.hubble, _unit_prefactor, "cb"))
        if tracer.magnification is not None:
            s = _on_grid(tracer.z, tracer.magnification, grid)
            terms.append(("magnification", _lensing_kernel(nz * (5 * s - 2), grid), _magnification_prefactor, "total"))
        return terms
    raise TypeError(f"unknown tracer {type(tracer).__name__}")


def _effective_kernel(kind, kernel, ell, grid):
    """W_a at (ell, chi_j), shape (n_ell, n_z). For RSD, the Limber form of -f n H j_ell'' (module
    docstring); its kernel carries f D, divided here by the D of the central redshift."""
    if kind != "rsd":
        return jnp.broadcast_to(kernel, (len(ell), len(grid.z)))
    nu = ell[:, None] + 0.5
    ell_col = ell[:, None]

    def kernel_at(factor):
        """The kernel at chi * factor (zero outside the grid)."""
        return jnp.interp(grid.chi[None, :] * factor, grid.chi, kernel, left=0.0, right=0.0)

    lower = (ell_col * (ell_col - 1) / ((2 * ell_col - 1) * (2 * ell_col + 1))
             * jnp.sqrt(nu / jnp.clip(nu - 2, 0.5)) * kernel_at((nu - 2) / nu))
    centre = (2 * ell_col**2 + 2 * ell_col - 1) / ((2 * ell_col - 1) * (2 * ell_col + 3)) * kernel_at(1.0)
    upper = ((ell_col + 1) * (ell_col + 2) / ((2 * ell_col + 1) * (2 * ell_col + 3))
             * jnp.sqrt(nu / (nu + 2)) * kernel_at((nu + 2) / nu))
    lower = jnp.where(ell_col >= 2, lower, 0.0)
    return -(lower - centre + upper) / grid.growth[None, :]


def default_power(nonlinear=True):
    """The spectrum angular_cl uses unless told otherwise: halofit, or the linear spectrum."""
    if nonlinear:
        return lambda cosmo, k, z: cosmo.nonlinear_power(k, z)
    return lambda cosmo, k, z: cosmo.linear_power(k, z)


def _power_tables(cosmo, grid, power):
    """ln P on (z grid, _K) for each spectrum needed: "cb" and "total"."""
    tables = {}
    for matter in ("cb", "total"):
        tables[matter] = jnp.log(power(cosmo.with_matter(matter), _K, grid.z))
    if cosmo.n_massive_nu == 0:
        tables["total"] = tables["cb"]
    return tables


def _power_at(table, ell, grid):
    """P(nu / chi_j, z_j) from a ln P table, shape (n_ell, n_z)."""
    ln_k = jnp.log((ell[:, None] + 0.5) / grid.chi[None, :])
    return jnp.exp(jax.vmap(lambda column, row: jnp.interp(column, jnp.log(_K), row), in_axes=(1, 0), out_axes=1)(
        ln_k, table))


def angular_cl_matrix(cosmo, tracers, ell, nonlinear=True, power=None):
    """C_ell for every pair of tracers: shape (n_tracers, n_tracers, n_ell), symmetric. power: a function
    (cosmo, k, z) -> P(k, z) of shape (n_z, n_k) in place of halofit (nonlinear) or the linear spectrum."""
    ell = jnp.asarray(ell, dtype=float)
    z_max = max(float(np.max(np.asarray(t.z))) for t in tracers)
    grid = _grid(cosmo, z_max)
    tables = _power_tables(cosmo, grid, default_power(nonlinear) if power is None else power)
    power = {(s1, s2): None for s1 in ("cb", "total") for s2 in ("cb", "total")}
    for key in power:
        power[key] = jnp.sqrt(_power_at(tables[key[0]], ell, grid) * _power_at(tables[key[1]], ell, grid))
    terms = [[(prefactor(ell)[:, None] * _effective_kernel(kind, kernel, ell, grid), species)
              for kind, kernel, prefactor, species in _terms(t, grid)] for t in tracers]
    weight = 1 / (grid.hubble * grid.chi**2)                                # dchi / chi^2 = dz / (H chi^2)
    n = len(tracers)
    rows = []
    for i in range(n):
        row = []
        for j in range(n):
            if j < i:
                row.append(None)
                continue
            total = 0.0
            for w1, s1 in terms[i]:
                for w2, s2 in terms[j]:
                    total = total + jnp.trapezoid(w1 * w2 * power[(s1, s2)] * weight[None, :], grid.z, axis=1)
            row.append(total)
        rows.append(row)
    full = [[rows[i][j] if j >= i else rows[j][i] for j in range(n)] for i in range(n)]
    return jnp.stack([jnp.stack(r) for r in full])


def angular_cl(cosmo, tracer1, tracer2, ell, nonlinear=True, power=None):
    """C_ell of two tracers (Limber), shape (n_ell,). power: as for angular_cl_matrix."""
    return angular_cl_matrix(cosmo, [tracer1, tracer2], ell, nonlinear, power)[0, 1]
