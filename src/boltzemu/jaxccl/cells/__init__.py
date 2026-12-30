r"""Tracers and their angular power spectra (CCL's tracers and cells), in the Limber approximation.

`l_limber` replaces the approximation at low multipoles, for the linear part of the spectrum, by the exact integral
(`jaxccl.nonlimber`).

A tracer holds only arrays: a redshift distribution $n(z)$ and, as needed, the galaxy bias $b(z)$, the
intrinsic-alignment amplitude $A_\mathrm{IA}(z)$ and the magnification bias $s(z)$, each on the tracer's own
redshifts. The kernels are built inside `angular_cl` from the cosmology, so derivatives reach every parameter: the
cosmological ones and the arrays of the tracers, $n(z)$ itself included.

**The Limber approximation.** With $\chi$ the comoving distance, $r(\chi)$ the transverse one and $\nu = \ell + 1/2$,

$$
C_\ell^{ij} = \sum_{a \in i,\, b \in j} f_\ell^a f_\ell^b \int \frac{d\chi}{r^2(\chi)}\, W_a(\chi)\, W_b(\chi)\,
P_{ab}\left(\frac{\nu}{r(\chi)}, z(\chi)\right),
$$

summed over the terms $a$ of tracer $i$ and $b$ of tracer $j$. Following CCL's conventions ($n$ normalised to unit
integral in $z$, $H$ in $\mathrm{Mpc}^{-1}$, $c = 1$):

| Term | $W(\chi)$ | $f_\ell$ |
|---|---|---|
| Galaxy density | $b(z)\, n(z)\, H(z)$ | $1$ |
| Magnification | $q[n (5s - 2)](\chi)$ | $\ell(\ell + 1)/\nu^2$ |
| Cosmic shear | $q[n](\chi)$ | $\sqrt{(\ell + 2)!/(\ell - 2)!}\,/\nu^2$ |
| Intrinsic alignments (NLA) | $-A_\mathrm{IA}(z)\, C_1 \rho_\mathrm{crit} \Omega_m\, n(z) H(z) / D(z)$ | as for shear |
| CMB lensing | $\frac{3}{2} H_0^2 \Omega_m \frac{r}{a} \frac{r(\chi_s - \chi)}{r(\chi_s)}$ | $\ell(\ell + 1)/\nu^2$ |
| ISW (K), $z \le z_\mathrm{max}$ | $3 T_\mathrm{CMB} H_0^3 \Omega_{cb} E(z)\, r^2 [1 - f(z)]$ | $1/\nu^2$ |
| tSZ, CIB (`ZPower`) | $A (1 + z)^{-\alpha}$, $z_\mathrm{min} \le z \le z_\mathrm{max}$ | $1$ |

with the lensing efficiency

$$
q[w](\chi) = \frac{3}{2} H_0^2 \Omega_m \frac{r(\chi)}{a} \int_z^\infty dz'\, w(z')
\frac{r(\chi' - \chi)}{r(\chi')},
$$

$\Omega_m$ including the massive neutrinos and $D$ normalised today. In a curved universe the lensing and ISW
kernels carry a further $k^2/(k^2 - 3K)$, from the Poisson equation.

**Redshift-space distortions** (galaxy density only) add $-f(z)\, n(z) H(z)\, j_\ell''$. In the Limber
approximation $j_\ell''$ is expanded into $j_{\ell-2}$, $j_\ell$ and $j_{\ell+2}$ (an exact recurrence), each
evaluated at its own distance $\chi (\nu + 2i)/\nu$, $i = -1, 0, 1$ (Padmanabhan et al. 2007), with the growth
ratio $D(z')/D(z)$ between the shifted and the central redshift.

**Spectra.** Galaxy density and RSD follow `cosmo.matter`: all matter ($P_m$) by default, as in CCL, or cold dark matter
and baryons ($P_{cb}$) with `matter="cb"`; lensing, magnification and intrinsic alignments trace all matter; cross terms
use $\sqrt{P_{cb} P_m}$, exact in linear theory. Without massive neutrinos the two are the same, and only $P_m$ is
computed; with them, only the spectra the tracers use. $P$ is the cosmology's nonlinear spectrum
(`matter_power_spectrum`, halofit by default) unless `nonlinear=False`, or a spectrum of one's own passed as `power`
(CCL's `p_of_k_a`): a `Pk2D`, or any function `(k, a, cosmo) -> P(k, a)` with CCL's shapes. It is called with the
cosmology of each spectrum used, `cosmo.with_matter("cb")` or `("total")`, so it can tell them apart; the baryon models
of `jaxccl.baryons` are such functions. The tSZ and CIB spectra (electron pressure, CIB emissivity) are the one passed
as `power=`, a halo-model `HaloModelPk2D` from `bp.halos`. In $\mu$-$\Sigma$ modified gravity the lensing kernels
(shear, magnification, CMB lensing) are multiplied by $1 + \Sigma(a)$.

**The ISW kernel** is in kelvin, from the linear Poisson equation and scale-independent growth, as in CCL. $f$ is
the growth rate of all matter, massive neutrinos included: on the very large scales of the ISW the neutrinos
cluster with the rest of the matter.

**The redshift grid** has `LIMBER.n_z` redshifts from `LIMBER.z_min` to the largest redshift of the tracers' $n(z)$
(concrete arrays, so that the grid is known when the function is compiled). For CMB lensing and the ISW it continues
past the galaxies with `LIMBER.n_z_high` redshifts uniform in $\ln(1 + z)$. Above `LIMBER.z_power` $= 10$, where
the emulator ends, the spectrum follows the growth factor,

$$
P(k, z) = P(k, 10) \left[\frac{D(z)}{D(10)}\right]^2,
$$

since structure there is linear; and a power function of one's
own is only ever called at $z \le 10$. $D$ is CCL's growth factor, the only one boltzemu has, as CCL extrapolates.
"""

import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import LIMBER, NONLIMBER
from boltzemu.jaxccl import nonlimber
from boltzemu.jaxccl.cells.grid import K_LIMBER, _extent, _Grid, _on_grid, grid_redshifts, limber_grid  # noqa: F401
from boltzemu.jaxccl.cells.kernels import (  # noqa: F401
    _CCL_KERNEL_IS_NZ_H,
    _custom_kernel,
    _first_derivative,
    _isw_prefactor,
    _lensing_kernel,
    _magnification_prefactor,
    _mean_a,
    _normalised,
    _plane_kernel,
    _second_derivative,
    _shear_prefactor,
    _unit_prefactor,
    avg_weighted_a,
    density_kernel,
    effective_kernel,
    kappa_kernel,
    lensing_kernel,
    tracer_terms,
)
from boltzemu.jaxccl.cells.tracers import (  # noqa: F401
    ISW,
    CMBLensing,
    NumberCounts,
    Tracer,
    WeakLensing,
    ZPower,
    _Averaged,
    _extrapolated,
    _kernel_range,
    _Term,
)
from boltzemu.jaxccl.pk2d import of_scale_factors


def default_power(nonlinear=True):
    """The spectrum `angular_cl` uses unless told otherwise, as CCL's `(k, a, cosmo)`: halofit, or the linear
    spectrum."""
    if nonlinear:
        return lambda k, a, cosmo: cosmo.nonlin_matter_power(k, a)
    return lambda k, a, cosmo: cosmo.linear_matter_power(k, a)


def _at_redshifts(power, cosmo, k, z):
    """A spectrum `(k, a, cosmo)` at redshifts z: shape (n_z, *k.shape)."""
    return of_scale_factors(power, cosmo, k, 1 / (1 + jnp.atleast_1d(z)))


def _species(cosmo, terms):
    """The spectra the terms use, `"cb"` and/or `"total"`: only `"total"` without massive neutrinos, where the two are
    the same (a spectrum that exists only for all matter, such as HMcode's, then serves every term)."""
    if cosmo.n_massive_nu == 0:
        return ("total",)
    used = {term[3] for tracer in terms for term in tracer}
    return tuple(matter for matter in ("cb", "total") if matter in used)


def _power_tables(cosmo, grid, power, z, species):
    """(ln |P|, sign of P) on (z grid, K_LIMBER) for each spectrum in species (_species), the same table under both
    names without massive neutrinos. power is called at z <= LIMBER.z_power only; above, P(k, LIMBER.z_power) is
    scaled by the growth factor squared (module docstring)."""
    n_low = int(np.sum(z <= LIMBER.z_power))
    tables = {}
    for matter in species:
        species = cosmo.with_matter(matter)
        if n_low == len(z):
            values = _at_redshifts(power, species, K_LIMBER, grid.z)
            tables[matter] = jnp.log(jnp.abs(values)), jnp.sign(values)
            continue
        values = _at_redshifts(power, species, K_LIMBER, grid.z[:n_low])
        last = _at_redshifts(power, species, K_LIMBER, jnp.array([LIMBER.z_power]))
        low, edge = jnp.log(jnp.abs(values)), jnp.log(jnp.abs(last))[0]
        z_high = jnp.concatenate([jnp.array([LIMBER.z_power]), grid.z[n_low:]])
        d = species._growth(z_high)  # CCL's growth, as CCL extrapolates
        high = edge[None, :] + 2 * jnp.log(d[1:] / d[0])[:, None]
        signs = jnp.concatenate([jnp.sign(values), jnp.broadcast_to(jnp.sign(last), high.shape)])
        tables[matter] = jnp.concatenate([low, high]), signs
    if cosmo.n_massive_nu == 0:
        tables["cb"] = tables["total"]
    return tables


def _power_at(tables, ell, grid):
    """(|P|, sign) at (nu / chi_j, z_j) from the (ln |P|, sign) tables, each of shape (n_ell, n_z)."""
    ln_k = jnp.log((ell[:, None] + 0.5) / grid.distance[None, :])

    def at(table):
        return jax.vmap(lambda column, row: jnp.interp(column, jnp.log(K_LIMBER), row), in_axes=(1, 0), out_axes=1)(
            ln_k, table
        )

    return jnp.exp(at(tables[0])), at(tables[1])


_POTENTIALS = ("shear", "magnification", "cmb_lensing", "isw")


def _poisson(kind, ell, grid):
    """For the kernels of the potential (lensing, ISW), k^2 / (k^2 - 3 K): the Poisson equation in a curved
    universe, at k = nu / r. 1 if flat, and for the other kernels."""
    if grid.curvature is None or kind not in _POTENTIALS:
        return 1.0
    k2 = ((ell[:, None] + 0.5) / grid.distance[None, :]) ** 2
    return k2 / (k2 - 3 * grid.curvature)


def _limber(terms, tables, ell, grid):
    """The Limber integral for every pair of tracers: shape (n_tracers, n_tracers, n_ell). terms: tracer_terms of
    each tracer; tables: _power_tables. All the terms at once: each kernel carries sqrt|P| of its spectrum."""
    at = {species: _power_at(table, ell, grid) for species, table in tables.items()}
    root = {species: jnp.sqrt(at[species][0]) for species in at}
    sign = at["cb" if "cb" in at else "total"][1]  # the same for both spectra
    kernels = jnp.stack(
        [
            prefactor(ell)[:, None]
            * effective_kernel(kind, kernel, ell, grid)
            * root[species]
            * _poisson(kind, ell, grid)
            for tracer in terms
            for kind, kernel, prefactor, species in tracer
        ]
    )  # (n_terms, n_ell, n_z)
    steps = jnp.diff(grid.z)
    trapezoid = 0.5 * (jnp.pad(steps, (0, 1)) + jnp.pad(steps, (1, 0)))
    weight = trapezoid / (grid.hubble * grid.distance**2) * sign  # dchi / r^2 = dz / (H r^2), sign of P
    pairs = jnp.einsum("alz,blz,lz->abl", kernels, kernels, weight)
    owner = jnp.asarray(np.repeat(np.eye(len(terms)), [len(tracer) for tracer in terms], axis=1))
    return jnp.einsum("ia,jb,abl->ijl", owner, owner, pairs)


_BESSEL = {"density": nonlimber.DENSITY, "z_power": nonlimber.DENSITY, "rsd": nonlimber.RSD}  # others: LENSING


def _exact(cosmo, terms, tables, ell, grid, power):
    """The exact integral of the linear spectrum (nonlimber) for every pair: tables and power are those of the
    linear spectrum."""
    ln_k = jnp.log(K_LIMBER)
    species = _species(cosmo, terms)
    growth = {s: nonlimber.growth_on_chi(ln_k, tables[s][0], grid.chi) for s in species}
    today = {s: _at_redshifts(power, cosmo.with_matter(s), jnp.asarray(nonlimber.K), grid.z[:1])[0] for s in species}
    if cosmo.n_massive_nu == 0:
        growth["cb"], today["cb"] = growth["total"], today["total"]

    def exact_term(kind, kernel, prefactor, matter):
        if kind == "custom":
            return custom_term(*kernel, prefactor, matter)
        bessel = _BESSEL.get(kind, nonlimber.LENSING)
        if bessel == nonlimber.LENSING:  # Limber's prefactors carry 1 / nu^2, from 1 / (k chi)^2
            return bessel, kernel, prefactor(jnp.asarray(ell)) * (ell + 0.5) ** 2, matter
        if bessel == nonlimber.RSD:  # the kernel carries f D: W = -f n H
            return bessel, -kernel / grid.growth, prefactor(jnp.asarray(ell)), matter
        return bessel, kernel, prefactor(jnp.asarray(ell)), matter

    def custom_term(term, radial, prefactor, matter):
        bessel = {-1: nonlimber.LENSING, 0: nonlimber.DENSITY, 1: nonlimber.FIRST_DERIVATIVE, 2: nonlimber.RSD}[
            term.der_bessel
        ]
        factor = prefactor(jnp.asarray(ell)) * ((ell + 0.5) ** 2 if term.der_bessel == -1 else 1.0)
        a = 1 / (1 + grid.z)
        if not term.depends_on_k:
            return bessel, radial * term.transfer(jnp.zeros_like(grid.z), a), factor, matter
        # CCL's approximation for T(k, a): T(k_low, a) under the transform over chi, T(k, a_mean) / T(k_low, a_mean)
        # after it, with a_mean the term's kernel-weighted scale factor; exact when T separates in k and a
        low = jnp.log(NONLIMBER.k_low_transfer)
        a_mean = _mean_a(a, radial)
        in_k = term.transfer(jnp.log(jnp.asarray(nonlimber.K)), a_mean) / term.transfer(low, a_mean)
        return bessel, radial * term.transfer(jnp.full_like(grid.z, low), a), factor, matter, in_k

    exact_terms = [[exact_term(*term) for term in tracer] for tracer in terms]
    return nonlimber.linear_cl(ell, grid.chi, exact_terms, growth, today)


def angular_cl_matrix(cosmo, tracers, ell, nonlinear=True, power=None, l_limber=-1, power_linear=None):
    r"""The angular power spectra of every pair of tracers, at once.

    Args:
        cosmo: The Cosmology.
        tracers: A list of tracers (WeakLensing, NumberCounts, CMBLensing, ISW, ZPower, Tracer).
        ell: Multipoles.
        nonlinear: Halofit (True) or the linear spectrum (False), unless power is given.
        power: A spectrum of one's own in place of either (CCL's `p_of_k_a`): a `Pk2D`, or any function
            `(k, a, cosmo) -> P(k, a)` with CCL's shapes.
        l_limber: For $\ell \le$ `l_limber` the linear part of the spectrum is integrated without the Limber
            approximation
            (jaxccl.nonlimber), and ell must be concrete; -1: Limber everywhere. In a curved universe, as in CCL, the
            Bessel functions are those of flat space, $j_\ell(k\chi)$.
        power_linear: That linear part: the linear matter spectrum, unless power is given (then it is required: what
            power tends to on large scales).

    Returns:
        $C_\ell$, of shape (n_tracers, n_tracers, n_ell), symmetric.

    Notes:
        In the Limber approximation (module docstring),

        $$
        C_\ell^{ij} = \sum_{a \in i,\, b \in j} f_\ell^a f_\ell^b \int \frac{d\chi}{r^2(\chi)}\, W_a(\chi) W_b(\chi)\,
        P_{ab}\left(\frac{\ell + 1/2}{r(\chi)}, z(\chi)\right).
        $$
    """
    cosmo = cosmo.solve_growth()  # once, for the kernels and every spectrum
    z = grid_redshifts(tracers)
    grid = limber_grid(cosmo, z)
    chosen = default_power(nonlinear) if power is None else power
    terms = [tracer_terms(t, grid, cosmo) for t in tracers]
    species = _species(cosmo, terms)
    tables = _power_tables(cosmo, grid, chosen, z, species)
    limber = _limber(terms, tables, jnp.asarray(ell, dtype=float), grid)
    if l_limber < 0:
        return limber
    if power is not None and power_linear is None:
        raise ValueError(
            "without Limber, a spectrum of one's own needs its linear part too (p_of_k_a_lin): what it "
            "tends to on large scales, for example its two-halo term"
        )
    if isinstance(ell, jax.core.Tracer):
        raise ValueError("without Limber, ell must be known when compiling: do not pass it as a traced argument")
    ell = np.asarray(ell, dtype=float)
    low = np.flatnonzero(ell <= l_limber)
    if len(low) == 0:
        return limber
    linear = default_power(False) if power_linear is None else power_linear
    same = power is None and not nonlinear
    linear_tables = tables if same else _power_tables(cosmo, grid, linear, z, species)
    correction = _exact(cosmo, terms, linear_tables, ell[low], grid, linear) - _limber(
        terms, linear_tables, jnp.asarray(ell[low]), grid
    )
    return limber.at[..., low].add(correction)


def angular_cl(cosmo, tracer1, tracer2, ell, nonlinear=True, power=None, l_limber=-1, power_linear=None):
    r"""The angular power spectrum of two tracers; the options are those of `angular_cl_matrix`.

    Returns:
        $C_\ell$, of shape (n_ell,).
    """
    return angular_cl_matrix(cosmo, [tracer1, tracer2], ell, nonlinear, power, l_limber, power_linear)[0, 1]
