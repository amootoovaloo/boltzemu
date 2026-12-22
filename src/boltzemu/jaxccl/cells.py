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

**Spectra.** Galaxy density and RSD trace cold dark matter and baryons ($P_{cb}$); lensing, magnification and
intrinsic alignments trace all matter ($P_m$); cross terms use $\sqrt{P_{cb} P_m}$, exact in linear theory. Without
massive neutrinos the two are the same. $P$ is nonlinear (halofit) unless `nonlinear=False`, or any function
`power(cosmo, k, z)` of shape (n_z, n_k) (CCL's `p_of_k_a`). It is called with the cosmology of each spectrum,
`cosmo.with_matter("cb")` and `("total")`, so it can tell them apart; the baryon models of `jaxccl.baryons` are such
functions. The tSZ and CIB spectra (electron pressure, CIB emissivity) are the one passed as `power=`, a halo-model
`HaloModelPk2D` from `bp.halos`. In $\mu$-$\Sigma$ modified gravity the lensing kernels (shear, magnification, CMB
lensing) are multiplied by $1 + \Sigma(a)$.

**The ISW kernel** is in kelvin, from the linear Poisson equation and scale-independent growth, as in CCL. $f$ is
the growth rate of all matter, massive neutrinos included: on the very large scales of the ISW the neutrinos
cluster with the rest of the matter.

**The redshift grid** has `LIMBER.n_z` redshifts from `LIMBER.z_min` to the largest redshift of the tracers' $n(z)$
(concrete arrays, so that the grid is known when the function is compiled). For CMB lensing and the ISW it continues
past the galaxies with `LIMBER.n_z_high` redshifts uniform in $\ln(1 + z)$. Above `LIMBER.z_power` $= 10$, where
the emulator ends, $P(k, z) = P(k, 10)\, [D(z)/D(10)]^2$: structure there is linear, and a power function of one's
own is only ever called at $z \le 10$. $D$ is the growth of the spectrum's matter: cold dark matter and baryons for
"cb", all matter for "total" (the neutrinos clustering, as CCL extrapolates).
"""

from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.backends.growth import ode
from boltzemu.constants import LIMBER, PHYSICS
from boltzemu.jaxccl import distances, nonlimber

K_LIMBER = jnp.logspace(np.log10(LIMBER.k_min), np.log10(LIMBER.k_max), LIMBER.n_k)


class WeakLensing(eqx.Module):
    r"""Cosmic shear of sources, with optional intrinsic alignments (NLA).

    Attributes:
        z: Redshifts of the arrays.
        nz: Redshift distribution $n(z)$ (normalised inside).
        ia_amplitude: Intrinsic-alignment amplitude $A_\mathrm{IA}(z)$, or None.
        has_shear: False for the intrinsic alignments only.
        use_A_ia: CCL's name; if False the alignment kernel is $A_\mathrm{IA}(z)\, n(z) H(z)$ itself.
    """

    z: jax.Array
    nz: jax.Array
    ia_amplitude: Optional[jax.Array] = None
    has_shear: bool = eqx.field(static=True, default=True)
    use_A_ia: bool = eqx.field(static=True, default=True)  # noqa: N815 (CCL's name)


class NumberCounts(eqx.Module):
    r"""Galaxy clustering, with optional magnification and redshift-space distortions.

    Attributes:
        z: Redshifts of the arrays.
        nz: Redshift distribution $n(z)$ (normalised inside).
        bias: Linear galaxy bias $b(z)$.
        magnification: Magnification bias $s(z) = d\log_{10} N / dm$, or None.
        rsd: Whether to include redshift-space distortions.
    """

    z: jax.Array
    nz: jax.Array
    bias: jax.Array
    magnification: Optional[jax.Array] = None
    rsd: bool = eqx.field(static=True, default=False)


class CMBLensing(eqx.Module):
    r"""The lensing convergence of the CMB, or of any single source plane.

    Attributes:
        z_source: Redshift of the source plane, $z_s$.
    """

    z_source: float = eqx.field(static=True, default=LIMBER.z_cmb_source)


class ISW(eqx.Module):
    r"""The integrated Sachs-Wolfe temperature anisotropy, in kelvin.

    Attributes:
        z_max: Largest redshift of the structure that contributes.
    """

    z_max: float = eqx.field(static=True, default=LIMBER.isw_z_max)


class ZPower(eqx.Module):
    r"""A tracer with the radial kernel $W = A (1 + z)^{-\alpha}$ for $z_\mathrm{min} \le z \le z_\mathrm{max}$.

    CCL's `Tracer.from_z_power`. The thermal SZ effect ($A = \sigma_T / m_e c^2$, with the electron-pressure
    spectrum) and the CIB ($A = 1$, with the emissivity spectrum) are of this form (`tSZTracer`, `CIBTracer`). Its
    spectrum is the one passed to `angular_cl` (`power=`, `p_of_k_a=`), typically a halo-model `HaloModelPk2D`.

    Attributes:
        amplitude: $A$.
        alpha: $\alpha$.
        z_min: Smallest redshift.
        z_max: Largest redshift.
    """

    amplitude: float = 1.0
    alpha: float = eqx.field(static=True, default=1.0)
    z_min: float = eqx.field(static=True, default=0.0)
    z_max: float = eqx.field(static=True, default=6.0)


def _extent(tracer):
    """The largest redshift a tracer reaches."""
    if isinstance(tracer, CMBLensing):
        return tracer.z_source
    if isinstance(tracer, (ISW, ZPower)):
        return tracer.z_max
    return float(np.max(np.asarray(tracer.z)))


def grid_redshifts(tracers, nearby=False):
    r"""The redshifts of the Limber integral (numpy, known when compiling).

    Uniform up to the galaxies, then uniform in $\ln(1 + z)$ up to the farthest tracer. With a `ZPower` tracer, whose
    kernel does not vanish at $z = 0$ (nearby halos dominate its low multipoles), log-spaced below `LIMBER.z_low`,
    and with its `z_min` and `z_max`. With `nearby`, log-spaced there for any tracer, as the covariances need.
    """
    galaxies = [_extent(t) for t in tracers if not isinstance(t, (CMBLensing, ISW, ZPower))]
    z_far = max(_extent(t) for t in tracers)
    z_near = max(galaxies) if galaxies else min(z_far, 3.0)
    z = np.linspace(LIMBER.z_min, z_near, LIMBER.n_z)
    if z_far > z_near:
        z = np.concatenate([z, np.expm1(np.linspace(np.log1p(z_near), np.log1p(z_far), LIMBER.n_z_high + 1))[1:]])
    steps = [t for t in tracers if isinstance(t, ZPower)]
    if steps or nearby:
        low = np.geomspace(LIMBER.z_min_low, LIMBER.z_low, LIMBER.n_z_low)
        edges = [edge * (1 + shift) for t in steps for edge in (t.z_min, t.z_max) for shift in (-1e-9, 0.0, 1e-9)]
        z = np.concatenate([low, z[z > LIMBER.z_low], [e for e in edges if LIMBER.z_min_low < e <= z_far]])
        z = np.unique(z[z <= z_far])
    return z


class _Grid(eqx.Module):
    """Everything the kernels need on the redshift grid of the Limber integral."""

    z: jax.Array
    chi: jax.Array
    hubble: jax.Array           # H(z) in 1/Mpc
    growth: jax.Array           # D(z) / D(0)
    rate: jax.Array             # f(z) = d ln D / d ln a
    omega_m: jax.Array          # Omega_m today, with the massive neutrinos
    h0: jax.Array               # H0 in 1/Mpc
    distance: jax.Array = None  # r(chi), the transverse comoving distance (chi if flat)
    curvature: jax.Array = None  # K = -Omega_k H0^2 in 1/Mpc^2; None if flat

    def transverse(self, chi):
        """r(chi) for any radial distance (distances.transverse_distance)."""
        if self.curvature is None:
            return chi
        return chi * distances._sin_ratio(self.curvature * chi**2)


def limber_grid(cosmo, z):
    z = jnp.asarray(z)
    a = 1 / (1 + z)
    d = cosmo.growth_factor(jnp.concatenate([jnp.zeros(1), z]))
    growth = d[1:] / d[0]
    omega_m = cosmo.omega_m + (cosmo.expansion.omega_nu(1.0) if cosmo.n_massive_nu else 0.0)
    chi = distances.comoving_radial_distance(cosmo, a)
    curvature = None if cosmo.is_flat() else jnp.asarray(cosmo.curvature)
    return _Grid(z=z, chi=chi, hubble=cosmo.H0 * distances.h_over_h0(cosmo, a), growth=growth,
                 rate=jnp.gradient(jnp.log(growth), -jnp.log(1 + z)),     # d ln D / d ln a
                 omega_m=jnp.asarray(omega_m), h0=jnp.asarray(cosmo.H0),
                 distance=distances.transverse_distance(cosmo, chi), curvature=curvature)


def _on_grid(z, values, grid):
    return jnp.interp(grid.z, jnp.asarray(z, dtype=float), jnp.asarray(values, dtype=float), left=0.0, right=0.0)


def _normalised(tracer, grid):
    nz = _on_grid(tracer.z, tracer.nz, grid)
    return nz / jnp.trapezoid(nz, grid.z)


def _lensing_kernel(weight, grid):
    """q[w](chi_i) = (3/2) H0^2 Omega_m (r_i / a_i) int_{z_i} dz' w(z') r(chi' - chi_i) / r(chi'), r the transverse
    distance (1 - chi_i / chi' if flat)."""
    behind = grid.chi[None, :] >= grid.chi[:, None]
    if grid.curvature is None:
        efficiency = jnp.where(behind, 1 - grid.chi[:, None] / grid.chi[None, :], 0.0)
    else:
        between = grid.transverse(jnp.clip(grid.chi[None, :] - grid.chi[:, None], 0.0))
        efficiency = jnp.where(behind, between / grid.distance[None, :], 0.0)
    integral = jnp.trapezoid(efficiency * weight[None, :], grid.z, axis=1)
    return 1.5 * grid.h0**2 * grid.omega_m * grid.distance * (1 + grid.z) * integral


def _plane_kernel(tracer, grid, cosmo):
    """The lensing kernel of a source plane: (3/2) H0^2 Omega_m (r / a) r(chi_s - chi) / r(chi_s)."""
    chi_source = distances.comoving_radial_distance(cosmo, 1 / (1 + tracer.z_source))
    efficiency = grid.transverse(jnp.clip(chi_source - grid.chi, 0.0)) / grid.transverse(chi_source)
    return 1.5 * grid.h0**2 * grid.omega_m * grid.distance * (1 + grid.z) * efficiency


def _shear_prefactor(ell):
    return jnp.sqrt(jnp.clip((ell + 2) * (ell + 1) * ell * (ell - 1), 0.0)) / (ell + 0.5) ** 2


def _magnification_prefactor(ell):
    return ell * (ell + 1) / (ell + 0.5) ** 2


def _unit_prefactor(ell):
    return jnp.ones_like(ell)


def _isw_prefactor(ell):
    return 1 / (ell + 0.5) ** 2


def tracer_terms(tracer, grid, cosmo):
    """(kind, W on the grid, ell prefactor function, spectrum) for each term of a tracer."""
    lensing = cosmo.lensing_strength(1 / (1 + grid.z))                          # 1 + Sigma(a); 1 in general relativity
    if isinstance(tracer, CMBLensing):
        return [("cmb_lensing", lensing * _plane_kernel(tracer, grid, cosmo), _magnification_prefactor, "total")]
    if isinstance(tracer, ISW):
        e = grid.hubble / grid.h0
        rate = ode.rate_of_a(1 / (1 + grid.z), cosmo.expansion, clustering="matter")    # neutrinos cluster too
        kernel = 3 * cosmo.T_CMB * grid.h0**3 * cosmo.omega_m * e * grid.distance**2 * (1 - rate)
        return [("isw", jnp.where(grid.z <= tracer.z_max, kernel, 0.0), _isw_prefactor, "total")]
    if isinstance(tracer, ZPower):
        inside = (grid.z >= tracer.z_min) & (grid.z <= tracer.z_max)
        kernel = jnp.where(inside, tracer.amplitude * (1 + grid.z) ** (-tracer.alpha), 0.0)
        return [("z_power", kernel, _unit_prefactor, "cb")]
    nz = _normalised(tracer, grid)
    if isinstance(tracer, WeakLensing):
        terms = [("shear", lensing * _lensing_kernel(nz, grid), _shear_prefactor, "total")] if tracer.has_shear else []
        if tracer.ia_amplitude is not None:
            kernel = _on_grid(tracer.z, tracer.ia_amplitude, grid) * nz * grid.hubble
            if tracer.use_A_ia:
                kernel = -kernel * PHYSICS.ia_c1_rho_crit * grid.omega_m / grid.growth
            terms.append(("ia", kernel, _shear_prefactor, "total"))
        return terms
    if isinstance(tracer, NumberCounts):
        bias = _on_grid(tracer.z, tracer.bias, grid)
        terms = [("density", bias * nz * grid.hubble, _unit_prefactor, "cb")]
        if tracer.rsd:
            terms.append(("rsd", grid.rate * grid.growth * nz * grid.hubble, _unit_prefactor, "cb"))
        if tracer.magnification is not None:
            s = _on_grid(tracer.z, tracer.magnification, grid)
            kernel = lensing * _lensing_kernel(nz * (5 * s - 2), grid)
            terms.append(("magnification", kernel, _magnification_prefactor, "total"))
        return terms
    raise TypeError(f"unknown tracer {type(tracer).__name__}")


def effective_kernel(kind, kernel, ell, grid):
    """W_a at (ell, chi_j), shape (n_ell, n_z). For RSD, the Limber form of -f n H j_ell'' (module
    docstring); its kernel carries f D, divided here by the D of the central redshift."""
    if kind != "rsd":
        return jnp.broadcast_to(kernel, (len(ell), len(grid.z)))
    nu = ell[:, None] + 0.5
    ell_col = ell[:, None]

    def kernel_at(factor):
        """The kernel at chi * factor (zero outside the grid)."""
        return jnp.interp(grid.distance[None, :] * factor, grid.distance, kernel, left=0.0, right=0.0)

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


def _power_tables(cosmo, grid, power, z):
    """(ln |P|, sign of P) on (z grid, K_LIMBER) for each spectrum needed: "cb" and "total". power is called at
    z <= LIMBER.z_power only; above, P(k, LIMBER.z_power) is scaled by the growth factor squared (module docstring)."""
    n_low = int(np.sum(z <= LIMBER.z_power))
    tables = {}
    for matter in ("cb", "total"):
        species = cosmo.with_matter(matter)
        if n_low == len(z):
            values = power(species, K_LIMBER, grid.z)
            tables[matter] = jnp.log(jnp.abs(values)), jnp.sign(values)
            continue
        values, last = power(species, K_LIMBER, grid.z[:n_low]), power(species, K_LIMBER, jnp.array([LIMBER.z_power]))
        low, edge = jnp.log(jnp.abs(values)), jnp.log(jnp.abs(last))[0]
        z_high = jnp.concatenate([jnp.array([LIMBER.z_power]), grid.z[n_low:]])
        if matter == "total" and cosmo.n_massive_nu:
            d = ode.growth_of_a(1 / (1 + z_high), None, None, cosmo.expansion, clustering="matter")
        else:
            d = species.growth_factor(z_high)
        high = edge[None, :] + 2 * jnp.log(d[1:] / d[0])[:, None]
        signs = jnp.concatenate([jnp.sign(values), jnp.broadcast_to(jnp.sign(last), high.shape)])
        tables[matter] = jnp.concatenate([low, high]), signs
    if cosmo.n_massive_nu == 0:
        tables["total"] = tables["cb"]
    return tables


def _power_at(tables, ell, grid):
    """(|P|, sign) at (nu / chi_j, z_j) from the (ln |P|, sign) tables, each of shape (n_ell, n_z)."""
    ln_k = jnp.log((ell[:, None] + 0.5) / grid.distance[None, :])

    def at(table):
        return jax.vmap(lambda column, row: jnp.interp(column, jnp.log(K_LIMBER), row), in_axes=(1, 0), out_axes=1)(
            ln_k, table)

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
    at = {species: _power_at(tables[species], ell, grid) for species in ("cb", "total")}
    root = {species: jnp.sqrt(at[species][0]) for species in at}
    kernels = jnp.stack([prefactor(ell)[:, None] * effective_kernel(kind, kernel, ell, grid) * root[species]
                         * _poisson(kind, ell, grid)
                         for tracer in terms for kind, kernel, prefactor, species in tracer])    # (n_terms, n_ell, n_z)
    steps = jnp.diff(grid.z)
    trapezoid = 0.5 * (jnp.pad(steps, (0, 1)) + jnp.pad(steps, (1, 0)))
    weight = trapezoid / (grid.hubble * grid.distance**2) * at["cb"][1]     # dchi / r^2 = dz / (H r^2), sign of P
    pairs = jnp.einsum("alz,blz,lz->abl", kernels, kernels, weight)
    owner = jnp.asarray(np.repeat(np.eye(len(terms)), [len(tracer) for tracer in terms], axis=1))
    return jnp.einsum("ia,jb,abl->ijl", owner, owner, pairs)


_BESSEL = {"density": nonlimber.DENSITY, "z_power": nonlimber.DENSITY, "rsd": nonlimber.RSD}   # others: LENSING


def _exact(cosmo, terms, tables, ell, grid, power):
    """The exact integral of the linear spectrum (nonlimber) for every pair: tables and power are those of the
    linear spectrum."""
    ln_k = jnp.log(K_LIMBER)
    species = ("cb", "total") if cosmo.n_massive_nu else ("cb",)
    growth = {s: nonlimber.growth_on_chi(ln_k, tables[s][0], grid.chi) for s in species}
    today = {s: power(cosmo.with_matter(s), jnp.asarray(nonlimber.K), grid.z[:1])[0] for s in species}
    if "total" not in species:
        growth["total"], today["total"] = growth["cb"], today["cb"]

    def exact_term(kind, kernel, prefactor, matter):
        bessel = _BESSEL.get(kind, nonlimber.LENSING)
        if bessel == nonlimber.LENSING:                      # Limber's prefactors carry 1 / nu^2, from 1 / (k chi)^2
            return bessel, kernel, prefactor(jnp.asarray(ell)) * (ell + 0.5) ** 2, matter
        if bessel == nonlimber.RSD:                          # the kernel carries f D: W = -f n H
            return bessel, -kernel / grid.growth, prefactor(jnp.asarray(ell)), matter
        return bessel, kernel, prefactor(jnp.asarray(ell)), matter

    exact_terms = [[exact_term(*term) for term in tracer] for tracer in terms]
    return nonlimber.linear_cl(ell, grid.chi, exact_terms, growth, today)


def angular_cl_matrix(cosmo, tracers, ell, nonlinear=True, power=None, l_limber=-1, power_linear=None):
    r"""The angular power spectra of every pair of tracers, at once.

    Args:
        cosmo: The Cosmology.
        tracers: A list of tracers (WeakLensing, NumberCounts, CMBLensing, ISW, ZPower).
        ell: Multipoles.
        nonlinear: Halofit (True) or the linear spectrum (False), unless power is given.
        power: A function `(cosmo, k, z) -> P(k, z)` of shape (n_z, n_k), in place of either (CCL's p_of_k_a).
        l_limber: For $\ell \le$ `l_limber` the linear part of the spectrum is integrated without the Limber
            approximation
            (jaxccl.nonlimber), and ell must be concrete; -1: Limber everywhere. Needs a flat universe.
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
    z = grid_redshifts(tracers)
    grid = limber_grid(cosmo, z)
    chosen = default_power(nonlinear) if power is None else power
    terms = [tracer_terms(t, grid, cosmo) for t in tracers]
    tables = _power_tables(cosmo, grid, chosen, z)
    limber = _limber(terms, tables, jnp.asarray(ell, dtype=float), grid)
    if l_limber < 0:
        return limber
    if power is not None and power_linear is None:
        raise ValueError("without Limber, a spectrum of one's own needs its linear part too (p_of_k_a_lin): what it "
                         "tends to on large scales, for example its two-halo term")
    if not cosmo.is_flat():
        raise NotImplementedError("angular spectra without the Limber approximation need a flat universe")
    if isinstance(ell, jax.core.Tracer):
        raise ValueError("without Limber, ell must be known when compiling: do not pass it as a traced argument")
    ell = np.asarray(ell, dtype=float)
    low = np.flatnonzero(ell <= l_limber)
    if len(low) == 0:
        return limber
    linear = default_power(False) if power_linear is None else power_linear
    same = power is None and not nonlinear
    linear_tables = tables if same else _power_tables(cosmo, grid, linear, z)
    correction = (_exact(cosmo, terms, linear_tables, ell[low], grid, linear)
                  - _limber(terms, linear_tables, jnp.asarray(ell[low]), grid))
    return limber.at[..., low].add(correction)


def angular_cl(cosmo, tracer1, tracer2, ell, nonlinear=True, power=None, l_limber=-1, power_linear=None):
    r"""The angular power spectrum of two tracers; the options are those of `angular_cl_matrix`.

    Returns:
        $C_\ell$, of shape (n_ell,).
    """
    return angular_cl_matrix(cosmo, [tracer1, tracer2], ell, nonlinear, power, l_limber, power_linear)[0, 1]


# ------------------------------------------------------------------------------------------------------------
# the radial kernels themselves (CCL's get_lensing_kernel, get_density_kernel, get_kappa_kernel)


def lensing_kernel(cosmo, z, nz, mag_bias=None):
    r"""The lensing kernel, $W(\chi) = q[n (1 - 5s/2)](\chi)$, on the distances of the Limber integral.

    Args:
        cosmo: The cosmology.
        z: Redshifts.
        nz: Redshift distribution (normalised here).
        mag_bias: Magnification bias $s(z)$, if any (CCL's convention: times $-2$ for the magnification term).

    Returns:
        $(\chi, W)$.
    """
    tracer = WeakLensing(jnp.asarray(z, dtype=float), jnp.asarray(nz, dtype=float))
    grid = limber_grid(cosmo, grid_redshifts([tracer]))
    weight = _normalised(tracer, grid)
    if mag_bias is not None:
        weight = weight * (1 - 2.5 * _on_grid(z, mag_bias, grid))
    return grid.chi, _lensing_kernel(weight, grid)


def density_kernel(cosmo, z, nz):
    r"""The kernel of galaxy clustering, $W = p(z) H(z)$ with $p$ the normalised redshift distribution: $(\chi, W)$."""
    tracer = NumberCounts(jnp.asarray(z, dtype=float), jnp.asarray(nz, dtype=float), jnp.ones_like(jnp.asarray(z)))
    grid = limber_grid(cosmo, grid_redshifts([tracer]))
    return grid.chi, _normalised(tracer, grid) * grid.hubble


def kappa_kernel(cosmo, z_source=LIMBER.z_cmb_source):
    r"""The kernel of lensing by a source plane at `z_source` (CMB lensing by default): $(\chi, W)$."""
    tracer = CMBLensing(z_source=float(z_source))
    grid = limber_grid(cosmo, grid_redshifts([tracer]))
    return grid.chi, _plane_kernel(tracer, grid, cosmo)
