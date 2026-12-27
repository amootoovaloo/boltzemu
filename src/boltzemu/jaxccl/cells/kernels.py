r"""The radial kernels of the tracers on the grid, with their prefactors in $\ell$, and CCL's kernel functions.

See the `cells` package docstring.
"""

import jax.numpy as jnp

from boltzemu.backends.growth import ode
from boltzemu.constants import LIMBER, PHYSICS
from boltzemu.jaxccl import distances
from boltzemu.jaxccl.cells.grid import _on_grid, grid_redshifts, limber_grid
from boltzemu.jaxccl.cells.tracers import ISW, CMBLensing, NumberCounts, Tracer, WeakLensing, ZPower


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
    """(kind, W on the grid, ell prefactor function, spectrum) for each term of a tracer. Galaxies (their density, their
    redshift-space distortions, a `ZPower` tracer) follow `cosmo.matter`, all matter by default as in CCL; lensing,
    intrinsic alignments, CMB lensing and the ISW effect use all matter, what light responds to."""
    lensing = cosmo.lensing_strength(1 / (1 + grid.z))  # 1 + Sigma(a); 1 in general relativity
    if isinstance(tracer, CMBLensing):
        return [("cmb_lensing", lensing * _plane_kernel(tracer, grid, cosmo), _magnification_prefactor, "total")]
    if isinstance(tracer, ISW):
        e = grid.hubble / grid.h0
        rate = ode.rate_of_a(1 / (1 + grid.z), cosmo.expansion, clustering="matter")  # neutrinos cluster too
        kernel = 3 * cosmo.T_CMB * grid.h0**3 * cosmo.omega_m * e * grid.distance**2 * (1 - rate)
        return [("isw", jnp.where(grid.z <= tracer.z_max, kernel, 0.0), _isw_prefactor, "total")]
    if isinstance(tracer, ZPower):
        inside = (grid.z >= tracer.z_min) & (grid.z <= tracer.z_max)
        kernel = jnp.where(inside, tracer.amplitude * (1 + grid.z) ** (-tracer.alpha), 0.0)
        return [("z_power", kernel, _unit_prefactor, cosmo.matter)]
    if isinstance(tracer, Tracer):
        return [("custom", (term, term.radial(grid.chi)), term.angular_factor, term.matter) for term in tracer.terms]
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
        terms = []
        if tracer.bias is not None:
            bias = _on_grid(tracer.z, tracer.bias, grid)
            terms.append(("density", bias * nz * grid.hubble, _unit_prefactor, cosmo.matter))  # cosmo.matter
        if tracer.rsd:
            terms.append(("rsd", grid.rate * grid.growth * nz * grid.hubble, _unit_prefactor, cosmo.matter))
        if tracer.magnification is not None:
            s = _on_grid(tracer.z, tracer.magnification, grid)
            kernel = lensing * _lensing_kernel(nz * (5 * s - 2), grid)
            terms.append(("magnification", kernel, _magnification_prefactor, "total"))
        return terms
    raise TypeError(f"unknown tracer {type(tracer).__name__}")


_CCL_KERNEL_IS_NZ_H = ("ia", "density", "rsd")  # CCL keeps their amplitudes in the transfer function


def _mean_a(a, kernel):
    weight = jnp.trapezoid(kernel, a)
    return jnp.where(weight != 0, jnp.trapezoid(a * kernel, a) / jnp.where(weight != 0, weight, 1.0), 1.0)


def avg_weighted_a(cosmo, tracer):
    r"""The scale factor averaged over the radial kernel of each term of a tracer, CCL's `get_avg_weighted_a`:

    $$
    \bar a = \frac{\int a\, W(\chi(a))\, da}{\int W(\chi(a))\, da},
    $$

    1 where the kernel integrates to zero or a term has none. As in CCL, $W$ is the kernel without the amplitudes CCL
    keeps in the transfer function: $n(z) H(z)$ for galaxy density, redshift-space distortions and intrinsic
    alignments.
    """
    if isinstance(tracer, Tracer):
        out = []
        for term in tracer.terms:
            if term.chi is None:
                out.append(jnp.asarray(1.0))
                continue
            a = distances.scale_factor_of_chi(cosmo, term.chi)
            out.append(_mean_a(a, term.kernel))
        return jnp.stack(out)
    grid = limber_grid(cosmo, jnp.asarray(grid_redshifts([tracer])))
    a = 1 / (1 + grid.z)
    nz_h = _normalised(tracer, grid) * grid.hubble if isinstance(tracer, (WeakLensing, NumberCounts)) else None
    return jnp.stack(
        [
            _mean_a(a, nz_h if kind in _CCL_KERNEL_IS_NZ_H else kernel)
            for kind, kernel, _, _ in tracer_terms(tracer, grid, cosmo)
        ]
    )


def _second_derivative(at, ell):
    """The Limber form of j_ell'': the kernel at the distances of j_(ell-2), j_ell and j_(ell+2) (an exact
    recurrence), at(factor) giving it at chi * factor, shape (n_ell, n_z)."""
    nu = ell[:, None] + 0.5
    ell_col = ell[:, None]
    lower = (
        ell_col
        * (ell_col - 1)
        / ((2 * ell_col - 1) * (2 * ell_col + 1))
        * jnp.sqrt(nu / jnp.clip(nu - 2, 0.5))
        * at((nu - 2) / nu)
    )
    centre = (2 * ell_col**2 + 2 * ell_col - 1) / ((2 * ell_col - 1) * (2 * ell_col + 3)) * at(1.0)
    upper = (
        (ell_col + 1)
        * (ell_col + 2)
        / ((2 * ell_col + 1) * (2 * ell_col + 3))
        * jnp.sqrt(nu / (nu + 2))
        * at((nu + 2) / nu)
    )
    lower = jnp.where(ell_col >= 2, lower, 0.0)
    return lower - centre + upper


def _first_derivative(at, ell):
    """The Limber form of j_ell' = (ell / x) j_ell - j_(ell+1), the same way."""
    nu = ell[:, None] + 0.5
    return ell[:, None] / nu * at(1.0) - jnp.sqrt(nu / (nu + 1)) * at((nu + 1) / nu)


def _custom_kernel(term, radial, ell, grid):
    r"""The kernel of a term of a `Tracer` at $(\ell, \chi_j)$, shape (n_ell, n_z): $W\, T(\nu / r, a)$, and for
    der_bessel 1 and 2 W D T at the shifted distances, divided by the D of the central redshift."""
    nu = ell[:, None] + 0.5
    ln_k = jnp.log(nu / grid.distance[None, :])
    weighted = radial * grid.growth

    def at(factor):
        distance = grid.distance[None, :] * factor
        z = jnp.interp(distance, grid.distance, grid.z)
        values = jnp.interp(distance, grid.distance, weighted, left=0.0, right=0.0)
        return values * term.transfer(ln_k, jnp.broadcast_to(1 / (1 + z), ln_k.shape))

    if term.der_bessel == 2:
        return _second_derivative(at, ell) / grid.growth[None, :]
    if term.der_bessel == 1:
        return _first_derivative(at, ell) / grid.growth[None, :]
    return radial[None, :] * term.transfer(ln_k, jnp.broadcast_to(1 / (1 + grid.z), ln_k.shape))


def effective_kernel(kind, kernel, ell, grid):
    r"""$W_a$ at $(\ell, \chi_j)$, shape (n_ell, n_z). For RSD, the Limber form of $-f n H\, j_\ell''$ (module
    docstring); its kernel carries f D, divided here by the D of the central redshift."""
    if kind == "custom":
        return _custom_kernel(*kernel, ell, grid)
    if kind != "rsd":
        return jnp.broadcast_to(kernel, (len(ell), len(grid.z)))

    def at(factor):
        """The kernel at chi * factor (zero outside the grid)."""
        return jnp.interp(grid.distance[None, :] * factor, grid.distance, kernel, left=0.0, right=0.0)

    return -_second_derivative(at, ell) / grid.growth[None, :]


# ------------------------------------------------------------------------------------------------------------
# the radial kernels themselves (CCL's get_lensing_kernel, get_density_kernel, get_kappa_kernel)


def lensing_kernel(cosmo, z, nz, mag_bias=None):
    r"""The lensing kernel on the distances of the Limber integral.

    $$
    W(\chi) = q\left[n \left(1 - \frac{5s}{2}\right)\right](\chi).
    $$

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
