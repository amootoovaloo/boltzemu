"""The redshift grid of the Limber integral, from the tracers' redshift ranges. See the `cells` package docstring."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.constants import LIMBER
from boltzemu.jaxccl import distances
from boltzemu.jaxccl.cells.tracers import ISW, CMBLensing, Tracer, ZPower

K_LIMBER = jnp.logspace(np.log10(LIMBER.k_min), np.log10(LIMBER.k_max), LIMBER.n_k)


def _extent(tracer):
    """The largest redshift a tracer reaches."""
    if isinstance(tracer, CMBLensing):
        return tracer.z_source
    if isinstance(tracer, (ISW, ZPower)):
        return tracer.z_max
    if isinstance(tracer, Tracer):
        return max(term.z_range[1] for term in tracer.terms)
    return float(np.max(np.asarray(tracer.z)))


def grid_redshifts(tracers, nearby=False):
    r"""The redshifts of the Limber integral (numpy, known when compiling).

    Uniform up to the galaxies, then uniform in $\ln(1 + z)$ up to the farthest tracer. With a `ZPower` tracer, whose
    kernel does not vanish at $z = 0$ (nearby halos dominate its low multipoles), or a `Tracer` of one's own,
    log-spaced below `LIMBER.z_low`, and with the ends of their kernels. With `nearby`, log-spaced there for any
    tracer, as the covariances need.
    """
    galaxies = [_extent(t) for t in tracers if not isinstance(t, (CMBLensing, ISW, ZPower, Tracer))]
    z_far = max(_extent(t) for t in tracers)
    z_near = max(galaxies) if galaxies else min(z_far, 3.0)
    z = np.linspace(LIMBER.z_min, z_near, LIMBER.n_z)
    if z_far > z_near:
        z = np.concatenate([z, np.expm1(np.linspace(np.log1p(z_near), np.log1p(z_far), LIMBER.n_z_high + 1))[1:]])
    # n(z) is zero beyond a sample's last redshift: a point just after it keeps the edge sharp
    beyond = [end * (1 + LIMBER.edge_shift) for end in galaxies]
    z = np.unique(np.concatenate([z, [x for x in beyond if x < z[-1]]]))
    steps = [(t.z_min, t.z_max) for t in tracers if isinstance(t, ZPower)]
    steps += [term.z_range for t in tracers if isinstance(t, Tracer) for term in t.terms if term.chi is not None]
    own = any(isinstance(t, Tracer) for t in tracers)
    if steps or own or nearby:
        low = np.geomspace(LIMBER.z_min_low, LIMBER.z_low, LIMBER.n_z_low)
        shifts = (-LIMBER.edge_shift, 0.0, LIMBER.edge_shift)
        edges = [edge * (1 + shift) for ends in steps for edge in ends for shift in shifts]
        z = np.concatenate([low, z[z > LIMBER.z_low], [e for e in edges if LIMBER.z_min_low < e <= z_far]])
        z = np.unique(z[z <= z_far])
    return z


class _Grid(eqx.Module):
    """Everything the kernels need on the redshift grid of the Limber integral."""

    z: jax.Array
    chi: jax.Array
    hubble: jax.Array  # H(z) in 1/Mpc
    growth: jax.Array  # D(z) / D(0)
    rate: jax.Array  # f(z) = d ln D / d ln a
    omega_m: jax.Array  # Omega_m today, with the massive neutrinos
    h0: jax.Array  # H0 in 1/Mpc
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
    d = cosmo._growth(jnp.concatenate([jnp.zeros(1), z]))  # CCL's (intrinsic alignments, RSD)
    growth = d[1:] / d[0]
    omega_m = cosmo.omega_m + (cosmo.expansion.omega_nu(1.0) if cosmo.n_massive_nu else 0.0)
    chi = distances.comoving_radial_distance(cosmo, a)
    curvature = None if cosmo.is_flat() else jnp.asarray(cosmo.curvature)
    return _Grid(
        z=z,
        chi=chi,
        hubble=cosmo.H0 * distances.h_over_h0(cosmo, a),
        growth=growth,
        rate=jnp.gradient(jnp.log(growth), -jnp.log(1 + z)),  # d ln D / d ln a
        omega_m=jnp.asarray(omega_m),
        h0=jnp.asarray(cosmo.H0),
        distance=distances.transverse_distance(cosmo, chi),
        curvature=curvature,
    )


def _on_grid(z, values, grid):
    return jnp.interp(grid.z, jnp.asarray(z, dtype=float), jnp.asarray(values, dtype=float), left=0.0, right=0.0)
