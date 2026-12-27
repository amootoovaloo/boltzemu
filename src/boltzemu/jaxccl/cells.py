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
the emulator ends, $P(k, z) = P(k, 10)\, [D(z)/D(10)]^2$: structure there is linear, and a power function of one's
own is only ever called at $z \le 10$. $D$ is CCL's growth factor, the only one boltzemu has, as CCL extrapolates.
"""

from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from boltzemu.backends.growth import ode
from boltzemu.constants import LIMBER, PHYSICS
from boltzemu.jaxccl import distances, nonlimber
from boltzemu.jaxccl.pk2d import of_scale_factors

K_LIMBER = jnp.logspace(np.log10(LIMBER.k_min), np.log10(LIMBER.k_max), LIMBER.n_k)


class _Averaged(eqx.Module):
    """CCL's `get_avg_weighted_a`, for every tracer."""

    def get_avg_weighted_a(self, cosmo):
        r"""The scale factor averaged over the radial kernel of each term (CCL's, which needs no cosmology: CCL's
        tracers hold one): shape (n_terms,). See `avg_weighted_a`."""
        return avg_weighted_a(cosmo, self)


class WeakLensing(_Averaged):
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


class NumberCounts(_Averaged):
    r"""Galaxy clustering, with optional magnification and redshift-space distortions.

    Attributes:
        z: Redshifts of the arrays.
        nz: Redshift distribution $n(z)$ (normalised inside).
        bias: Linear galaxy bias $b(z)$, or None for no density term (CCL's `bias=None`).
        magnification: Magnification bias $s(z) = d\log_{10} N / dm$, or None.
        rsd: Whether to include redshift-space distortions.
    """

    z: jax.Array
    nz: jax.Array
    bias: Optional[jax.Array]
    magnification: Optional[jax.Array] = None
    rsd: bool = eqx.field(static=True, default=False)


class CMBLensing(_Averaged):
    r"""The lensing convergence of the CMB, or of any single source plane.

    Attributes:
        z_source: Redshift of the source plane, $z_s$.
    """

    z_source: float = eqx.field(static=True, default=LIMBER.z_cmb_source)


class ISW(_Averaged):
    r"""The integrated Sachs-Wolfe temperature anisotropy, in kelvin.

    Attributes:
        z_max: Largest redshift of the structure that contributes.
    """

    z_max: float = eqx.field(static=True, default=LIMBER.isw_z_max)


class ZPower(_Averaged):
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


class _Term(eqx.Module):
    """One term of a generic `Tracer`: a radial kernel and a transfer function (CCL's `add_tracer`)."""

    chi: Optional[jax.Array]  # kernel W(chi), zero outside chi; None: W = 1
    kernel: Optional[jax.Array]
    a_t: Optional[jax.Array]  # T_a(a), constant outside a
    t_a: Optional[jax.Array]
    lk_t: Optional[jax.Array]  # T_k(ln k), extrapolated by polynomials in ln k
    t_k: Optional[jax.Array]
    a_ka: Optional[jax.Array]  # T(a, ln k), not factorisable; T_a and T_k are then ignored
    lk_ka: Optional[jax.Array]
    t_ka: Optional[jax.Array]
    der_bessel: int = eqx.field(static=True, default=0)
    der_angles: int = eqx.field(static=True, default=0)
    is_logt: bool = eqx.field(static=True, default=False)
    extrap_order_lok: int = eqx.field(static=True, default=0)
    extrap_order_hik: int = eqx.field(static=True, default=2)
    matter: str = eqx.field(static=True, default="total")
    z_range: tuple = eqx.field(static=True, default=(0.0, LIMBER.z_cmb_source))

    def angular_factor(self, ell):
        r"""$f_\ell$: CCL's angular prefactor, divided by $\nu^2$ for `der_bessel` $= -1$ (as in Limber)."""
        ell = jnp.asarray(ell, dtype=float)
        if self.der_angles == 1:
            factor = ell * (ell + 1)
        elif self.der_angles == 2:
            factor = jnp.sqrt(jnp.clip((ell + 2) * (ell + 1) * ell * (ell - 1), 0.0))
        else:
            factor = jnp.ones_like(ell)
        return factor / (ell + 0.5) ** 2 if self.der_bessel == -1 else factor

    def radial(self, chi):
        """W(chi), zero outside the distances it is given at."""
        chi = jnp.asarray(chi, dtype=float)
        if self.chi is None:
            return jnp.ones_like(chi)
        return jnp.interp(chi, self.chi, self.kernel, left=0.0, right=0.0)

    def transfer(self, ln_k, a):
        """T(k, a) at matching arrays ln k and a (any common shape)."""
        ln_k, a = jnp.broadcast_arrays(jnp.asarray(ln_k, dtype=float), jnp.asarray(a, dtype=float))
        if self.t_ka is not None:
            flat_k, flat_a = ln_k.ravel(), a.ravel()
            values = jax.vmap(
                lambda row: _extrapolated(flat_k, self.lk_ka, row, self.extrap_order_lok, self.extrap_order_hik)
            )(self.t_ka)  # (n_a, n)
            log_t = jax.vmap(lambda column, at: jnp.interp(at, self.a_ka, column), in_axes=(1, 0))(
                values, flat_a
            ).reshape(ln_k.shape)
        else:
            log_t = jnp.zeros_like(ln_k) if self.is_logt else jnp.ones_like(ln_k)
            if self.t_a is not None:
                at_a = jnp.interp(a, self.a_t, self.t_a)
                log_t = log_t + at_a if self.is_logt else log_t * at_a
            if self.t_k is not None:
                at_k = _extrapolated(ln_k, self.lk_t, self.t_k, self.extrap_order_lok, self.extrap_order_hik)
                log_t = log_t + at_k if self.is_logt else log_t * at_k
        return jnp.exp(log_t) if self.is_logt else log_t

    @property
    def depends_on_k(self):
        return self.t_ka is not None or self.t_k is not None


def _extrapolated(x, xp, fp, order_low, order_high):
    """fp(xp) interpolated linearly at x, and continued beyond each end by the polynomial of the given order (0, 1
    or 2) with the end's value, slope and curvature from its two or three nearest points."""
    inside = jnp.interp(x, xp, fp)

    def continued(ends, values, order):
        step = x - ends[0]
        result = jnp.full_like(x, values[0])
        if order >= 1:
            slope = (values[1] - values[0]) / (ends[1] - ends[0])
            if order >= 2 and len(ends) > 2:
                slope_far = (values[2] - values[1]) / (ends[2] - ends[1])
                curvature = 2 * (slope_far - slope) / (ends[2] - ends[0])
                slope = slope - curvature * (ends[1] - ends[0]) / 2  # the slope at the end itself
                result = result + 0.5 * curvature * step**2
            result = result + slope * step
        return result

    low = continued(xp[:3], fp[:3], order_low)
    high = continued(xp[::-1][:3], fp[::-1][:3], order_high)
    return jnp.where(x < xp[0], low, jnp.where(x > xp[-1], high, inside))


@jax.tree_util.register_pytree_node_class
class Tracer:
    r"""A tracer of one's own, CCL's generic `Tracer`: a sum of terms, each added by `add_tracer`.

    Each term enters the angular spectrum through its radial kernel $W(\chi)$, its transfer function $T(k, a)$, the
    derivative of the Bessel function it carries (`der_bessel`) and its angular prefactor (`der_angles`). In the
    Limber approximation, with $\nu = \ell + 1/2$ and $k = \nu / r(\chi)$,

    $$
    \Delta_\ell(\chi) = f_\ell\, W(\chi)\, T(k, a(\chi)),
    $$

    and the spectrum of two tracers is $\int d\chi\, \Delta^1_\ell \Delta^2_\ell\, P(k, z) / r^2$. For
    `der_bessel` $= 1$ and $2$ the kernel is evaluated at the distances of $j_{\ell \pm 1}$ and $j_{\ell \pm 2}$ (the
    recurrences of the Bessel functions, as for redshift-space distortions), scaled by the growth between the two
    distances. A tracer of one's own can be mixed with the shipped ones in `angular_cl` and in the covariances.

    Unlike CCL's, the transfer function is not multiplied into $\sqrt{P}$: $P$ is the cosmology's spectrum of the
    term's `matter` (`"total"`, CCL's, by default) or the one passed as `power=`. In a curved universe a kernel of the
    potential needs its own factor $k^2/(k^2 - 3K)$.

    Example:
        ```python
        tracer = bp.Tracer()
        tracer.add_tracer(cosmo, kernel=(chi, w), transfer_a=(a, b_of_a))
        cl = bp.angular_cl(cosmo, tracer, tracer, ell)
        ```
    """

    def __init__(self, terms=()):
        self.terms = list(terms)

    def tree_flatten(self):
        return (self.terms,), None

    @classmethod
    def tree_unflatten(cls, _, children):
        return cls(children[0])

    def add_tracer(
        self,
        cosmo,
        *,
        kernel=None,
        transfer_ka=None,
        transfer_k=None,
        transfer_a=None,
        der_bessel=0,
        der_angles=0,
        is_logt=False,
        extrap_order_lok=0,
        extrap_order_hik=2,
        matter="total",
    ):
        r"""Add one term, in place (CCL's signature).

        Args:
            cosmo: The cosmology: it sets the redshifts the kernel covers.
            kernel: $(\chi, W)$, $\chi$ in Mpc increasing; zero outside. None: $W = 1$.
            transfer_ka: $(a, \ln k, T)$, $T$ of shape (n_a, n_k), $k$ in $\mathrm{Mpc}^{-1}$; it replaces
                `transfer_k` and `transfer_a`.
            transfer_k: $(\ln k, T_k)$, the dependence on $k$ of a factorisable transfer function.
            transfer_a: $(a, T_a)$, its dependence on the scale factor; constant outside.
            der_bessel: -1 ($j_\ell(x)/x^2$), 0 ($j_\ell$), 1 ($j_\ell'$) or 2 ($j_\ell''$).
            der_angles: 0 (no prefactor), 1 ($\ell(\ell + 1)$) or 2 ($\sqrt{(\ell + 2)!/(\ell - 2)!}$).
            is_logt: Whether the transfer functions are given as their logarithms.
            extrap_order_lok: Order (0, 1, 2) of the polynomial in $\ln k$ below the wavenumbers given.
            extrap_order_hik: The same above them.
            matter: The spectrum of the term: `"total"` (all matter, CCL's) or `"cb"` (cold dark matter and baryons).

        Returns:
            The tracer itself.
        """
        if der_bessel not in (-1, 0, 1, 2):
            raise ValueError("der_bessel must be -1, 0, 1 or 2")
        if der_angles not in (0, 1, 2):
            raise ValueError("der_angles must be 0, 1 or 2")
        if matter not in ("total", "cb"):
            raise ValueError('matter must be "total" or "cb"')

        def arrays(values):
            return (None,) * 2 if values is None else tuple(jnp.asarray(v, dtype=float) for v in values)

        chi, w = arrays(kernel)
        a_t, t_a = arrays(transfer_a if transfer_ka is None else None)
        lk_t, t_k = arrays(transfer_k if transfer_ka is None else None)
        a_ka, lk_ka, t_ka = (
            (None,) * 3 if transfer_ka is None else tuple(jnp.asarray(v, dtype=float) for v in transfer_ka)
        )
        self.terms.append(
            _Term(
                chi,
                w,
                a_t,
                t_a,
                lk_t,
                t_k,
                a_ka,
                lk_ka,
                t_ka,
                der_bessel,
                der_angles,
                is_logt,
                extrap_order_lok,
                extrap_order_hik,
                matter,
                _kernel_range(cosmo, kernel),
            )
        )
        return self

    @classmethod
    def from_z_power(cls, cosmo, *, A, alpha, z_min=0.0, z_max=6.0, n_chi=1024):
        r"""CCL's `Tracer.from_z_power`: the kernel $A (1 + z)^{-\alpha}$ for $z_\mathrm{min} \le z \le
        z_\mathrm{max}$, as a `ZPower` (n_chi is CCL's sampling, not needed here)."""
        return ZPower(amplitude=A, alpha=float(alpha), z_min=float(z_min), z_max=float(z_max))

    def get_kernel(self, chi):
        r"""$W(\chi)$ of every term: shape (n_terms, *chi.shape)."""
        return jnp.stack([term.radial(chi) for term in self.terms])

    def get_transfer(self, lk, a):
        r"""$T(k, a)$ of every term at $\ln k$ (n_k,) and a number $a$: shape (n_terms, n_k)."""
        lk = jnp.asarray(lk, dtype=float)
        return jnp.stack([term.transfer(lk, jnp.full_like(lk, a)) for term in self.terms])

    def get_f_ell(self, ell):
        r"""The angular prefactor of every term (without the $1/\nu^2$ of `der_bessel` $= -1$): (n_terms, n_ell)."""
        ell = jnp.asarray(ell, dtype=float)
        return jnp.stack(
            [term.angular_factor(ell) * ((ell + 0.5) ** 2 if term.der_bessel == -1 else 1.0) for term in self.terms]
        )

    def get_bessel_derivative(self):
        return np.array([term.der_bessel for term in self.terms])

    def get_avg_weighted_a(self, cosmo):
        r"""The scale factor averaged over each term's kernel (CCL's): shape (n_terms,). See `avg_weighted_a`."""
        return avg_weighted_a(cosmo, self)

    def get_angles_derivative(self):
        return np.array([term.der_angles for term in self.terms])


def _kernel_range(cosmo, kernel):
    """The redshifts (numbers) a kernel covers, for the grid of the Limber integral: (z_min, z_max, then the nodes on
    either side of each jump of the kernel, a change by more than `LIMBER.kernel_jump` of its largest value, where the
    grid must have points too); everything up to the CMB if the kernel is constant, or if the distances are not known
    when compiling."""
    if kernel is None:
        return (0.0, LIMBER.z_cmb_source)
    try:
        chi = np.asarray(jax.lax.stop_gradient(jnp.asarray(kernel[0], dtype=float)))
        w = np.asarray(jax.lax.stop_gradient(jnp.asarray(kernel[1], dtype=float)))
        steps = np.flatnonzero(np.abs(np.diff(w)) > LIMBER.kernel_jump * np.max(np.abs(w)))
        nodes = (
            np.unique(np.r_[0, len(chi) - 1, steps, steps + 1])
            if len(steps) <= LIMBER.kernel_jumps_max
            else (np.array([0, len(chi) - 1]))
        )
        a = np.asarray(jax.lax.stop_gradient(distances.scale_factor_of_chi(cosmo, jnp.asarray(chi[nodes]))))
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError):
        return (0.0, LIMBER.z_cmb_source)
    z = 1 / a - 1
    return (max(float(z[0]), 0.0), float(z[-1]), *(float(x) for x in z[1:-1]))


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
        if term.depends_on_k or term.der_bessel == 1:
            raise NotImplementedError("without Limber, a Tracer's terms cannot depend on k, nor carry der_bessel=1")
        bessel = {-1: nonlimber.LENSING, 0: nonlimber.DENSITY, 2: nonlimber.RSD}[term.der_bessel]
        kernel = radial * term.transfer(jnp.zeros_like(grid.z), 1 / (1 + grid.z))
        factor = prefactor(jnp.asarray(ell)) * ((ell + 0.5) ** 2 if term.der_bessel == -1 else 1.0)
        return bessel, kernel, factor, matter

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
