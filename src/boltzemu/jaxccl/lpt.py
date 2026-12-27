r"""Lagrangian perturbation theory for galaxy clustering, CCL's `LagrangianPTCalculator`, in JAX.

```python
ptc = bp.nl_pt.LagrangianPTCalculator(cosmo=cosmo)
galaxies = bp.nl_pt.PTNumberCountsTracer(b1=1.8, b2=0.5, bs=-0.3)
pk = ptc.get_biased_pk2d(galaxies)               # for bp.angular_cl(..., power=pk)
```

CCL computes the Lagrangian spectra with velocileptors (Chen, Vlah & White 2020), its resummed, $k$-expanded
convolution LPT (`RKECLEFT`): the one-loop spectra of matter and of the Lagrangian bias operators
$1, \delta, \delta^2, s^2, O_3$, twelve combinations in all, with the long-wavelength displacements expanded in powers
of $k$ and the baryon oscillations damped by the displacement at $r = 110\ h^{-1}\mathrm{Mpc}$ (IR resummation).
This module follows velocileptors step by step, in JAX, so that the spectra are differentiable in the cosmology:

1. the linear spectrum today on velocileptors' grid, extrapolated as a power law beyond the wavenumbers given, cut
   off as $\exp[-(k/20\ h\,\mathrm{Mpc}^{-1})^2]$;
2. its no-wiggle form (Wallisch 2018): $\ln(kP)$ on a linear grid, a discrete sine transform, the BAO bump cut out of
   the odd and even coefficients and bridged by a cubic spline, the transform inverted; zero outside
   $10^{-3} < k < 10\ h\,\mathrm{Mpc}^{-1}$, as in velocileptors;
3. the functions of $q$ (the generalised correlation functions $\xi_\ell^n$, $X$, $Y$, $U$, the shear terms) and the
   one-loop kernels $Q_n(k)$, $R_n(k)$ by FFTLog spherical Bessel transforms;
4. the twelve spectra at $D = 1$, $P = D^2 P_\mathrm{lin} + D^4 P_\mathrm{1loop}$, for the spectrum and its no-wiggle
   form, combined with the BAO damping $e^{-k^2 D^2 \Sigma^2/2}$.

The positions of the BAO bump in the sine transform are found on the host (`scipy`); they are integers, so their
derivative is zero, and the rest is differentiable. velocileptors' spectra step where an edge moves by one (between
$\omega_\mathrm{cdm} = 0.12$ and $0.1201$, say): the derivatives are those at fixed edges, and finite differences
across such a step are not derivatives. The spline that bridges the bump is fitted through
`LPT.nowiggle_window` points on each side, where velocileptors fits all of them: the spline's memory decays by a
factor of about four per point, so the two agree to rounding. CCL's combinations of the twelve spectra into galaxy and
matter spectra (`_get_pgg`, `_get_pgm`) are reproduced as they are, with CCL's Eulerian-to-Lagrangian bias
$b_1^L = b_1 - 1$.
"""

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import loggamma

from boltzemu.constants import LPT
from boltzemu.jaxccl import power
from boltzemu.jaxccl.pk2d import Pk2D

N_COLUMNS = 12                  # velocileptors' order: 1, b1, b1^2, b2, b1 b2, b2^2, bs, b1 bs, b2 bs, bs^2, b3, b1 b3
_KINDS = ("linear", "nonlinear", "pt")


# ------------------------------------------------------------------------------------------------------------
# splines and interpolation (JAX)


def _second_derivatives(x, y, ends):
    """The second derivatives of the cubic spline through (x, y): ends "natural" or "not-a-knot"."""
    n = len(x)
    h = jnp.diff(x)
    rows = jnp.zeros((n, n))
    rhs = jnp.zeros(n)
    i = jnp.arange(1, n - 1)
    rows = rows.at[i, i - 1].set(h[:-1]).at[i, i].set(2 * (h[:-1] + h[1:])).at[i, i + 1].set(h[1:])
    slopes = jnp.diff(y) / h
    rhs = rhs.at[i].set(6 * (slopes[1:] - slopes[:-1]))
    if ends == "natural":
        rows = rows.at[0, 0].set(1.0).at[-1, -1].set(1.0)
    else:                                       # the third derivative continuous at the second and last-but-one nodes
        rows = rows.at[0, 0].set(-h[1]).at[0, 1].set(h[0] + h[1]).at[0, 2].set(-h[0])
        rows = rows.at[-1, -3].set(-h[-1]).at[-1, -2].set(h[-2] + h[-1]).at[-1, -1].set(-h[-2])
    return jnp.linalg.solve(rows, rhs)


def _spline(x, y, m, x_new, derivative=False):
    """The cubic spline of second derivatives m through (x, y) at x_new (its end polynomials beyond the ends)."""
    j = jnp.clip(jnp.searchsorted(x, x_new) - 1, 0, len(x) - 2)
    h = x[j + 1] - x[j]
    a, b = x[j + 1] - x_new, x_new - x[j]
    if derivative:
        return (-m[j] * a**2 / (2 * h) + m[j + 1] * b**2 / (2 * h) - (y[j] / h - m[j] * h / 6)
                + (y[j + 1] / h - m[j + 1] * h / 6))
    return (m[j] * a**3 / (6 * h) + m[j + 1] * b**3 / (6 * h) + (y[j] / h - m[j] * h / 6) * a
            + (y[j + 1] / h - m[j + 1] * h / 6) * b)


def _log_interp(x, y, x_new):
    """velocileptors' `loginterp`: a natural spline in ln x through (x, y), continued beyond the ends as power laws of
    the spline's logarithmic slope there (zero where y is zero at an end)."""
    lx = jnp.log(x)
    m = _second_derivatives(lx, y, "natural")
    lx_new = jnp.log(x_new)
    inside = _spline(lx, y, m, lx_new)
    ends = []
    for index in (0, -1):
        slope = _spline(lx, y, m, lx[index], derivative=True)
        safe = jnp.where(y[index] == 0, 1.0, y[index])
        ratio = jnp.where(y[index] == 0, 1.0, x_new / x[index])
        ends.append(jnp.where(y[index] == 0, 0.0, y[index] * ratio ** (slope / safe)))
    return jnp.where(x_new <= x[0], ends[0], jnp.where(x_new >= x[-1], ends[1], inside))


def _cubic_log(x_new, x, y):
    """velocileptors' `_interp_cubic_log`: four-point Lagrange interpolation in ln x on the stencil centred on each
    point, clipped at the ends; held at the end values beyond them (y: (..., n))."""
    lx, lxn = jnp.log(x), jnp.log(x_new)
    i = jnp.clip(jnp.searchsorted(lx, lxn) - 2, 0, len(lx) - 4)
    idx = i[:, None] + jnp.arange(4)
    xs = lx[idx]
    out = 0.0
    for j in range(4):
        w = jnp.ones_like(lxn)
        for m in range(4):
            if m != j:
                w = w * (lxn - xs[:, m]) / (xs[:, j] - xs[:, m])
        out = out + y[..., idx[:, j]] * w
    held = jnp.interp(x_new, x, y) if y.ndim == 1 else jax.vmap(lambda row: jnp.interp(x_new, x, row))(y)
    return jnp.where((x_new < x[0]) | (x_new > x[-1]), held, out)


# ------------------------------------------------------------------------------------------------------------
# FFTLog spherical Bessel transforms (velocileptors' SphericalBesselTransform, low-ringing)


class _Transform:
    """Spherical Bessel transforms from a log-spaced grid q, of orders 0 to n_orders - 1 (numpy kernels, once)."""

    def __init__(self, q, n_orders, fourier=False, real_nyquist=False):
        sqrtpi = np.sqrt(np.pi) / (2 * np.pi**2) if fourier else np.sqrt(np.pi)
        n_x = len(q)
        delta = np.log(q[-1] / q[0]) / (n_x - 1)
        n = 2 ** (int(np.ceil(np.log2(n_x))) + 1)
        self.q, self.n, self.left = q, n, (n - n_x) - (n - n_x) // 2
        ms = np.arange(0, n // 2 + 1)

        def uk(nu, z):
            return sqrtpi * np.exp(np.log(2) * (z - 2) + loggamma(0.5 * (nu + z)) - loggamma(0.5 * (3 + nu - z)))

        self.kernels = {}
        for ell in range(n_orders):
            tilt = max(0, 1.5 - ell)
            lnxy = delta / np.pi * np.angle(uk(ell, tilt + 1j * np.pi / delta))
            y = np.exp(lnxy - delta) * q / (q[0] * q[-1])
            u = uk(ell, tilt + 2j * np.pi / n / delta * ms) * np.exp(-2j * np.pi * lnxy / n / delta * ms)
            if real_nyquist:
                u[n // 2] = u[n // 2].real
            self.kernels[ell] = (tilt, y, u)

    def __call__(self, ell, f):
        """(y, transform) of f (..., n_x) at order ell."""
        tilt, y, u = self.kernels[ell]
        padded = jnp.zeros(f.shape[:-1] + (self.n,)).at[..., self.left:self.left + len(self.q)].set(
            f * self.q ** (3 - tilt))
        g = jnp.fft.irfft(jnp.conj(jnp.fft.rfft(padded) * u), n=self.n)
        return y, g[..., self.left:self.left + len(self.q)] * y ** (-tilt)


@functools.cache
def _grids():
    k = np.logspace(LPT.log10_k_min, LPT.log10_k_max, LPT.n_grid)
    q = np.logspace(-LPT.log10_k_max, -LPT.log10_k_min, LPT.n_grid)
    return k, q, _Transform(k, 5, fourier=True), _Transform(q, 5), _Transform(q, LPT.n_bessel, real_nyquist=True)


# ------------------------------------------------------------------------------------------------------------
# the no-wiggle spectrum (velocileptors' pnw_dst, Wallisch 2018)


def _dst(x):
    """scipy.fftpack.dst (type II, unnormalised)."""
    signs = (-1.0) ** jnp.arange(x.shape[-1])
    return jax.scipy.fft.dct(x * signs, type=2)[..., ::-1]


def _inverse_dst(y):
    """The inverse of `_dst` (velocileptors' idst(...) / 2N)."""
    signs = (-1.0) ** jnp.arange(y.shape[-1])
    return signs * jax.scipy.fft.idct(y[..., ::-1], type=2)


def _bump_edges_host(even, odd):
    """The BAO bump in the even and odd sine coefficients, as velocileptors finds it: (start, end) of the cut of each,
    the first index cut and the last."""
    from scipy.ndimage import gaussian_filter  # noqa: PLC0415
    from scipy.signal import argrelmax, argrelmin  # noqa: PLC0415

    edges = []
    for coefficients, extra in ((np.asarray(even), 10), (np.asarray(odd), 20)):
        d2 = gaussian_filter(np.gradient(np.gradient(coefficients)), LPT.nowiggle_smoothing)
        left, right = argrelmin(d2)[0][0], argrelmax(d2)[0][1]
        edges += [left - 2, right + extra - 1]
    return np.asarray(edges, dtype=np.int32)


@jax.custom_jvp
def _bump_edges(even, odd):
    return jax.pure_callback(_bump_edges_host, jax.ShapeDtypeStruct((4,), jnp.int32), even, odd,
                             vmap_method="sequential")


@_bump_edges.defjvp
def _bump_edges_jvp(primals, tangents):
    edges = _bump_edges(*primals)
    return edges, np.zeros(edges.shape, dtype=jax.dtypes.float0)


def _bridge(values, first, last):
    """values (n,) with values[first:last + 1] replaced by the not-a-knot cubic spline through the
    `LPT.nowiggle_window` points on each side, in the index."""
    w, gap = LPT.nowiggle_window, LPT.nowiggle_gap
    index = jnp.arange(len(values), dtype=float)
    left = jax.lax.dynamic_slice(index, (first - w,), (w,))
    right = jax.lax.dynamic_slice(index, (last + 1,), (w,))
    x = jnp.concatenate([left, right])
    y = jnp.concatenate([jax.lax.dynamic_slice(values, (first - w,), (w,)),
                         jax.lax.dynamic_slice(values, (last + 1,), (w,))])
    m = _second_derivatives(x, y, "not-a-knot")
    region = first + jnp.arange(gap)
    filled = jnp.where(region <= last, _spline(x, y, m, region.astype(float)),
                       values[jnp.clip(region, 0, len(values) - 1)])
    return jax.lax.dynamic_update_slice(values, filled, (first,))


def no_wiggle(k, p):
    """velocileptors' pnw_dst: the no-wiggle spectrum at k (h/Mpc) of p ((Mpc/h)^3), zero outside
    [LPT.nowiggle_k_min, LPT.nowiggle_k_max]."""
    n = 2**LPT.nowiggle_log2_n
    ks = jnp.linspace(LPT.nowiggle_k_min, LPT.nowiggle_k_max, n)
    lk, lnkp = jnp.asarray(k), jnp.log(k * p)
    m = _second_derivatives(lk, lnkp, "not-a-knot")
    inside = (ks >= k[0]) & (ks <= k[-1])
    lnps = jnp.where(inside, _spline(lk, lnkp, m, ks), 0.0)
    coefficients = _dst(lnps)
    odd, even = coefficients[1::2], coefficients[0::2]
    edges = _bump_edges(jax.lax.stop_gradient(even), jax.lax.stop_gradient(odd))
    iis = jnp.arange(len(odd), dtype=float)
    divide = jnp.where(iis == 0, 1.0, iis)
    smooth_even = _bridge(iis**2 * even, edges[0], edges[1]) / divide**2
    smooth_odd = _bridge(iis**2 * odd, edges[2], edges[3]) / divide**2
    smooth = jnp.zeros(n).at[0::2].set(smooth_even.at[0].set(even[0])).at[1::2].set(smooth_odd.at[0].set(odd[0]))
    pnw_grid = jnp.exp(_inverse_dst(smooth)) / ks
    # velocileptors evaluates the spline through the fine grid at k: a cubic on 4 neighbours, to rounding there
    step = ks[1] - ks[0]
    j = jnp.clip(jnp.floor((k - ks[0]) / step).astype(int) - 1, 0, n - 4)
    t = (k - ks[j]) / step
    weights = [-(t - 1) * (t - 2) * (t - 3) / 6, t * (t - 2) * (t - 3) / 2, -t * (t - 1) * (t - 3) / 2,
               t * (t - 1) * (t - 2) / 6]
    value = sum(w * pnw_grid[j + i] for i, w in enumerate(weights))
    return jnp.where((k >= LPT.nowiggle_k_min) & (k <= LPT.nowiggle_k_max), value, 0.0)


# ------------------------------------------------------------------------------------------------------------
# the q functions and the twelve spectra (velocileptors' QFuncFFT and KECLEFT)


def _tables(k_in, p_in):
    """The twelve spectra on velocileptors' grid at D = 1, linear and one-loop parts: (lin, loop), (12, n_grid)."""
    kint, qint, sph_k, sph_q, sph_terms = _grids()
    p = _log_interp(k_in, p_in, jnp.asarray(kint)) * np.exp(-((kint / LPT.cutoff) ** 2))

    def xi(ell, n, values=None):
        _, transformed = sph_k(ell, (p if values is None else values) * kint**n)
        y = sph_k.kernels[ell][1]
        return _cubic_log(jnp.asarray(qint), jnp.asarray(y), transformed)

    def template(ell, values):
        _, transformed = sph_q(ell, values)
        return _cubic_log(jnp.asarray(kint), jnp.asarray(sph_q.kernels[ell][1]), transformed)

    xi00, xi1m1, xi0m2, xi2m2 = xi(0, 0), xi(1, -1), xi(0, -2), xi(2, -2)
    xi20, xi40, xi11, xi31, xi3m1, xi22 = xi(2, 0), xi(4, 0), xi(1, 1), xi(3, 1), xi(3, -1), xi(2, 2)
    x_lin = 2 / 3 * (xi0m2[0] - xi0m2 - xi2m2)
    y_lin = 2 * xi2m2
    u_lin, cor = -xi1m1, xi00
    j2, j3, j4 = 2 * xi1m1 / 15 - 0.2 * xi3m1, -0.2 * xi1m1 - 0.2 * xi3m1, xi3m1
    v = 4 * j2 * xi20
    xs2 = 4 * j3**2
    ys2 = 6 * j2**2 + 8 * j2 * j3 + 4 * j2 * j4 + 4 * j3**2 + 8 * j3 * j4 + 2 * j4**2
    zeta = 2 * (4 * xi00**2 / 45 + 8 * xi20**2 / 63 + 8 * xi40**2 / 35)
    chi = 4 * xi20**2 / 3
    f = 4 * np.pi
    q1 = template(0, f * (8 / 15 * xi00**2 - 16 / 21 * xi20**2 + 8 / 35 * xi40**2))
    q2 = template(0, f * (4 / 5 * xi00**2 - 4 / 7 * xi20**2 - 8 / 35 * xi40**2 - 4 / 5 * xi11 * xi1m1
                          + 4 / 5 * xi31 * xi3m1))
    q5 = template(0, f * (2 / 3 * xi00**2 - 2 / 3 * xi20**2 - 2 / 5 * xi11 * xi1m1 + 2 / 5 * xi31 * xi3m1))
    q8 = template(0, f * (2 / 3 * xi00**2 - 2 / 3 * xi20**2))
    qs2 = template(0, f * (-4 / 15 * xi00**2 + 20 / 21 * xi20**2 - 24 / 35 * xi40**2))
    r1_0, r1_2, r1_4 = template(0, xi00 / qint), template(2, xi20 / qint), template(4, xi40 / qint)
    r2_1, r2_3 = template(1, xi1m1 / qint), template(3, xi3m1 / qint)
    r1 = kint**2 * p * (8 / 15 * r1_0 - 16 / 21 * r1_2 + 8 / 35 * r1_4)
    r2 = kint**2 * p * (-2 / 15 * r1_0 - 2 / 21 * r1_2 + 8 / 35 * r1_4 + kint * 2 / 5 * r2_1 - kint * 2 / 5 * r2_3)
    p3 = (kint**2 * template(0, 24 / 5 * xi00 / qint) + kint * template(1, -16 / 5 * xi11 / qint)
          + kint**2 * template(2, -20 / 7 * xi20 / qint) + template(2, 4 * xi22 / qint)
          + kint * template(3, -24 / 5 * xi31 / qint) + kint**2 * template(4, 72 / 35 * xi40 / qint))
    rb3 = 2 * 2 / 63 * p3

    lin = jnp.zeros((N_COLUMNS, LPT.n_grid)).at[0].set(p).at[1].set(2 * p).at[2].set(p)
    connected = jnp.zeros((N_COLUMNS, LPT.n_grid))
    connected = connected.at[0].set(9 / 98 * q1 + 10 / 21 * r1 + 3 / 7 * (2 * r2 + q2))
    connected = connected.at[1].set(10 / 21 * r1 + 1 / 7 * (6 * r1 + 12 * r2 + 6 * q5))
    connected = connected.at[2].set(6 / 7 * (r1 + r2)).at[3].set(3 / 7 * q8).at[6].set(2 / 7 * qs2)
    connected = connected.at[10].set(2 * rb3 * p).at[11].set(2 * rb3 * p)

    def mu(power_of_mu, ell):
        return {0: float(ell == 0), 1: float(ell == 1), 2: 1 / 3 * (ell == 0) - 2 / 3 * (ell == 2),
                3: 0.6 * (ell == 1) - 0.4 * (ell == 3),
                4: 0.2 * (ell == 0) - 4 / 7 * (ell == 2) + 8 / 35 * (ell == 4)}[power_of_mu]

    def transform(rows_of, orders):
        """sum over ell of 4 pi times the transform of the integrands (minus their last value) at kint."""
        total = jnp.zeros((N_COLUMNS, LPT.n_grid))
        for ell in orders:
            integrands = jnp.zeros((N_COLUMNS, LPT.n_grid))
            for row, value in rows_of(ell).items():
                integrands = integrands.at[row].set(value)
            integrands = integrands - integrands[:, -1:]
            y, transformed = sph_terms(ell, integrands)
            inside = (kint >= y[0]) & (kint <= y[-1])
            at = jax.vmap(lambda row: jnp.interp(jnp.asarray(kint), jnp.asarray(y), row))(transformed)
            total = total + 4 * np.pi * jnp.where(inside, at, jnp.nan)
        return total

    p_k0 = transform(lambda ell: {5: mu(0, ell) * 0.5 * cor**2, 8: mu(0, ell) * chi, 9: mu(0, ell) * zeta}, [0])
    p_k1 = transform(lambda ell: {4: mu(1, ell) * (-2 * u_lin * cor), 7: mu(1, ell) * (-2 * v)}, [1])
    p_k2 = transform(lambda ell: {2: mu(0, ell) * (-0.5 * x_lin * cor) + mu(2, ell) * (-0.5 * y_lin * cor
                                                                                       - u_lin**2),
                                  3: mu(2, ell) * (-u_lin**2), 6: mu(0, ell) * (-xs2) + mu(2, ell) * (-ys2)},
                     range(3))
    p_k3 = transform(lambda ell: {1: mu(1, ell) * u_lin * x_lin + mu(3, ell) * u_lin * y_lin}, range(LPT.n_bessel))
    p_k4 = transform(lambda ell: {0: mu(0, ell) * x_lin**2 / 8 + mu(2, ell) * x_lin * y_lin / 4
                                  + mu(4, ell) * y_lin**2 / 8}, range(LPT.n_bessel))
    loop = connected + p_k0 + kint * p_k1 + kint**2 * p_k2 + kint**3 * p_k3 + kint**4 * p_k4
    sigma2 = jnp.interp(LPT.r_bao, jnp.asarray(qint), x_lin + y_lin)
    return lin, loop, sigma2


def lpt_table(k, p, growth):
    """velocileptors' RKECLEFT table at growth factors D: (n_D, n_k, 12), for k in h/Mpc and p in (Mpc/h)^3 the
    linear spectrum today; k is also the table's own grid (CCL's)."""
    kint = jnp.asarray(_grids()[0])
    lin_w, loop_w, sigma2 = _tables(k, p)
    lin_nw, loop_nw, _ = _tables(k, no_wiggle(k, p))

    def at_k(values):
        return jax.vmap(lambda row: jnp.interp(k, kint, row))(values).T              # (n_k, 12)

    lin_w, loop_w, lin_nw, loop_nw = (at_k(v) for v in (lin_w, loop_w, lin_nw, loop_nw))

    def one(d):
        damp_exp = -0.5 * k**2 * d**2 * sigma2
        damp = jnp.exp(damp_exp)[:, None]
        wiggle, smooth = d**2 * lin_w + d**4 * loop_w, d**2 * lin_nw + d**4 * loop_nw
        return smooth + damp * (wiggle - smooth) - (damp_exp[:, None] * damp) * (d**2 * lin_w - d**2 * lin_nw)

    return jax.vmap(one)(jnp.asarray(growth))


# ------------------------------------------------------------------------------------------------------------
# CCL's calculator


# CCL's templates: name -> (column of lpt_table, factor, power of k^2); None: zero
_LPT_TEMPLATES = {
    "m:m": (1, 1.0, 0), "m:b1": (2, 0.5, 0), "m:b2": (4, 0.5, 0), "m:b3nl": (11, 0.25, 0), "m:bs": (7, 0.25, 0),
    "m:bk2": (1, 0.5, 1), "b1:b1": (3, 1.0, 0), "b1:b2": (5, 0.5, 0), "b1:b3nl": (12, 0.25, 0),
    "b1:bs": (8, 0.25, 0), "b1:bk2": (2, 0.25, 1), "b2:b2": (6, 1.0, 0), "b2:b3nl": None, "b2:bs": (9, 0.25, 0),
    "b2:bk2": (4, 0.25, 1), "b3nl:b3nl": None, "b3nl:bs": None, "b3nl:bk2": None, "bs:bs": (10, 0.25, 0),
    "bs:bk2": (7, 0.25, 1), "bk2:bk2": (1, 0.25, 2)}


def _template_name(kind, templates):
    """CCL's name of a template, either order; None for one that vanishes; a ValueError for an unknown one."""
    if kind not in templates:
        kind = ":".join(kind.split(":")[::-1])
        if kind not in templates:
            raise ValueError(f"Pk template {kind} not valid")
    return None if templates[kind] is None else kind


class LagrangianPTCalculator(eqx.Module):
    r"""Lagrangian one-loop spectra of galaxies and matter, as CCL's `LagrangianPTCalculator` (module docstring).

    The galaxy overdensity is CCL's expansion, $\delta_g = b_1 \delta + \frac{b_2}{2}\delta^2 + \frac{b_s}{2}s^2 +
    \frac{b_{3\mathrm{nl}}}{2} O_3 + \frac{b_{k^2}}{2}\nabla^2\delta$, the Eulerian $b_1$ turned into the Lagrangian
    $b_1 - 1$. `b1_pk_kind` and `bk2_pk_kind` choose the spectrum of the leading terms: `"nonlinear"` (the
    cosmology's), `"linear"` or `"pt"` (the Lagrangian one-loop spectrum itself). `k_cutoff` multiplies every spectrum
    by $\exp[-(k/k_\mathrm{cutoff})^{n}]$, $n$ = `n_exp_cutoff`. Intrinsic alignments are not available, as in CCL.
    Calculators are immutable: `update_ingredients` returns a new one.
    """

    k_s: np.ndarray
    a_s: np.ndarray
    k_cutoff: float
    n_exp_cutoff: float
    b1_pk_kind: str = eqx.field(static=True)
    bk2_pk_kind: str = eqx.field(static=True)
    table: jax.Array                    # (n_a, n_k, 12), Mpc^3: velocileptors' twelve spectra, CCL's columns 1-12
    leading: dict

    def __init__(self, *, cosmo=None, log10k_min=-4, log10k_max=2, nk_per_decade=LPT.k_per_decade, a_arr=None,
                 k_cutoff=None, n_exp_cutoff=4, b1_pk_kind="nonlinear", bk2_pk_kind="nonlinear"):
        for kind in (b1_pk_kind, bk2_pk_kind):
            if kind not in _KINDS:
                raise ValueError(f"Unknown P(k) prescription {kind}: one of {_KINDS}")
        self.k_s = np.logspace(log10k_min, log10k_max, int((log10k_max - log10k_min) * nk_per_decade))
        from boltzemu.constants import PERTURBATION  # noqa: PLC0415

        self.a_s = (np.linspace(PERTURBATION.a_min, 1.0, PERTURBATION.n_a) if a_arr is None
                    else np.asarray(a_arr, dtype=float))
        self.k_cutoff, self.n_exp_cutoff = k_cutoff, n_exp_cutoff
        self.b1_pk_kind, self.bk2_pk_kind = b1_pk_kind, bk2_pk_kind
        self.table, self.leading = None, {}
        if cosmo is not None:
            self.table, self.leading = self._ingredients(cosmo)

    def _ingredients(self, cosmo):
        h = cosmo.h
        k_h = jnp.asarray(self.k_s) / h
        today = cosmo.linear_matter_power(self.k_s, 1.0) * h**3
        growth = power.growth_factor(cosmo, self.a_s)
        table = lpt_table(k_h, today, growth) / h**3
        z = 1 / self.a_s - 1
        leading = {}
        for kind in {self.b1_pk_kind, self.bk2_pk_kind} - {"pt"}:
            leading[kind] = (cosmo._nonlinear_power if kind == "nonlinear" else cosmo._linear_power)(self.k_s, z)
        return table, leading

    def update_ingredients(self, cosmo):
        r"""The calculator for another cosmology (a new object)."""
        return eqx.tree_at(lambda c: (c.table, c.leading), self, self._ingredients(cosmo),
                           is_leaf=lambda x: x is None)

    def _column(self, i):
        """CCL's lpt_table[:, :, i] (column 0 being k): (n_a, n_k)."""
        return self.table[:, :, i - 1]

    def _check(self):
        if self.table is None:
            raise ValueError("no cosmology yet: give cosmo=, or use update_ingredients(cosmo)")

    def _pgg(self, tr1, tr2):
        z = jnp.asarray(1 / self.a_s - 1)
        b11, b21, bs1, bk21, b3nl1 = (tr1.bias(n, z) for n in ("b1", "b2", "bs", "bk2", "b3nl"))
        b12, b22, bs2, bk22, b3nl2 = (tr2.bias(n, z) for n in ("b1", "b2", "bs", "bk2", "b3nl"))
        bl11, bl12 = b11 - 1, b12 - 1
        c = self._column
        k2 = self.k_s**2
        if self.b1_pk_kind == "pt":
            pgg = c(1) + ((bl11 + bl12)[:, None] * 0.5 * c(2) + (bl11 * bl12)[:, None] * c(3))
        else:
            pgg = (b11 * b12)[:, None] * self.leading[self.b1_pk_kind]
        pdmd2, pd1d2, pd2d2 = 0.5 * c(4), 0.5 * c(5), c(6)
        pdms2, pd1s2, pd2s2, ps2s2 = 0.25 * c(7), 0.25 * c(8), 0.25 * c(9), 0.25 * c(10)
        pdmo3, pd1o3 = 0.25 * c(11), 0.25 * c(12)
        pgg = pgg + ((b21 + b22)[:, None] * pdmd2 + (bs1 + bs2)[:, None] * pdms2
                     + (bl11 * b22 + bl12 * b21)[:, None] * pd1d2 + (bl11 * bs2 + bl12 * bs1)[:, None] * pd1s2
                     + (b21 * b22)[:, None] * pd2d2 + (b21 * bs2 + b22 * bs1)[:, None] * pd2s2
                     + (bs1 * bs2)[:, None] * ps2s2 + (b3nl1 + b3nl2)[:, None] * pdmo3
                     + (bl11 * b3nl2 + bl12 * b3nl1)[:, None] * pd1o3)
        if self.bk2_pk_kind != "pt":
            pgg = pgg + (b12 * bk21 + b11 * bk22)[:, None] * 0.5 * self.leading[self.bk2_pk_kind] * k2
        else:
            pdmdm, pdmd1 = c(1), 0.5 * c(2)
            pgg = pgg + ((bk21 + bk22)[:, None] * 0.5 * pdmdm * k2 + (bl12 * bk21 + bl11 * bk22)[:, None] * 0.5
                         * pdmd1 * k2 + (b22 * bk21 + b21 * bk22)[:, None] * pdmd2 * k2
                         + (bs2 * bk21 + bs1 * bk22)[:, None] * pdms2 * k2
                         + (bk21 * bk22)[:, None] * 0.25 * pdmdm * k2**2)
        return pgg

    def _pgm(self, trg):
        z = jnp.asarray(1 / self.a_s - 1)
        b1, b2, bs, bk2, b3nl = (trg.bias(n, z) for n in ("b1", "b2", "bs", "bk2", "b3nl"))
        c = self._column
        if self.b1_pk_kind == "pt":
            pgm = c(1) + (b1 - 1)[:, None] * 0.5 * c(2)
        else:
            pgm = b1[:, None] * self.leading[self.b1_pk_kind]
        pdmk2 = 0.5 * (c(1) if self.bk2_pk_kind == "pt" else self.leading[self.bk2_pk_kind]) * self.k_s**2
        return pgm + (b2[:, None] * 0.5 * c(4) + bs[:, None] * 0.25 * c(7) + b3nl[:, None] * 0.25 * c(11)
                      + bk2[:, None] * pdmk2)

    def get_pk2d_template(self, kind, *, extrap_order_lok=1, extrap_order_hik=2):
        r"""The spectrum multiplying a pair of biases, such as "b1:b2", as a `Pk2D` of $P$ (CCL's templates, from
        CCL's columns and factors); None for a pair that vanishes ("b2:b3nl", "b3nl:b3nl", ...). The cutoff applies
        to "m:m" only, as in CCL."""
        name = _template_name(kind, _LPT_TEMPLATES)
        if name is None:
            return None
        self._check()
        c, k2 = self._column, self.k_s**2
        if name == "m:m":
            p = c(1) * (1.0 if self.k_cutoff is None else jnp.exp(-((self.k_s / self.k_cutoff) ** self.n_exp_cutoff)))
        else:
            column, factor, power_k2 = _LPT_TEMPLATES[name]
            p = factor * c(column) * k2**power_k2
        return Pk2D(a_arr=self.a_s, lk_arr=jnp.log(self.k_s), pk_arr=p, is_logp=False,
                    extrap_order_lok=extrap_order_lok, extrap_order_hik=extrap_order_hik)

    def get_biased_pk2d(self, tracer1, *, tracer2=None, extrap_order_lok=1, extrap_order_hik=2):
        r"""$P(k, a)$ of two tracers (`PTNumberCountsTracer` or `PTMatterTracer`) as a `Pk2D`, as CCL's."""
        self._check()
        tracer2 = tracer1 if tracer2 is None else tracer2
        types = (tracer1.type, tracer2.type)
        if "IA" in types:
            raise ValueError("Intrinsic alignments not implemented in LagrangianPTCalculator (as in CCL)")
        if types == ("NC", "NC"):
            p = self._pgg(tracer1, tracer2)
        elif "NC" in types:
            p = self._pgm(tracer1 if tracer1.type == "NC" else tracer2)
        else:
            p = self._column(1)
        if self.k_cutoff is not None:
            p = p * jnp.exp(-((self.k_s / self.k_cutoff) ** self.n_exp_cutoff))
        return Pk2D(a_arr=self.a_s, lk_arr=jnp.log(self.k_s), pk_arr=p, is_logp=False,
                    extrap_order_lok=extrap_order_lok, extrap_order_hik=extrap_order_hik)
