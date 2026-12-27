"""Time boltzemu on the CPU or a GPU: ln P(k, z) for a batch of cosmologies (jit + vmap), its gradient, and the
3x2pt angular spectra with their Jacobian.

    uv run python scripts/benchmark.py --device cpu
    uv run --extra gpu python scripts/benchmark.py --device gpu --batch 1 64 1024 8192

Prints the device, then for each batch size the compilation time and the time per call (median of
--repeats calls). Float64 throughout, as boltzemu runs; consumer GPUs are much slower in float64 than
data-centre ones (A100, H100).
"""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

import boltzemu as bp
from boltzemu.emulator.core.setconfig import MODEL_INPUTS, load_set_config

CONFIG = load_set_config()  # the shipped set: its training boxes

CASES = {"lcdm": {}, "nu": {}, "nu_w": {}, "nu_w0wa": {}}


def draws(model, n, seed=0):
    """n parameter rows drawn uniformly in the model's training box, shape (n, n_parameters)."""
    names = MODEL_INPUTS[model]
    ranges = CONFIG.model_ranges(model)
    low, high = (np.array([ranges[p][i] for p in names]) for i in (0, 1))
    return jnp.asarray(np.random.default_rng(seed).uniform(low, high, size=(n, len(names))))


def cosmology(model, row):
    """The Cosmology of one row. Batched over rows (not over Cosmology objects), parameters the model does
    not vary (w0 = -1 for "nu") stay fixed numbers, so the model's own networks are used."""
    values = dict(zip(MODEL_INPUTS[model], row))
    return bp.Cosmology(
        n_s=0.965, sigma8=0.81, transfer_function="emulator", mass_split="equal", **values, **CASES[model]
    )


def timed(function, *args, repeats):
    """Compilation time (first call) and the median time of the next calls, in seconds."""
    start = time.perf_counter()
    jax.block_until_ready(function(*args))
    compile_time = time.perf_counter() - start
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        jax.block_until_ready(function(*args))
        times.append(time.perf_counter() - start)
    return compile_time, float(np.median(times))


def power_benchmark(model, batches, repeats):
    k, z = jnp.logspace(-4, 0, 500), jnp.array([0.0, 0.5, 1.0, 2.0])

    def log_power(row):
        return jnp.log(cosmology(model, row).linear_matter_power(k, 1 / (1 + z)))

    spectra = jax.jit(jax.vmap(log_power))
    gradient = jax.jit(jax.vmap(jax.grad(lambda row: jnp.sum(log_power(row)))))
    print(f"\nlinear P(k, z), model {model!r}, {len(k)} k x {len(z)} z per cosmology")
    print(f"{'batch':>7}  {'compile P':>10}  {'P per call':>11}  {'per cosmology':>14}  {'grad per call':>14}")
    for n in batches:
        batch = draws(model, n)
        compile_p, run_p = timed(spectra, batch, repeats=repeats)
        _, run_g = timed(gradient, batch, repeats=repeats)
        print(f"{n:7d}  {compile_p:9.2f}s  {1e3 * run_p:9.2f}ms  {1e6 * run_p / n:12.1f}µs  {1e3 * run_g:12.2f}ms")


def angular_benchmark(repeats):
    z = jnp.linspace(0, 3, 400)
    lens = [jnp.exp(-0.5 * ((z - m) / (0.04 * (1 + m))) ** 2) for m in (0.3, 0.5, 0.7)]
    sources = [jnp.exp(-0.5 * ((z - m) / (0.1 * (1 + m))) ** 2) for m in (0.4, 0.7, 1.0, 1.3)]
    ell = jnp.geomspace(20, 2000, 20)

    def data(p):
        cosmo = bp.Cosmology(
            omega_cdm=p[0],
            omega_b=0.0224,
            h=0.67,
            n_s=0.965,
            sigma8=p[1],
            m_nu=0.1,
            w0=p[2],
            wa=p[3],
            transfer_function="emulator",
            matter="total",
        )
        tracers = [bp.NumberCounts(z, n, 1.4 * jnp.ones_like(z), rsd=True) for n in lens] + [
            bp.WeakLensing(z, n, 0.5 * jnp.ones_like(z)) for n in sources
        ]
        return bp.covariances.data_vector(bp.angular_cl_matrix(cosmo, tracers, ell))

    fiducial = jnp.array([0.12, 0.81, -0.9, -0.5])
    compile_d, run_d = timed(jax.jit(data), fiducial, repeats=repeats)
    compile_j, run_j = timed(jax.jit(jax.jacfwd(data)), fiducial, repeats=repeats)
    print(f"\n3x2pt, 7 tracers, 28 spectra at {len(ell)} ell, nu_w0wa")
    print(f"  data vector: {1e3 * run_d:.1f} ms per call (compilation {compile_d:.1f} s)")
    print(f"  Jacobian in 4 parameters: {1e3 * run_j:.1f} ms per call (compilation {compile_j:.1f} s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "gpu"))
    parser.add_argument("--model", default="nu_w0wa", choices=tuple(CASES))
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 16, 128, 1024])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--skip-angular", action="store_true", help="time only P(k, z)")
    arguments = parser.parse_args()

    chosen = bp.set_device(arguments.device)
    print(f"device: {chosen} ({chosen.device_kind}); JAX {jax.__version__}; float64: {jax.config.jax_enable_x64}")
    power_benchmark(arguments.model, arguments.batch, arguments.repeats)
    if not arguments.skip_angular:
        angular_benchmark(arguments.repeats)


if __name__ == "__main__":
    main()
