# Compiling and speed

boltzemu is written in JAX, which compiles each function the first time it is called. The first call takes a second
or two; every later call reuses the compiled function and takes milliseconds. Written once as a function of the
parameters, a computation is then fast for any number of cosmologies, in a fit, a forecast or a sampler.

## The pattern

Write the computation as a function of the parameters, compile it with `jax.jit`, and call it as often as needed:

```python
import jax
import jax.numpy as jnp
import boltzemu as bp

k = jnp.logspace(-4, 1, 1000)  # Mpc^-1


@jax.jit
def power(omega_cdm, sigma8):
    cosmo = bp.Cosmology(
        omega_cdm=omega_cdm, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=sigma8
    )
    return cosmo.linear_matter_power(k, 1.0)


power(0.12, 0.81)  # (1)!
power(0.13, 0.80)  # (2)!
```

1. The first call compiles: about 1.4 s.
2. Every later call, with any parameter values: about 1 ms.

The same function evaluates many cosmologies at once with `jax.vmap`, and gives exact derivatives with `jax.grad`
or `jax.jacfwd`:

```python
many = jax.jit(jax.vmap(power))  # 100 cosmologies in one call
spectra = many(jnp.linspace(0.10, 0.14, 100), jnp.full(100, 0.81))

# dP/d omega_cdm and dP/d sigma8, exact
derivatives = jax.jit(jax.jacfwd(power, argnums=(0, 1)))(0.12, 0.81)
```

## How fast

Measured on one CPU (Apple M3 Ultra), with the default emulators:

<div class="bz-nowrap" markdown>

| Computation | First call | Every later call |
|:---|:---|:---|
| Linear $P(k)$, 1000 values of $k$ | 1.4 s | 1.0 ms |
| Halofit $P(k)$, 1000 values of $k$ | 1.6 s | 1.2 ms |
| HMcode-2020 $P(k)$, 1000 values of $k$ | 2.4 s | 3.1 ms |
| Linear $P(k)$ of 100 cosmologies (`vmap`) | 1.7 s | 55 ms |
| Shear $C_\ell$, 50 multipoles | 2.0 s | 7.5 ms |
| Derivatives of that $C_\ell$ in 5 parameters | 3.3 s | 29 ms |
| Halo-model $P(k)$, 100 values of $k$ | 3.2 s | 4.3 ms |

</div>

One CLASS run takes about a second, so the compiling is paid back after one or two spectra. The derivatives in five
parameters cost about four times one spectrum, where finite differences need at least ten more. The
[checks against CCL](../tutorials/checks/02_against_ccl.ipynb) measure boltzemu against CCL function by function,
1.5 to 50 times faster once compiled.

## What compiles again

A compiled function is reused as long as its inputs keep their shapes and its options stay the same:

<div class="bz-nowrap" markdown>

| Change | Compiles again? | Time |
|:---|:---|:---|
| Other parameter values: $\omega_\mathrm{cdm}$, $\sigma_8$, $\sum m_\nu$, ... | no | 1.0 ms |
| Other values of $k$, as many of them | no | 1.0 ms |
| Another number of $k$, $\ell$ or redshifts | yes | 0.4 s |
| Another option, such as the nonlinear model | yes, once | 1.6 s |
| Another $n(z)$ on the same redshifts | no | 7.5 ms |

</div>

The options are those chosen by name: `matter_power_spectrum`, `transfer_function`, `mass_split`. The times are
those of a linear $P(k)$ at 1000 values of $k$, and of a shear $C_\ell$ at 50 multipoles for the last row.

So keep the arrays of $k$, $\ell$ and redshifts fixed through a run, and choose the options outside the compiled
function.

## Tracers inside `jit`

The redshift grid of the Limber integral is set from the tracers' redshifts when the function is compiled, so those
redshifts must be known then. Keep them fixed and pass the values of $n(z)$ (and of the biases) as arguments, building
the tracer inside the function:

```python
import numpy as np

z = np.linspace(0.01, 3, 300)  # fixed: a NumPy array, known when compiling
ell = np.geomspace(10, 3000, 50)


@jax.jit
def shear_cl(omega_cdm, nz):
    cosmo = bp.Cosmology(
        omega_cdm=omega_cdm, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81
    )
    source = bp.WeakLensingTracer(cosmo, dndz=(z, nz))
    return bp.angular_cl(cosmo, source, source, ell)


nz = jnp.exp(-0.5 * ((z - 0.8) / 0.2) ** 2)
cl = shear_cl(0.12, nz)  # 2 s the first time, then 7.5 ms for any n(z)
```

Derivatives then reach $n(z)$ too: its mean, its width, or each of its values. A whole tracer passed as an argument
of `jax.jit` is refused, since its redshifts would then be unknown when compiling.

## Without `jit`

Calls written as in CCL work without `jax.jit`: boltzemu compiles each spectrum on its first call and reuses it, so a
new cosmology costs about 2 ms for a linear spectrum (1.5 s the first time) and 4 ms for HMcode-2020. That is simplest
for a script that computes spectra. For a longer computation, such as an angular spectrum, `jax.jit` around the whole
is two to three times faster, since it compiles the computation as one; curved universes and other values of
$N_\mathrm{eff}$ or $T_\mathrm{CMB}$ gain more.

```python
cosmo = bp.Cosmology(
    omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81
)
pk = cosmo.linear_matter_power(k, 1.0)  # 1.5 s the first time, then 2 ms
```

## Timing it yourself

JAX returns a result before it has finished computing it, so a timing needs `.block_until_ready()`, and the first
call should be left out:

```python
import time

power(0.12, 0.81).block_until_ready()  # compile first
start = time.perf_counter()
power(0.13, 0.80).block_until_ready()
print(f"{1e3 * (time.perf_counter() - start):.1f} ms")
```

On a GPU (`bp.set_device("gpu")`, the `gpu` extra of the [installation](../installation.md)), the same code runs
unchanged; `vmap` evaluates many cosmologies as one batch.
