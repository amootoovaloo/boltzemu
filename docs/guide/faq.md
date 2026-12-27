# FAQ

Short answers to the questions that come up first, each with a link to the full story.

## "… is outside the training range of this emulator"

The emulators cover a box of parameters, and a cosmology outside it is refused rather than extrapolated; the message
gives the range. Three ways on:

- stay inside the box, which the [emulators' boxes](class-and-ccl.md) list for each model;
- for a sampler, load the emulators with `outside_box="nan"`, so that only the points outside become NaN and the
  sampler rejects them:

    ```python
    transfer = bp.emulator.load("default/transfer", outside_box="nan")
    cosmo = bp.Cosmology(
        omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81,
        transfer_function=transfer,
    )
    ```

- train emulators on a box of your own ([build your own set](../tutorials/emulation/03_train_your_own.ipynb)).

## Why is the first call slow?

JAX compiles each function on its first call, which takes a second or two; every later call reuses it and takes
milliseconds. Compile your computation once with `jax.jit` and keep the arrays of $k$, $\ell$ and redshifts fixed
([compiling and speed](speed.md)).

## "TracerArrayConversionError" inside `jax.jit`

A tracer's redshifts set the grid of the Limber integral, so they must be known when the function is compiled.
Keep them fixed (a NumPy array outside the function) and pass the values of $n(z)$ as arguments
([tracers inside a compiled function](speed.md#tracers-inside-a-compiled-function)).

## Why do boltzemu and CCL differ by a few hundredths of a percent?

Two settings differ by default: CCL's neutrino temperature, and CCL's CLASS run in place of the emulator.
`bp.to_ccl(cosmo)` gives pyccl the same universe as boltzemu, every parameter passed, and the two then agree to the
emulators' accuracy ([coming from CCL](from-ccl.md), [CLASS, emulators and CCL](class-and-ccl.md)).

## Why are my numbers off by powers of $h$?

boltzemu uses CCL's units, with no $h$: $k$ in $\mathrm{Mpc}^{-1}$, $P$ in $\mathrm{Mpc}^3$, masses in $M_\odot$. CAMB's
`get_matter_power_spectrum` and many papers use $h\,\mathrm{Mpc}^{-1}$ and $h^{-3}\mathrm{Mpc}^3$
([units with $h$](units.md#units-with-h)).

## Does boltzemu need double precision?

Yes, and it switches it on itself: importing boltzemu sets JAX to 64-bit floats, which percent-level accuracy needs.
Keep that setting, also when other code imports JAX first.

## How do I run it on a GPU?

Install JAX's GPU build (the `gpu` extra of the [installation](../installation.md), NVIDIA on Linux), then choose the
device; the same code runs unchanged, and `jax.vmap` evaluates many cosmologies as one batch:

```python
bp.set_device("gpu")  # or "cpu", or "auto" (the default: the GPU if there is one)
```

## Do I need CLASS or CCL installed?

No: boltzemu computes everything itself. `classy` is needed only to compare with CLASS or to build emulators of your
own, and `pyccl` only to compare with CCL or to use `bp.to_ccl`. Each extra of the [installation](../installation.md)
says what it adds; without one, the functions that need it say what to install.

## How many cosmologies at once?

As many as fit in memory: `jax.vmap` over a function of the parameters evaluates them in one call, 100 linear spectra
of 1000 wavenumbers in about 60 ms on one CPU ([compiling and speed](speed.md)).

## Can I run a tutorial without installing anything?

Yes: "Open in Colab", beside a tutorial's title, runs it on Google Colab. Its first cell installs boltzemu and what
the page needs there, and does nothing elsewhere. The two tutorials that read the default set's own CLASS runs
([the ΛCDM emulator](../tutorials/emulation/01_emulator.ipynb) and
[neutrinos, dark energy](../tutorials/emulation/02_emulator_extensions.ipynb)) run where those runs are.
