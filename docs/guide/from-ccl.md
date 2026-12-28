# Coming from CCL

boltzemu has CCL's names, signatures, units and defaults, so a CCL script runs with one line changed:

```python
import pyccl as ccl                  # before
from boltzemu import jaxccl as ccl   # after
```

Everything else reads the same: `ccl.Cosmology`, `ccl.angular_cl`, `ccl.halos`, `ccl.nl_pt`, `ccl.Pk2D` and the
rest. CCL's own example notebooks run this way, side by
side with CCL, in [CCL's examples](../tutorials/ccl_examples/01_distances.ipynb). This page gathers everything that
differs, each difference checked against an exact result: a brute-force integral, an analytic transform or CCL's own
exact method.

## What changes

<div class="bz-nowrap" markdown>

| | CCL | boltzemu |
|---|---|---|
| Language | C and NumPy | JAX: `jit`, `grad` and `vmap` on every parameter, tracers' included |
| Speed | every call computed anew | compiled once with `jax.jit`, then milliseconds ([compiling and speed](speed.md)) |
| Derivatives | finite differences | exact, with `jax.grad` and `jax.jacfwd` |
| Linear spectrum | CLASS, CAMB or a fit | the emulators of CLASS, `"emulator"` by default; the fits are there too |
| Nonlinear spectrum | halofit, or HMcode from CAMB | halofit and HMcode-2020, both in JAX, at every $k$ |
| Parameters | any value | inside the emulators' training box |
| Neutrino temperature | `T_ncdm` = 0.71611 | `T_ncdm` = 0.71637, from $N_\mathrm{eff} = 3.044$ |
| Massive neutrinos | all matter for every tracer | all matter by default; `matter="cb"` for galaxies |
| Halo-model galaxies | the plain product of profiles by default | the galaxies' own pairing, `Profile2ptHOD`, by default |
| Limber integral | adaptive quadrature to a tolerance | a fixed grid, the same at every call, so it can be compiled |
| Correlation functions | FFTLog or the Bessel integral | the Bessel integral, whichever method is named |

</div>

**The linear spectrum** comes from the emulators of CLASS, so no Boltzmann code runs. `transfer_function="emulator"`
is the default, and CCL's `"boltzmann_class"` means the same. `"boltzmann_camb"` and `"boltzmann_isitgr"` are refused
with a message that says so; CCL's fits (`"eisenstein_hu"`, `"eisenstein_hu_nowiggles"`, `"bbks"`) are all there.

**HMcode-2020** is computed in JAX rather than by CAMB. Ask for it with `matter_power_spectrum="hmcode2020"`, and
put CCL's keys under `"hmcode2020"` in place of `"camb"`:

```python
cosmo = ccl.Cosmology(
    Omega_c=0.27,
    Omega_b=0.045,
    h=0.67,
    n_s=0.96,
    sigma8=0.8,
    matter_power_spectrum="hmcode2020",
    extra_parameters={
        "hmcode2020": {
            "halofit_version": "mead2020_feedback",
            "HMCode_logT_AGN": 7.8,
        }
    },
)
```

**The training box.** The emulators cover a box of parameters, listed in [the training
boxes](emulators.md#the-training-boxes). A cosmology outside it is refused with its range, rather than extrapolated.

**The neutrino temperature** is the one the emulators were trained with: three species sharing
$N_\mathrm{eff} = 3.044$. CCL's default differs by 0.04%, which moves $P(k)$ by about 0.07% with three massive
species. `bp.to_ccl(cosmo)` passes boltzemu's to CCL, so that the two codes describe the same universe.

**Speed.** A CCL script runs as it is: boltzemu compiles each of its pieces on first use. For many evaluations,
compile the whole computation once with `jax.jit`, as [compiling and speed](speed.md) shows.

## CCL's other ways in

- **Methods.** Every function of the CCL port is also a method, as in CCL: `cosmo.angular_cl(t1, t2, ell)` is
  `bp.angular_cl(cosmo, t1, t2, ell)`, `cosmo.WeakLensingTracer(dndz=...)` is `bp.WeakLensingTracer(cosmo, ...)`.
- **Parameters by name.** `cosmo["Omega_m"]`, `cosmo["Omega_nu_mass"]`, `cosmo["H0"]`... with CCL's names and
  meanings.
- **Files.** `cosmo.to_dict()`, `cosmo.write_yaml(filename)`, `bp.Cosmology.read_yaml(filename)`; a file written by
  CCL is read with `transfer_function="emulator"` in place of its Boltzmann code.
- **Tables.** `bp.CosmologyCalculator` builds a cosmology on tabulated spectra, background and growth, as CCL's
  calculator, with CCL's dictionaries; or halofit or HMcode on the linear table (`nonlinear_model=`).

Tutorial [CCL's other ways in](../tutorials/observables/09_ccl_conveniences.ipynb) shows each against CCL.

## More accurate than CCL

<div class="bz-nowrap" markdown>

| Where | boltzemu |
|---|---|
| Redshift-space distortions in Limber | within 3% of the exact integral at $\ell \ge 100$, with the recurrence of Padmanabhan et al. (2007) |
| Exact integral beyond Limber | correct from $\ell = 2$, with a growth that depends on $k$ |
| Comoving volume of a curved universe | its closed form, 0.0002% from the direct integral |
| Trispectrum of two and three halos | each profile in its place: 0.002% from brute force |
| Diagonal of the cNG covariance | 0.2% from the trispectrum projected without a table |
| Fourier transforms of halo profiles | Einasto from its exact transform; FFTLog for a profile of one's own, 0.1% from the analytic NFW |
| One-loop perturbation theory | direct integrals, 0.1% at any sampling |
| Angular spectra of tSZ and CIB | a redshift grid that resolves $z = 0$: 0.01% at $\ell = 10$ |
| Halo-model spectra beyond their table | a power law in $\ln P$: 0.02% from the extended table |
| Ages on a tabulated background | integrated over the table: 0.0007% from the parameters' own |

</div>

## Where CCL is followed

Where CCL makes a choice that differs from a paper or from CLASS, boltzemu follows CCL, so that the two codes
agree. Halofit takes $w_0$ at every redshift and Bird et al.'s neutrino term as CCL writes it. The growth factor
with massive neutrinos is CCL's, and `clustering="cb"` gives that of cold dark matter and baryons. The
Eisenstein & Hu fit keeps the paper's equations, and with CCL's two changes made the two codes agree to
$10^{-4}$%.

## The same universe in pyccl

`bp.to_ccl(cosmo)` gives the same universe as a `pyccl.Cosmology`, with every parameter passed explicitly, since some
of CCL's defaults differ from boltzemu's. `bp.ccl_calculator(cosmo)` gives a `pyccl.CosmologyCalculator` on
boltzemu's own linear and nonlinear $P(k, z)$, so that any function of CCL runs on the emulators
([the emulators in CCL](../tutorials/observables/07_emulators_in_ccl.ipynb)). CCL can also call the same CLASS
as the emulators (`transfer_function="boltzmann_class"`), so the three codes can be compared number for number.

!!! note "CCL's CLASS needs classy"
    CCL's CLASS is an option of pyccl, but pyccl does not install CLASS itself: install `classy` alongside it
    (boltzemu's `class` extra; see [Installation](../installation.md)).

<div class="bz-nowrap" markdown>

| | boltzemu `Cosmology` | CCL `pyccl.Cosmology` |
|---|---|---|
| Densities | `omega_cdm`, `omega_b` | `Omega_c` $= \omega_c / h^2$, `Omega_b` $= \omega_b / h^2$ |
| Hubble parameter | `h` | `h` |
| Amplitude | `sigma8` or `A_s` | `sigma8` or `A_s` |
| Spectral index | `n_s` | `n_s` |
| Neutrino masses | `m_nu`, `mass_split` (`"normal"` by default, as CCL's) | `m_nu`, `mass_split` |
| Their temperature | `T_ncdm`, default $0.71637$ | `T_ncdm`, default $0.71611$ |
| Light species | `Neff=3.044` | `Neff=3.044` |
| CMB temperature | `T_CMB=2.7255` | `T_CMB=2.7255` |
| Dark energy | `w0`, `wa` | `w0`, `wa` |
| Curvature | `Omega_k` | `Omega_k` |
| Matter of $P(k)$ | `matter="total"` by default, or `"cb"` | all matter only |
| Baryons | `baryonic_effects=` | `baryonic_effects=` |
| Analytic fits | CCL's three, with $\sigma_8$ or $A_s$ | the same, with $\sigma_8$ only |
| Emulators of others | CosmicEmu, Baccoemu, Bocquet20, Nishimichi19, in JAX | the same names under `ccl.` |
| Lagrangian PT | `bp.nl_pt.LagrangianPTCalculator`, in JAX | the same, with velocileptors |
| Hybrid Lagrangian bias | `bp.nl_pt.BaccoLbiasCalculator`, in JAX | the same, with baccoemu |

</div>

## Setting up each code

The same cosmology in CLASS (with the settings of the training runs), in boltzemu (the emulator) and in CCL
(running CLASS), for each model. First the parameters, shared by all:

```python
import numpy as np

omega_cdm = 0.12      # Omega_c h^2
omega_b = 0.0224      # Omega_b h^2
h = 0.67
n_s = 0.965
sigma8 = 0.81         # of all matter
m_nu = 0.1            # eV: three equal masses, as trained (nu, nu_w, nu_w0wa)
w0, wa = -0.9, -0.2   # w(a) = w0 + wa (1 - a)
Neff = 3.044
T_CMB = 2.7255        # K
T_ncdm = (4 / 11) ** (1 / 3) * (Neff / 3) ** (1 / 4)  # 0.71637

k = np.geomspace(1e-4, 50, 200)  # 1/Mpc
z = 1.0
a = 1 / (1 + z)
```

Then, for each model, the linear $P(k, a)$ in $\mathrm{Mpc}^3$ at $z = 1$ from each code. The amplitude is
$\sigma_8$ of all matter in the three, so that they agree to better than 0.1%; boltzemu's spectrum is then
that of all matter too (`matter="total"`), as CCL's and CLASS's are.

### $\Lambda$CDM

- Emulator: `lcdm`
- $\omega_\mathrm{cdm} \in [0.096, 0.144]$
- $\omega_b \in [0.0195, 0.0255]$
- $h \in [0.58, 0.82]$
- $\sum m_\nu = 0$, $w_0 = -1$, $w_a = 0$
- $n_s$ and $\sigma_8$ (or $A_s$): any value

=== "CLASS"

    ```python
    from classy import Class

    cosmo = Class()
    cosmo.set({
        "output": "mPk", "P_k_max_1/Mpc": 60, "z_max_pk": 10,
        "omega_cdm": omega_cdm, "omega_b": omega_b, "h": h,
        "n_s": n_s, "sigma8": sigma8, "T_cmb": T_CMB,
        "N_ur": Neff,
    })
    cosmo.compute()
    p_class = cosmo.get_pk_all(k, z, pk_output="linear")  # Mpc^3
    ```

=== "boltzemu"

    ```python
    import boltzemu as bp

    cosmo = bp.Cosmology(
        omega_cdm=omega_cdm, omega_b=omega_b, h=h, n_s=n_s, sigma8=sigma8,
        Neff=Neff, T_CMB=T_CMB, matter="total", transfer_function="emulator",
    )
    p_boltzemu = cosmo.linear_matter_power(k, a)  # Mpc^3
    ```

=== "CCL"

    ```python
    import pyccl as ccl

    cosmo = ccl.Cosmology(
        Omega_c=omega_cdm / h**2, Omega_b=omega_b / h**2, h=h, n_s=n_s,
        sigma8=sigma8, Neff=Neff, T_CMB=T_CMB,
        transfer_function="boltzmann_class",
    )
    p_ccl = ccl.linear_matter_power(cosmo, k, a)  # Mpc^3
    ```

### $\nu\Lambda$CDM

- Emulator: `nu`
- $\omega_\mathrm{cdm} \in [0.096, 0.144]$
- $\omega_b \in [0.0195, 0.0255]$
- $h \in [0.58, 0.82]$
- $\sum m_\nu \in [0.016, 0.544]$ eV, three equal masses
- $w_0 = -1$, $w_a = 0$
- $n_s$ and $\sigma_8$ (or $A_s$): any value

=== "CLASS"

    ```python
    from classy import Class

    cosmo = Class()
    cosmo.set({
        "output": "mPk", "P_k_max_1/Mpc": 60, "z_max_pk": 10,
        "omega_cdm": omega_cdm, "omega_b": omega_b, "h": h,
        "n_s": n_s, "sigma8": sigma8, "T_cmb": T_CMB,
        "N_ur": 0.0, "N_ncdm": 3,  # Neff carried by the massive species
        "m_ncdm": ",".join([str(m_nu / 3)] * 3),
        "T_ncdm": ",".join([str(T_ncdm)] * 3),
    })
    cosmo.compute()
    p_class = cosmo.get_pk_all(k, z, pk_output="linear")  # Mpc^3
    ```

=== "boltzemu"

    ```python
    import boltzemu as bp

    cosmo = bp.Cosmology(
        omega_cdm=omega_cdm, omega_b=omega_b, h=h, n_s=n_s, sigma8=sigma8,
        m_nu=m_nu, mass_split="equal",
        Neff=Neff, T_CMB=T_CMB, matter="total", transfer_function="emulator",
    )
    p_boltzemu = cosmo.linear_matter_power(k, a)  # Mpc^3
    ```

=== "CCL"

    ```python
    import pyccl as ccl

    cosmo = ccl.Cosmology(
        Omega_c=omega_cdm / h**2, Omega_b=omega_b / h**2, h=h, n_s=n_s,
        sigma8=sigma8, m_nu=m_nu, mass_split="equal", T_ncdm=T_ncdm, Neff=Neff,
        T_CMB=T_CMB, transfer_function="boltzmann_class",
    )
    p_ccl = ccl.linear_matter_power(cosmo, k, a)  # Mpc^3
    ```

### $\nu w$CDM

- Emulator: `nu_w`
- $\omega_\mathrm{cdm} \in [0.096, 0.144]$
- $\omega_b \in [0.0195, 0.0255]$
- $h \in [0.58, 0.82]$
- $\sum m_\nu \in [0.016, 0.544]$ eV, three equal masses
- $w_0 \in [-1.36, -0.64]$, $w_a = 0$
- $n_s$ and $\sigma_8$ (or $A_s$): any value

=== "CLASS"

    ```python
    from classy import Class

    cosmo = Class()
    cosmo.set({
        "output": "mPk", "P_k_max_1/Mpc": 60, "z_max_pk": 10,
        "omega_cdm": omega_cdm, "omega_b": omega_b, "h": h,
        "n_s": n_s, "sigma8": sigma8, "T_cmb": T_CMB,
        "N_ur": 0.0, "N_ncdm": 3,  # Neff carried by the massive species
        "m_ncdm": ",".join([str(m_nu / 3)] * 3),
        "T_ncdm": ",".join([str(T_ncdm)] * 3),
        "Omega_Lambda": 0.0, "w0_fld": w0, "wa_fld": 0.0,
    })
    cosmo.compute()
    p_class = cosmo.get_pk_all(k, z, pk_output="linear")  # Mpc^3
    ```

=== "boltzemu"

    ```python
    import boltzemu as bp

    cosmo = bp.Cosmology(
        omega_cdm=omega_cdm, omega_b=omega_b, h=h, n_s=n_s, sigma8=sigma8,
        m_nu=m_nu, mass_split="equal", w0=w0,
        Neff=Neff, T_CMB=T_CMB, matter="total", transfer_function="emulator",
    )
    p_boltzemu = cosmo.linear_matter_power(k, a)  # Mpc^3
    ```

=== "CCL"

    ```python
    import pyccl as ccl

    cosmo = ccl.Cosmology(
        Omega_c=omega_cdm / h**2, Omega_b=omega_b / h**2, h=h, n_s=n_s,
        sigma8=sigma8, m_nu=m_nu, mass_split="equal", T_ncdm=T_ncdm, w0=w0,
        Neff=Neff, T_CMB=T_CMB, transfer_function="boltzmann_class",
    )
    p_ccl = ccl.linear_matter_power(cosmo, k, a)  # Mpc^3
    ```

### $\nu w_0 w_a$CDM

- Emulator: `nu_w0wa`
- $\omega_\mathrm{cdm} \in [0.096, 0.144]$
- $\omega_b \in [0.0195, 0.0255]$
- $h \in [0.58, 0.82]$
- $\sum m_\nu \in [0.016, 0.544]$ eV, three equal masses
- $w_0 \in [-1.36, -0.64]$
- $w_a \in [-1.68, 0.48]$
- $n_s$ and $\sigma_8$ (or $A_s$): any value

=== "CLASS"

    ```python
    from classy import Class

    cosmo = Class()
    cosmo.set({
        "output": "mPk", "P_k_max_1/Mpc": 60, "z_max_pk": 10,
        "omega_cdm": omega_cdm, "omega_b": omega_b, "h": h,
        "n_s": n_s, "sigma8": sigma8, "T_cmb": T_CMB,
        "N_ur": 0.0, "N_ncdm": 3,  # Neff carried by the massive species
        "m_ncdm": ",".join([str(m_nu / 3)] * 3),
        "T_ncdm": ",".join([str(T_ncdm)] * 3),
        "Omega_Lambda": 0.0, "w0_fld": w0, "wa_fld": wa,
    })
    cosmo.compute()
    p_class = cosmo.get_pk_all(k, z, pk_output="linear")  # Mpc^3
    ```

=== "boltzemu"

    ```python
    import boltzemu as bp

    cosmo = bp.Cosmology(
        omega_cdm=omega_cdm, omega_b=omega_b, h=h, n_s=n_s, sigma8=sigma8,
        m_nu=m_nu, mass_split="equal", w0=w0, wa=wa,
        Neff=Neff, T_CMB=T_CMB, matter="total", transfer_function="emulator",
    )
    p_boltzemu = cosmo.linear_matter_power(k, a)  # Mpc^3
    ```

=== "CCL"

    ```python
    import pyccl as ccl

    cosmo = ccl.Cosmology(
        Omega_c=omega_cdm / h**2, Omega_b=omega_b / h**2, h=h, n_s=n_s,
        sigma8=sigma8, m_nu=m_nu, mass_split="equal", T_ncdm=T_ncdm, w0=w0,
        wa=wa, Neff=Neff, T_CMB=T_CMB, transfer_function="boltzmann_class",
    )
    p_ccl = ccl.linear_matter_power(cosmo, k, a)  # Mpc^3
    ```
