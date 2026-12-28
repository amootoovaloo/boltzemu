# Glossary

The words that come back across the guide and the tutorials, each in a sentence or two.

## The emulators

Transfer function $T(k, z)$
:   How much a primordial fluctuation of wavenumber $k$ has grown by redshift $z$. The linear power spectrum is
    the primordial spectrum times $T^2$.

Emulator
:   A neural network trained on CLASS runs that returns the transfer function in milliseconds. boltzemu's
    emulators learn the ratio to the Eisenstein & Hu fit, a small and smooth target.

Eisenstein & Hu
:   An analytic fit to the transfer function (Eisenstein & Hu 1998). It gives the emulators their baseline and
    is also available on its own.

Training box
:   The range of each input parameter that the CLASS runs cover. The box is 10% wider than the prior, so that
    the whole prior is well inside it.

Principal components (PCA)
:   A small number of whole $(z, k)$ surfaces whose weighted sum reproduces the table. The network predicts the
    weights, which keeps it small and fast.

Set
:   The emulators and corrections trained together on one box, used as a whole
    (see [build your own set](../tutorials/emulation/03_train_your_own.ipynb)).

Correction
:   A small network for the change of the transfer function from three equal neutrino masses to another split,
    such as the normal hierarchy.

Mass split
:   How the sum of the neutrino masses $\sum m_\nu$ is shared between the three species: `"normal"`,
    `"inverted"`, `"equal"`, `"single"` or a list of masses, as in CCL.

## The power spectrum

$\sigma_8$
:   The rms of the linear matter fluctuations in spheres of radius $8\,h^{-1}\mathrm{Mpc}$ today, the usual
    measure of the amplitude.

Growth factor $D(a)$
:   How much the linear fluctuations have grown by scale factor $a$. boltzemu solves its differential equation,
    as CCL does.

Halofit
:   A fit to simulations that turns the linear spectrum into the nonlinear one (Takahashi et al. 2012, with Bird
    et al.'s neutrino terms), written as in CCL.

HMcode-2020
:   A halo-model recipe for the nonlinear spectrum (Mead et al. 2021) that also models baryonic feedback through
    the AGN temperature $\log_{10} T_\mathrm{AGN}$.

Baryonic feedback
:   The energy that gas, stars and black holes put back into their surroundings, which lowers the spectrum on
    small scales.

## Observables

Tracer
:   A field seen on the sky, such as galaxy positions, cosmic shear or CMB lensing, with its radial kernel. Two
    tracers make an angular spectrum.

Angular power spectrum $C_\ell$
:   The spectrum of two tracers on the sky at multipole $\ell$, an integral of $P(k, z)$ along the line of sight.

Limber approximation
:   The usual fast form of the angular power spectrum's integral, accurate when $\ell$ is large. Each multipole then uses a single
    wavenumber at each distance, $k = (\ell + 1/2)/\chi$.

FKEM
:   The exact integral at low $\ell$ beyond Limber (Fang, Krause, Eifler & MacCrann 2020), with spherical
    Bessel functions, used by CCL and boltzemu when `l_limber` is set.

FFTLog
:   A fast transform for integrals over a logarithmic grid, used for correlation functions, halo profiles and
    perturbation theory.

Intrinsic alignments (NLA, TATT)
:   The alignment of galaxy shapes with the tidal field, which adds to the lensing signal. NLA is the linear
    model; TATT adds the quadratic terms.

## Halos, perturbation theory

Halo model
:   The matter, gas or galaxies seen as the sum of halos with a mass function, a bias and a profile. Its spectra
    have a one-halo and a two-halo term.

Mass function
:   The number density of halos per unit mass, from a fit to simulations or an emulator.

Galaxy bias
:   How galaxies trace matter: $\delta_g = b_1 \delta + \ldots$, with the higher terms of perturbation theory.

Eulerian and Lagrangian perturbation theory
:   Two expansions of the one-loop spectra. Eulerian works in fixed coordinates; Lagrangian follows the
    displacement of matter and damps the baryon oscillations as simulations do.

## JAX

`jit`
:   Compiles a function on its first call, so the next calls are fast ([compiling and speed](speed.md)).

`grad`, `jacfwd`
:   Exact derivatives of a function, with no step size to choose. `jacfwd` gives the derivatives in all the
    parameters at once.

Fisher matrix
:   The expected constraints of a survey, built from the derivatives of the data in the parameters and the
    covariance of the data.

## How results are reported

Difference in %
:   The largest, over the range shown, of

    $$
    100 \left(\frac{x_\mathrm{boltzemu}}{x_\mathrm{reference}} - 1\right).
    $$

% of the largest value
:   The difference divided by the largest value of the spectra, for spectra that cross zero, where a
    relative difference has no meaning.
