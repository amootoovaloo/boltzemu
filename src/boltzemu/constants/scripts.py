"""The settings of the scripts in `scripts/` and `tutorials/emulation/train_your_own.py`: the figures and the
animation of the site, and the small emulator trained from the command line."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CoverSimulation:
    r"""The particle-mesh simulation of the cover (`scripts/make_cover_simulation.py`).

    Attributes:
        box: Side of the periodic box, Mpc.
        particles: Particles per side.
        mesh: Mesh cells per side of the force calculation.
        a_start: Scale factor of the initial conditions ($z = 49$).
        steps: Kick-drift-kick steps, uniform in $a$.
        slab: Thickness of the projected slab, Mpc.
        taper: Width of the slab's soft edges, Mpc.
        shear: The projection's shear, so that the layers of the starting lattice interleave instead of stacking.
        size: Side of a frame, pixels.
        fps: Frames per second.
        form: Frames while the web forms.
        hold: Frames that hold the last one.
        blend: Frames that blend back into the first frame.
        a_first: Scale factor of the first frame ($z = 12$).
        pan: The pan over the loop, a fraction of the box.
        seed: Seed of the Gaussian field.
        stops: The palette, (position in $[0, 1]$, colour).
        threads: Threads of the Fourier transforms (-1: all).
    """

    box: float = 200.0
    particles: int = 256
    mesh: int = 384
    a_start: float = 1 / 50
    steps: int = 48
    slab: float = 50.0
    taper: float = 6.0
    shear: tuple = (0.091, 0.137)
    size: int = 960
    fps: int = 30
    form: int = 300
    hold: int = 60
    blend: int = 24
    a_first: float = 1 / 13
    pan: float = 0.18
    seed: int = 11
    stops: tuple = (
        (0.00, "#05071c"),
        (0.28, "#0e1450"),
        (0.45, "#24308f"),
        (0.60, "#4c5dc4"),
        (0.72, "#8c9eff"),
        (0.82, "#dfe3fb"),
        (0.90, "#ffe0b0"),
        (0.96, "#ffc070"),
        (1.00, "#fff6e8"),
    )
    threads: int = -1


@dataclass(frozen=True)
class GlanceFigure:
    r"""The figure of the Quick glance page (`scripts/make_glance_figure.py`).

    Attributes:
        omega_cdm: $\omega_\mathrm{cdm}$ of the cosmology shown.
        omega_b: $\omega_b$.
        h: $h$.
        n_s: $n_s$.
        A_s: $A_s$.
        redshifts: The redshifts drawn.
        k_min: Smallest wavenumber, $\mathrm{Mpc}^{-1}$.
        k_max: Largest wavenumber, $\mathrm{Mpc}^{-1}$.
        n_k: Log-spaced wavenumbers.
        class_k_max: Largest wavenumber CLASS computes, $\mathrm{Mpc}^{-1}$ (beyond `k_max`).
    """

    omega_cdm: float = 0.12
    omega_b: float = 0.0224
    h: float = 0.67
    n_s: float = 0.965
    A_s: float = 2.1e-9
    redshifts: tuple = (0.0, 1.0, 2.0, 5.0)
    k_min: float = 1e-4
    k_max: float = 10.0
    n_k: int = 400
    class_k_max: float = 12.0


@dataclass(frozen=True)
class PkExplorer:
    r"""The interactive power spectrum of the Quick glance page (`scripts/make_pk_explorer.py`): spectra on a grid
    of three parameters, between which the page interpolates as the sliders move.

    Attributes:
        omega_cdm: The grid in $\omega_\mathrm{cdm}$ (inside the emulators' box, 0.096 to 0.144).
        m_nu: The grid in $\sum m_\nu$, eV, from the normal hierarchy's smallest sum (dark energy other than
            $\Lambda$ comes with massive neutrinos only).
        w0: The grid in $w_0$ (the box of `nu_w`, $-1.36$ to $-0.64$), with $w_a = 0$.
        omega_b: $\omega_b$.
        h: $h$.
        n_s: $n_s$.
        sigma8: $\sigma_8$, held fixed, so that the sliders change the shape of the spectrum (normalising by $A_s$
            with $w_0 \neq -1$ is less accurate).
        fiducial: The cosmology drawn for reference, ($\omega_\mathrm{cdm}$, $\sum m_\nu$, $w_0$), on the grid.
        k_min: Smallest wavenumber, $\mathrm{Mpc}^{-1}$.
        k_max: Largest wavenumber, $\mathrm{Mpc}^{-1}$.
        n_k: Log-spaced wavenumbers.
        digits: Decimals of $\log_{10} P$ kept in the data file (4: $10^{-2}$% in $P$).
    """

    omega_cdm: tuple = (0.10, 0.11, 0.12, 0.13, 0.14)
    m_nu: tuple = (0.06, 0.15, 0.3, 0.5)
    w0: tuple = (-1.3, -1.15, -1.0, -0.85, -0.7)
    omega_b: float = 0.0224
    h: float = 0.67
    n_s: float = 0.965
    sigma8: float = 0.81
    fiducial: tuple = (0.12, 0.06, -1.0)
    k_min: float = 1e-4
    k_max: float = 10.0
    n_k: int = 120
    digits: int = 4


@dataclass(frozen=True)
class Banner:
    """The banner of the README (`scripts/make_banner.py`), laid out as the cover.

    Attributes:
        width: Width, pixels.
        height: Height, pixels.
        font_size: Font size of the wordmark, pixels.
        tracking: Letter spacing, em.
        logo_size: Side of the logo beside the wordmark, pixels.
        gap: Space between the logo and the wordmark, pixels.
    """

    width: int = 1200
    height: int = 340
    font_size: int = 170
    tracking: float = -0.03
    logo_size: int = 240
    gap: int = 30


@dataclass(frozen=True)
class TrainYourOwn:
    r"""The emulator trained from the command line (`tutorials/emulation/train_your_own.py`).

    Attributes:
        priors: The box of each input, (smallest, largest); `--priors` takes a TOML file in its place.
        k_min: Smallest wavenumber, $\mathrm{Mpc}^{-1}$.
        k_max: Largest wavenumber, $\mathrm{Mpc}^{-1}$: to 50 for $\sigma_8$ and halofit.
        n_k: Log-spaced wavenumbers, dense enough to resolve the baryon oscillations.
        z_max: Largest redshift.
        n_z: Redshifts, evenly spaced from 0.
        seeds: The Sobol seed of each set.
    """

    priors: tuple = (
        ("omega_cdm", (0.11, 0.13)),
        ("omega_b", (0.0215, 0.0235)),
        ("h", (0.64, 0.72)),
        ("n_s", (0.94, 0.99)),
        ("ln10_10_A_s", (2.95, 3.15)),
    )
    k_min: float = 1e-4
    k_max: float = 50.0
    n_k: int = 1000
    z_max: float = 3.0
    n_z: int = 13
    seeds: tuple = (("train", 0), ("validation", 1), ("test", 2))


COVER_SIMULATION = CoverSimulation()
GLANCE_FIGURE = GlanceFigure()
PK_EXPLORER = PkExplorer()
BANNER = Banner()
TRAIN_YOUR_OWN = TrainYourOwn()
