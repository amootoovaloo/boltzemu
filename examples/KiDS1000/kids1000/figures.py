"""The figures of the data and of a prediction: redshift distributions, covariance, band powers.

Each function takes the data or the likelihood, so it shows what the likelihood uses, and returns a figure or a table.
"""

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from boltzemu.plotting import COLORS, SEQUENTIAL_BLUES_5, table
from kids1000.config import N_REDSHIFT_BINS
from kids1000.data import BandPowerData
from kids1000.likelihood import KiDSLikelihood
from kids1000.theory import Parameters

BLUES = LinearSegmentedColormap.from_list("kids_blues", ["#f7fafd", *SEQUENTIAL_BLUES_5, "#04234d"])


def redshift_distributions(likelihood: KiDSLikelihood) -> tuple[np.ndarray, np.ndarray]:
    """The redshifts, and the distribution of each bin there: before the shifts, and of unit area."""
    distributions = likelihood.theory.distributions
    z = np.asarray(distributions.z)
    nz = np.asarray(distributions(np.zeros(N_REDSHIFT_BINS)))
    return z, nz / np.trapezoid(nz, z, axis=1)[:, None]


def pair_rows(data: BandPowerData) -> dict[tuple[int, int], np.ndarray]:
    """The rows of the data vector of each pair of redshift bins (from 0), in the order of the data."""
    pairs = dict.fromkeys(zip(data.bin_1.tolist(), data.bin_2.tolist()))
    return {(i, j): np.flatnonzero((data.bin_1 == i) & (data.bin_2 == j)) for i, j in pairs}


def redshift_table(likelihood: KiDSLikelihood, parameters: Parameters) -> Markdown:
    """The mean redshift of each bin, and its shift at the parameters."""
    z, nz = redshift_distributions(likelihood)
    means = np.trapezoid(z * nz, z, axis=1)
    shifts = np.asarray(likelihood.theory.distributions.shifts(parameters.u))
    return table(
        [[str(i + 1), f"{mean:.3f}", f"{shift:+.4f}"] for i, (mean, shift) in enumerate(zip(means, shifts))],
        ["bin", "mean redshift", r"$\delta z_i$, fiducial"],
        caption="The mean redshift of each bin before the shift, and the shift at the fiducial point.",
    )


def plot_redshifts(likelihood: KiDSLikelihood, z_max: float = 2.0) -> Figure:
    """The redshift distribution of each bin, up to z_max."""
    z, nz = redshift_distributions(likelihood)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, colour in enumerate(SEQUENTIAL_BLUES_5):
        ax.fill_between(z, nz[i], color=colour, alpha=0.18, lw=0)
        ax.plot(z, nz[i], color=colour, label=f"bin {i + 1}")
    ax.set(xlim=(0, z_max), ylim=(0, None), xlabel="$z$", ylabel="$n_i(z)$")
    ax.legend()
    return fig


def plot_correlation(data: BandPowerData, largest: float = 0.4) -> Figure:
    """The correlation matrix of the band powers; the colours stop at `largest`."""
    errors = np.sqrt(np.diag(data.covariance))
    correlation = data.covariance / np.outer(errors, errors)
    size = len(correlation)
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    image = ax.imshow(correlation, cmap=BLUES, vmin=0, vmax=largest, extent=(0, size, size, 0), interpolation="nearest")
    rows = pair_rows(data)
    centres = [members.mean() + 0.5 for members in rows.values()]
    labels = [f"({i + 1}, {j + 1})" for i, j in rows]
    ax.set_xticks(centres, labels, rotation=90)
    ax.set_yticks(centres, labels)
    ax.tick_params(which="both", length=0)
    for members in list(rows.values())[1:]:
        ax.axhline(members[0], color=COLORS["zero"], lw=0.3)
        ax.axvline(members[0], color=COLORS["zero"], lw=0.3)
    ax.set(xlabel="redshift bins", ylabel="redshift bins")
    fig.colorbar(image, ax=ax, extend="max", pad=0.03).set_label("$R_{ij}$")
    return fig


def chi2_table(likelihood: KiDSLikelihood, prediction: np.ndarray) -> Markdown:
    r"""$\chi^2$ of a prediction, and of no signal at all."""
    n = likelihood.values.size
    chi2 = {
        "fiducial point": float(likelihood.chi2_of(prediction)),
        "no signal": float(likelihood.chi2_of(np.zeros(n))),
    }
    return table(
        [[name, f"{value:.1f}", str(n), f"{value / n:.2f}"] for name, value in chi2.items()],
        ["prediction", r"$\chi^2$", "band powers", r"$\chi^2$ per band power"],
    )


def plot_band_powers(data: BandPowerData, prediction: np.ndarray) -> Figure:
    r"""The band powers and a prediction, times $10^7 / \ell$: a panel for each pair of redshift bins."""
    n = N_REDSHIFT_BINS
    prediction = np.asarray(prediction)
    errors = np.sqrt(np.diag(data.covariance))
    fig, axes = plt.subplots(n, n, figsize=(11, 9.5), sharex=True, sharey="row", gridspec_kw=dict(hspace=0, wspace=0))
    for ax in axes.flat:
        ax.set_visible(False)  # until it has data
    for (i, j), rows in pair_rows(data).items():
        ax = axes[j, i]
        ax.set_visible(True)
        ell, factor = data.ell[rows], 1e7 / data.ell[rows]
        ax.axhline(0, color=COLORS["zero"], lw=0.8, zorder=0)
        points = ax.errorbar(
            ell, factor * data.values[rows], yerr=factor * errors[rows], fmt="o", ms=4.5, lw=1.2, color=COLORS["class"]
        )
        (line,) = ax.plot(ell, factor * prediction[rows], color=COLORS["boltzemu"], zorder=1)
        ax.text(0.95, 0.93, f"({i + 1}, {j + 1})", transform=ax.transAxes, ha="right", va="top")
        ax.set(xscale="log", xlim=(90, 1700))
    for ax in axes[:, 0]:  # room for the labels above the points
        low, high = ax.get_ylim()
        ax.set_ylim(low, high + 0.25 * (high - low))
    fig.supxlabel(r"$\ell$", y=0.05)
    fig.supylabel(r"$10^7\ \mathcal{C}_E(\ell)\, /\, \ell$", x=0.06)
    fig.legend(
        [points, line],
        ["KiDS-1000", "boltzemu, fiducial point"],
        loc="upper right",
        bbox_to_anchor=(0.88, 0.86),
        fontsize=14,
    )
    return fig
