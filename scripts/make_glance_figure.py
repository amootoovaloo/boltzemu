"""The figure of the Quick glance page: boltzemu's linear P(k) at four redshifts over a fresh CLASS run, in a light and
a dark version (docs/assets/glance_pk_light.svg, glance_pk_dark.svg; Material shows the one of the reader's theme).

    uv run python scripts/make_glance_figure.py
"""

from pathlib import Path

import classy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import boltzemu as bp
from boltzemu.backends import class_runs
from boltzemu.constants import GLANCE_FIGURE as G
from boltzemu.plotting import SEQUENTIAL_BLUES_5, use_style

ROOT = Path(__file__).resolve().parents[1]
PARAMS = dict(omega_cdm=G.omega_cdm, omega_b=G.omega_b, h=G.h, n_s=G.n_s, A_s=G.A_s)
REDSHIFTS = G.redshifts
K = np.geomspace(G.k_min, G.k_max, G.n_k)  # 1/Mpc

cosmo = bp.Cosmology(**PARAMS)
run = classy.Class()
settings = class_runs.settings(G.omega_cdm, G.omega_b, G.h, G.n_s, A_s=G.A_s)
settings.update({"P_k_max_1/Mpc": G.class_k_max, "z_max_pk": max(REDSHIFTS)})
run.set(settings)
run.compute()
spectra = {
    z: (np.asarray(cosmo.linear_matter_power(K, 1 / (1 + z))), class_runs.linear_power(run, K, z)) for z in REDSHIFTS
}
worst = max(100 * np.max(np.abs(ours / theirs - 1)) for ours, theirs in spectra.values())

use_style()
for theme, ink, reference in (("light", "#1c1c1c", "#1c1c1c"), ("dark", "#e6e6e6", "#e6e6e6")):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for (z, (ours, theirs)), colour in zip(spectra.items(), SEQUENTIAL_BLUES_5[1:]):
        ax.loglog(K, theirs, color=reference, lw=1.1)
        ax.loglog(K, ours, color=colour, lw=2.8, ls=":", label=f"$z = {z:g}$")
    ax.plot([], [], color=reference, lw=1.1, label="CLASS")
    ax.set(xlabel=r"$k$  [Mpc$^{-1}$]", ylabel=r"$P_\mathrm{L}(k)$  [Mpc$^3$]")
    ax.text(0.03, 0.05, f"boltzemu within {worst:.2f}% of CLASS", transform=ax.transAxes, color=ink, fontsize=11)
    ax.legend(loc="upper right", frameon=False, labelcolor=ink)
    for spine in ax.spines.values():
        spine.set_color(ink)
    ax.tick_params(colors=ink, which="both")
    ax.xaxis.label.set_color(ink)
    ax.yaxis.label.set_color(ink)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    fig.savefig(ROOT / "docs" / "assets" / f"glance_pk_{theme}.svg", bbox_inches="tight", transparent=True)
    plt.close(fig)
print(f"largest difference from CLASS: {worst:.3f}%")
