"""The data of the interactive power spectrum of the Quick glance page (docs/assets/pk_explorer.json): boltzemu's
linear and halofit P(k) today on a grid of omega_cdm, the sum of the neutrino masses and w0, at fixed sigma8, which
the page interpolates between as its sliders move (docs/javascripts/pk_explorer.js).

    uv run python scripts/make_pk_explorer.py
"""

import itertools
import json
from pathlib import Path

import numpy as np

import boltzemu as bp
from boltzemu.constants import PK_EXPLORER as E

ROOT = Path(__file__).resolve().parents[1]
K = np.geomspace(E.k_min, E.k_max, E.n_k)  # 1/Mpc


def spectra(omega_cdm, m_nu, w0):
    cosmo = bp.Cosmology(omega_cdm=omega_cdm, omega_b=E.omega_b, h=E.h, n_s=E.n_s, sigma8=E.sigma8, m_nu=m_nu, w0=w0)
    return np.log10(np.asarray(cosmo.linear_matter_power(K, 1.0))), np.log10(
        np.asarray(cosmo.nonlin_matter_power(K, 1.0))
    )


grid = list(itertools.product(E.omega_cdm, E.m_nu, E.w0))
linear, nonlinear = zip(*(spectra(*point) for point in grid))
shape = (len(E.omega_cdm), len(E.m_nu), len(E.w0), E.n_k)
data = {
    "axes": {"omega_cdm": list(E.omega_cdm), "m_nu": list(E.m_nu), "w0": list(E.w0)},
    "fiducial": list(E.fiducial),
    "log10_k": np.round(np.log10(K), E.digits).tolist(),
    "log10_P_linear": np.round(np.reshape(linear, shape), E.digits).tolist(),
    "log10_P_halofit": np.round(np.reshape(nonlinear, shape), E.digits).tolist(),
}
out = ROOT / "docs" / "assets" / "pk_explorer.json"
out.write_text(json.dumps(data, separators=(",", ":")))
print(f"{len(grid)} cosmologies, {out.stat().st_size / 1e3:.0f} kB: {out.relative_to(ROOT)}")
