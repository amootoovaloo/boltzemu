"""Two logo drafts as SVG (docs/assets/logo): the power-spectrum mark, boltzemu's own linear P(k) with its baryon
wiggles exaggerated, and the emu, whose neck is the falling side of the same curve.

    uv run python scripts/make_logos.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

import boltzemu as bp

OUT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1] / "docs" / "assets" / "logo")
DEFS = """
  <defs>
    <radialGradient id="sky" cx="25%" cy="20%" r="110%">
      <stop offset="0" stop-color="#3949ab"/><stop offset="0.5" stop-color="#1a237e"/>
      <stop offset="1" stop-color="#0b0f2e"/>
    </radialGradient>
    <linearGradient id="ink" x1="0" y1="0" x2="1" y2="0" gradientUnits="objectBoundingBox">
      <stop offset="0" stop-color="#ffffff"/><stop offset="0.5" stop-color="#8c9eff"/>
      <stop offset="0.78" stop-color="#ff8a80"/><stop offset="1" stop-color="#ffd180"/>
    </linearGradient>
    <filter id="glow" x="-30%" y="-30%" width="160%" height="160%">
      <feGaussianBlur stdDeviation="2.2"/>
    </filter>
  </defs>"""


def spectrum_points(box=(14, 22, 86, 78), amplify=4.0, n=220, k_max=0.35):
    """boltzemu's linear P(k) at z = 0 on log axes, its baryon wiggles amplified, mapped into box (x0, y0, x1, y1)."""
    cosmo = bp.Cosmology(omega_cdm=0.12, omega_b=0.0224, h=0.67, n_s=0.965, sigma8=0.81, transfer="emulator")
    lk = np.linspace(np.log10(4e-4), np.log10(k_max), n)
    lp = np.log10(np.asarray(cosmo.linear_power(10**lk, 0.0))[0])
    smooth = gaussian_filter1d(lp, 9, mode="nearest")
    lp = smooth + amplify * (lp - smooth)
    x0, y0, x1, y1 = box
    x = x0 + (lk - lk[0]) / (lk[-1] - lk[0]) * (x1 - x0)
    y = y1 - (lp - lp.min()) / (lp.max() - lp.min()) * (y1 - y0)
    return x, y


def path(x, y):
    return "M" + " L".join(f"{a:.2f},{b:.2f}" for a, b in zip(x, y))


def pk_mark():
    x, y = spectrum_points()
    d = path(x, y)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="512" height="512" role="img"
     aria-label="boltzemu">
  <title>boltzemu</title>{DEFS}
  <rect width="100" height="100" rx="22" fill="url(#sky)"/>
  <path d="{d}" fill="none" stroke="#8c9eff" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"
        opacity="0.55" filter="url(#glow)"/>
  <path d="{d}" fill="none" stroke="url(#ink)" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""


def emu_mark():
    # the neck is the falling side of the spectrum, wiggles as feathers; the head sits at the turnover
    x, y = spectrum_points(box=(30, 30, 78, 90), amplify=5.0, k_max=0.6)
    top = int(np.argmin(y))
    nx, ny = x[top:], y[top:]
    neck = path(nx, ny)
    hx, hy = nx[0], ny[0] - 2
    head = (f'<ellipse cx="{hx - 3:.1f}" cy="{hy:.1f}" rx="11" ry="9" fill="url(#ink)"/>'
            f'<path d="M{hx - 13:.1f},{hy - 1:.1f} L{hx - 27:.1f},{hy + 3.5:.1f} L{hx - 12:.1f},{hy + 5:.1f} Z" '
            f'fill="#ffd180"/>'
            f'<circle cx="{hx - 6:.1f}" cy="{hy - 2:.1f}" r="2" fill="#0b0f2e"/>'
            f'<circle cx="{hx - 5.4:.1f}" cy="{hy - 2.6:.1f}" r="0.7" fill="#ffffff"/>')
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="512" height="512" role="img"
     aria-label="boltzemu">
  <title>boltzemu</title>{DEFS}
  <rect width="100" height="100" rx="22" fill="url(#sky)"/>
  <path d="{neck}" fill="none" stroke="#8c9eff" stroke-width="9" stroke-linecap="round" opacity="0.5"
        filter="url(#glow)"/>
  <path d="{neck}" fill="none" stroke="url(#ink)" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>
  {head}
</svg>
"""


for name, svg in (("logo-draft-spectrum.svg", pk_mark()), ("logo-draft-emu.svg", emu_mark())):
    open(f"{OUT}/{name}", "w").write(svg)
    print(name, f"{len(svg) / 1024:.1f} kB")
