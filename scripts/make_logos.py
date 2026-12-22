"""Logo drafts as SVG (docs/assets/logo): a web that is also a network, in two variants.

    A, the knot: a corner of the cosmic web, filaments running into one bright knot.
    B, the layers: a small neural network (2, 3, 2 nodes), nodes off the grid and links curved, read as a web.

    uv run python scripts/make_logos.py
"""

import sys
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "docs" / "assets" / "logo"
KNOT = (54, 50)

DEFS = """
  <defs>
    <radialGradient id="sky" cx="25%" cy="20%" r="110%">
      <stop offset="0" stop-color="#3949ab"/><stop offset="0.5" stop-color="#1a237e"/>
      <stop offset="1" stop-color="#0b0f2e"/>
    </radialGradient>
    <radialGradient id="knot" cx="50%" cy="50%" r="50%">
      <stop offset="0" stop-color="#fff3e0"/><stop offset="0.45" stop-color="#ffd180"/>
      <stop offset="1" stop-color="#ff8a80"/>
    </radialGradient>
    <radialGradient id="halo" cx="50%" cy="50%" r="50%">
      <stop offset="0" stop-color="#ffd180" stop-opacity="0.55"/>
      <stop offset="1" stop-color="#ffd180" stop-opacity="0"/>
    </radialGradient>
    <filter id="soft" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="1.4"/></filter>
  </defs>"""


def filament(start, end, bend, width, opacity, gradient_id):
    """A slightly curved filament from start to end, lavender at the node and warm at the knot."""
    (x0, y0), (x1, y1) = start, end
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    nx, ny = -(y1 - y0), x1 - x0
    norm = np.hypot(nx, ny)
    cx, cy = mx + bend * nx / norm, my + bend * ny / norm
    gradient = (f'<linearGradient id="{gradient_id}" gradientUnits="userSpaceOnUse" x1="{x0}" y1="{y0}" '
                f'x2="{x1}" y2="{y1}"><stop offset="0" stop-color="#c5cae9"/>'
                f'<stop offset="1" stop-color="#ffb38a"/></linearGradient>')
    line = (f'<path d="M{x0},{y0} Q{cx:.1f},{cy:.1f} {x1},{y1}" fill="none" stroke="url(#{gradient_id})" '
            f'stroke-width="{width}" stroke-linecap="round" opacity="{opacity}"/>')
    return gradient, line


def node(x, y, r, colour="#e8eaf6"):
    return (f'<circle cx="{x}" cy="{y}" r="{r * 2.2:.1f}" fill="{colour}" opacity="0.18" filter="url(#soft)"/>'
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{colour}"/>')


def knot(x, y, r):
    return (f'<circle cx="{x}" cy="{y}" r="{r * 3.2:.1f}" fill="url(#halo)"/>'
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="url(#knot)"/>')


def background_dots(seed=3, count=26):
    rng = np.random.default_rng(seed)
    dots = []
    for _ in range(count):
        x, y = rng.uniform(10, 90, 2)
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rng.uniform(0.5, 1.1):.2f}" fill="#c5cae9" '
                    f'opacity="{rng.uniform(0.15, 0.4):.2f}"/>')
    return "".join(dots)


def svg(body, gradients):
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" width="512" height="512" role="img"
     aria-label="boltzemu">
  <title>boltzemu</title>{DEFS}
  <defs>{"".join(gradients)}</defs>
  <rect width="100" height="100" rx="22" fill="url(#sky)"/>
  {background_dots()}
  {body}
</svg>
"""


def the_knot():
    outer = [(21, 27), (77, 19), (86, 63), (60, 87), (19, 71)]
    gradients, lines = [], []
    for i, (point, bend) in enumerate(zip(outer, (5, -6, 4, -5, 6))):
        g, line = filament(point, KNOT, bend, 3.4, 0.95, f"f{i}")
        gradients.append(g)
        lines.append(line)
    for i, (a, b, bend) in enumerate(((outer[0], outer[4], -7), (outer[1], outer[2], 6))):   # the web's cross-links
        g, line = filament(a, b, bend, 1.8, 0.55, f"c{i}")
        gradients.append(g)
        lines.append(line)
    nodes = "".join(node(x, y, 4.2) for x, y in outer)
    return svg("".join(lines) + nodes + knot(*KNOT, 7.5), gradients)


def the_layers():
    columns = [[(22, 33), (25, 69)], [(51, 19), KNOT, (47, 82)], [(80, 36), (77, 71)]]
    gradients, lines, n = [], [], 0
    for left, right in ((columns[0], columns[1]), (columns[1], columns[2])):
        for a in left:
            for b in right:
                width, opacity = (3.0, 0.95) if KNOT in (a, b) else (1.6, 0.55)
                g, line = filament(a, b, 4 if n % 2 else -4, width, opacity, f"l{n}")
                gradients.append(g)
                lines.append(line)
                n += 1
    nodes = "".join(node(x, y, 4.0) for column in columns for x, y in column if (x, y) != KNOT)
    return svg("".join(lines) + nodes + knot(*KNOT, 7.0), gradients)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in (("logo-draft-knot.svg", the_knot()), ("logo-draft-layers.svg", the_layers())):
        (OUT / name).write_text(text)
        print(name, f"{len(text) / 1024:.1f} kB")
