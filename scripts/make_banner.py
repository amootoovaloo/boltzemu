"""The README banner: the cover's lockup, the logo beside the wordmark, on the cover's dark gradient.

The wordmark is set in Space Grotesk (SIL Open Font License 1.1, https://github.com/google/fonts/tree/main/ofl/
spacegrotesk) and drawn as outlines, so that the banner needs no font where it is shown (GitHub shows SVG images
without their web fonts); the logo (docs/assets/logo/mark-256.png) is embedded.

    uv run --with fonttools python scripts/make_banner.py SpaceGrotesk[wght].ttf
"""

import base64
import random
import sys
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

ROOT = Path(__file__).resolve().parents[1]
FONT = sys.argv[1]
OUT = ROOT / "docs" / "assets" / "banner.svg"
LOGO = ROOT / "docs" / "assets" / "logo" / "mark-256.png"
W, H, SIZE, TRACK = 1200, 340, 170, -0.03       # banner, font size (px), letter spacing (em), as on the cover
LOGO_SIZE, GAP = 240, 30                        # the logo beside the wordmark, as on the cover


def outlines(text, weight, x, baseline):
    font = instantiateVariableFont(TTFont(FONT), {"wght": weight}, inplace=False)
    glyphs, cmap, upem = font.getGlyphSet(), font.getBestCmap(), font["head"].unitsPerEm
    scale, paths = SIZE / upem, []
    for ch in text:
        name = cmap[ord(ch)]
        pen = SVGPathPen(glyphs)
        glyphs[name].draw(TransformPen(pen, (scale, 0, 0, -scale, x, baseline)))
        paths.append(pen.getCommands())
        x += glyphs[name].width * scale + TRACK * SIZE
    return " ".join(paths), x


# measure, then centre the logo and the wordmark together
_, end_boltz = outlines("boltz", 700, 0, 0)
_, end_all = outlines("emu", 500, end_boltz, 0)
text_width = end_all - TRACK * SIZE
left = (W - (LOGO_SIZE + GAP + text_width)) / 2
baseline = H / 2 + SIZE * 0.26
boltz, x = outlines("boltz", 700, left + LOGO_SIZE + GAP, baseline)
emu, _ = outlines("emu", 500, x, baseline)
logo_y = baseline - SIZE * 0.36 - LOGO_SIZE / 2                  # centred on the letters' x-height
logo = base64.b64encode(LOGO.read_bytes()).decode()

random.seed(4)
stars = []
for _ in range(110):
    depth = 0.2 + 0.8 * random.random() ** 2
    colour = "#ffd180" if random.random() < 0.12 else "#e8eaf6"
    stars.append(f'<circle cx="{random.uniform(0, W):.1f}" cy="{random.uniform(0, H):.1f}" '
                 f'r="{0.5 + 1.4 * depth:.2f}" fill="{colour}" opacity="{0.25 + 0.65 * depth:.2f}"/>')

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img"
     aria-label="boltzemu">
  <title>boltzemu</title>
  <!-- wordmark set in Space Grotesk (SIL Open Font License 1.1), drawn as outlines -->
  <defs>
    <radialGradient id="sky" cx="20%" cy="30%" r="95%">
      <stop offset="0" stop-color="#3949ab"/>
      <stop offset="0.45" stop-color="#1a237e"/>
      <stop offset="1" stop-color="#0b0f2e"/>
    </radialGradient>
    <linearGradient id="boltz" x1="0" y1="0" x2="1" y2="0.18">
      <stop offset="0" stop-color="#ffffff"/>
      <stop offset="0.45" stop-color="#c5cae9"/>
      <stop offset="1" stop-color="#8c9eff"/>
    </linearGradient>
    <linearGradient id="emu" x1="0" y1="0" x2="1" y2="0.18">
      <stop offset="0" stop-color="#ff8a80"/>
      <stop offset="1" stop-color="#ffd180"/>
    </linearGradient>
    <radialGradient id="halo">
      <stop offset="0" stop-color="#8c9eff" stop-opacity="0.35"/>
      <stop offset="1" stop-color="#8c9eff" stop-opacity="0"/>
    </radialGradient>
    <filter id="glow" x="-20%" y="-40%" width="140%" height="180%">
      <feGaussianBlur stdDeviation="14" result="blur"/>
      <feColorMatrix in="blur" values="0 0 0 0 0.55  0 0 0 0 0.62  0 0 0 0 1  0 0 0 0.35 0"/>
    </filter>
  </defs>
  <rect width="{W}" height="{H}" rx="18" fill="url(#sky)"/>
  <g>{"".join(stars)}</g>
  <circle cx="{left + LOGO_SIZE / 2:.1f}" cy="{logo_y + LOGO_SIZE / 2:.1f}" r="{LOGO_SIZE * 0.42:.1f}"
          fill="url(#halo)"/>
  <image x="{left:.1f}" y="{logo_y:.1f}" width="{LOGO_SIZE}" height="{LOGO_SIZE}"
         href="data:image/png;base64,{logo}"/>
  <g filter="url(#glow)"><path d="{boltz} {emu}"/></g>
  <path d="{boltz}" fill="url(#boltz)"/>
  <path d="{emu}" fill="url(#emu)"/>
</svg>
'''
OUT.write_text(svg)
print(OUT, f"{len(svg) / 1024:.0f} kB")
