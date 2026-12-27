"""boltzemu figure style and helpers (requires matplotlib).

    from boltzemu.plotting import COLORS, LINES, use_style, ratio_axes, tolerance_band

Each model keeps one colour and one line style in every figure, so curves are told apart
by dash as well as colour (the orange and aqua slots are below 3:1 contrast on white). The model colours
stay apart under the three kinds of colour blindness (simulated with Machado et al. 2009): the closest
pair is 0.11 apart in OKLab, about ten times the smallest visible difference.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

try:
    from IPython import get_ipython
    from matplotlib_inline.backend_inline import set_matplotlib_formats
except ImportError:  # no IPython: figures are only saved, at savefig.dpi
    get_ipython = None

STYLE = Path(__file__).with_name("boltzemu.mplstyle")

COLORS = {
    "class": "#191919",          # reference solver: near-black
    "boltzemu": "#257de0",       # boltzemu: blue
    "eisenstein_hu": "#f47230",  # fitting formula: orange
    "exact": "#00b894",          # exact (analytic) results: aqua
    "fluid": "#b8318c",          # simplified perturbation equations, reference solver: magenta
    "ode": "#3d6b00",            # growth equation with radiation, ODE solution: olive green
    "band": "#ececec",           # tolerance band
    "zero": "#9c9c9c",           # zero line on ratio panels
    "annotation": "#666666",     # secondary text
}

LINES = {
    "class": dict(color=COLORS["class"], lw=2.6, ls="-", label="CLASS"),
    "boltzemu": dict(color=COLORS["boltzemu"], lw=2.0, ls="-", label="boltzemu"),
    "eisenstein_hu": dict(color=COLORS["eisenstein_hu"], lw=2.0, ls=(0, (6, 3)), label="Eisenstein–Hu"),
    "exact": dict(color=COLORS["exact"], lw=2.0, ls=(0, (1.5, 2.5)), label="exact integral"),
    "fluid": dict(color=COLORS["fluid"], lw=2.0, ls=(0, (8, 2, 1.5, 2)), label="fluid model"),
    "ode": dict(color=COLORS["ode"], lw=2.0, ls=(0, (5, 2.5)), label="growth equation with radiation"),
}


# signed errors: blue (negative) - neutral grey - orange (positive)
DIVERGING = LinearSegmentedColormap.from_list("boltzemu_diverging",
                                              ["#0d4a91", "#257de0", "#f0f0f0", "#f47230", "#a83c0c"])

# ordered parameter values (e.g. three values of Omega_m): one hue, light to dark
SEQUENTIAL_BLUES = ["#7fb2ee", "#257de0", "#0d4a91"]

# five ordered values (e.g. redshifts), light to dark: ColorBrewer "Blues", OKLab lightness 0.82 -> 0.41
SEQUENTIAL_BLUES_5 = ["#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#084594"]


def use_style():
    """Apply the boltzemu style to all following figures.

    In a notebook, figures are also shown at twice the resolution ("retina"), so that they are sharp on
    high-density screens and on the documentation site.
    """
    plt.style.use(STYLE)
    if get_ipython is not None and get_ipython() is not None:
        set_matplotlib_formats("retina")


def ratio_axes(figsize=(7, 5.6), height_ratios=(2.6, 1)):
    """A main panel above a ratio panel, sharing the x axis, with no gap between them."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=figsize, sharex=True,
                                      gridspec_kw=dict(height_ratios=height_ratios, hspace=0.0))
    return fig, top, bottom


def tolerance_band(ax, half_width, label=None):
    """Shade +/- half_width around zero and draw the zero line, on a ratio panel."""
    ax.axhspan(-half_width, half_width, color=COLORS["band"], lw=0, zorder=0)
    ax.axhline(0, color=COLORS["zero"], lw=0.8, zorder=1)
    if label:
        ax.text(0.99, 0.04, label, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=10, color=COLORS["annotation"])


def note(ax, text, loc=(0.03, 0.05), **kw):
    """Small grey text in axes coordinates (parameters, captions inside the panel)."""
    ax.text(*loc, text, transform=ax.transAxes, fontsize=10, color=COLORS["annotation"], **kw)


def plain(label):
    r"""A LaTeX label as plain text, for printing: `"$\Omega_k = 0.05$"` gives `"Omega_k = 0.05"`."""
    import re  # noqa: PLC0415 (only for this helper)

    text = label.replace("$", "")
    text = re.sub(r"\\(?:mathrm|mathbf|text|rm)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[,;:! ]", " ", text)
    text = re.sub(r"\\([A-Za-z]+)", r" \1 ", text)          # \Omega -> Omega, \ln -> ln
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r" ?_ ?", "_", text)
    text = re.sub(r"\( ", "(", re.sub(r" \)", ")", text))
    return re.sub(r"\s+", " ", text).strip()


def table(rows, columns, caption=None):
    """A table for notebooks and the documentation, in place of printed lines: shown as Markdown.

    Args:
        rows: The rows, each a list of values (formatted as they should appear: numbers as strings).
        columns: The column titles.
        caption: A line under the table, or None.

    Returns:
        An IPython `Markdown` object: the last expression of a cell shows it; elsewhere, `display(table(...))`.
        Text columns are aligned left, numbers right.
    """
    from IPython.display import Markdown  # noqa: PLC0415 (notebooks only)

    def numeric(value):
        try:
            float(str(value).replace("%", "").replace(",", "").strip())
            return True
        except ValueError:
            return False

    right = [all(numeric(row[i]) for row in rows) for i in range(len(columns))]
    lines = ["| " + " | ".join(scientific(c) for c in columns) + " |",
             "|" + "|".join("---:" if r else ":---" for r in right) + "|"]
    lines += ["| " + " | ".join(scientific(v) for v in row) + " |" for row in rows]
    if caption:
        lines += ["", f"*{scientific(caption)}*"]
    return Markdown("\n".join(lines))


_E_NUMBER = re.compile(r"(?<![\w.])([-+]?\d+(?:\.\d+)?)e([-+]?\d+)(?![\w.])")
_CODE_OR_MATH = re.compile(r"(`[^`]*`|\$[^$]*\$)")


def scientific(text):
    r"""text with its numbers in e notation written as a physicist would: 2.5e-04 as $2.5 \times 10^{-4}$, 0.0e+00
    as 0. Code (in backticks) and mathematics (in dollars) are left as they are."""

    def one(match):
        mantissa, exponent = match.group(1), int(match.group(2))
        if float(mantissa) == 0:
            return "0"
        if exponent == 0:
            return mantissa
        if float(mantissa) == 1:
            return f"$10^{{{exponent}}}$"
        return f"${mantissa} \\times 10^{{{exponent}}}$"

    parts = _CODE_OR_MATH.split(str(text))
    return "".join(part if _CODE_OR_MATH.fullmatch(part) else _E_NUMBER.sub(one, part) for part in parts)
