"""The notebooks' tables: numbers in e notation written as powers of ten."""

from boltzemu.plotting import scientific


def test_scientific():
    assert scientific("2.5e-04") == r"$2.5 \times 10^{-4}$"
    assert scientific("1e-4") == "$10^{-4}$"
    assert scientific("0.0e+00") == "0"
    assert scientific("6.1e-09%") == r"$6.1 \times 10^{-9}$%"
    assert scientific("0.036 %") == "0.036 %"  # plain numbers unchanged
    assert scientific("`A_s` = 2.1e-09") == r"`A_s` = $2.1 \times 10^{-9}$"
    assert scientific("$10^{-3}$ and `np.geomspace(1e-4, 1)`") == "$10^{-3}$ and `np.geomspace(1e-4, 1)`"


def test_figures_are_transparent_on_the_site_and_white_on_disk():
    # the site shows each figure on the page's own background, light or dark; saved files stay white
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    from boltzemu.plotting import use_style  # noqa: PLC0415

    use_style()
    assert matplotlib.colors.to_rgba(plt.rcParams["figure.facecolor"])[3] == 0
    assert matplotlib.colors.to_rgba(plt.rcParams["axes.facecolor"])[3] == 0
    assert matplotlib.colors.to_rgba(plt.rcParams["savefig.facecolor"]) == (1.0, 1.0, 1.0, 1.0)
