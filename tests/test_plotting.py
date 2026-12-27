"""The notebooks' tables: numbers in e notation written as powers of ten."""

from boltzemu.plotting import scientific


def test_scientific():
    assert scientific("2.5e-04") == r"$2.5 \times 10^{-4}$"
    assert scientific("1e-4") == "$10^{-4}$"
    assert scientific("0.0e+00") == "0"
    assert scientific("6.1e-09%") == r"$6.1 \times 10^{-9}$%"
    assert scientific("0.036 %") == "0.036 %"                           # plain numbers unchanged
    assert scientific("`A_s` = 2.1e-09") == r"`A_s` = $2.1 \times 10^{-9}$"
    assert scientific("$10^{-3}$ and `np.geomspace(1e-4, 1)`") == "$10^{-3}$ and `np.geomspace(1e-4, 1)`"
