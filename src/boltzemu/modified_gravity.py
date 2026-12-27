r"""Modified gravity in the $\mu$-$\Sigma$ parametrisation (CCL's `modified_gravity.MuSigmaMG`).

Use it as `Cosmology(mg_parametrization=MuSigmaMG(mu_0=..., sigma_0=...))`. Gravity acts on matter as $1 + \mu$
times general relativity, and on light as $1 + \Sigma$, both independent of scale and growing with dark energy
(Abbott et al. 2018, arXiv:1810.02499, eq. 9):

$$
\begin{gathered}
\mu(a) = \mu_0 \frac{\Omega_{de}(a)}{\Omega_{de}(1)}, \\
\Sigma(a) = \Sigma_0 \frac{\Omega_{de}(a)}{\Omega_{de}(1)}.
\end{gathered}
$$

$\mu$ enters the source of the growth equation, and through $D(z)$ the power spectra, $\sigma_8$, halofit, $f(z)$
and the halo model. $\Sigma$ multiplies the lensing kernels: cosmic shear, magnification and CMB lensing. The ISW
tracer follows CCL: its growth rate includes $\mu$, but $\Sigma$ is not applied. $\sigma_8$ is that of the modified
cosmology; to compare theories with the same early universe, give $A_s$.

CCL's scale-dependent parameters (`c1_mg`, `c2_mg`, `lambda_mg`) are refused, as CCL refuses them unless ISiTGR,
a modified Boltzmann code, computes the linear spectrum (`transfer_function="boltzmann_isitgr"`).
"""

import equinox as eqx


class MuSigmaMG(eqx.Module):
    r"""$\mu$-$\Sigma$ modified gravity; general relativity at $\mu_0 = \Sigma_0 = 0$.

    Attributes:
        mu_0: $\mu_0$, the change of the gravity that matter feels today (differentiable).
        sigma_0: $\Sigma_0$, the change of the gravity that light feels today (differentiable).
        c1_mg: CCL's scale dependence; only the default (none) is supported.
        c2_mg: As c1_mg.
        lambda_mg: As c1_mg.
    """

    mu_0: float = 0.0
    sigma_0: float = 0.0
    c1_mg: float = eqx.field(static=True, default=1.0)
    c2_mg: float = eqx.field(static=True, default=1.0)
    lambda_mg: float = eqx.field(static=True, default=0.0)

    def __check_init__(self):
        scales = (self.c1_mg, self.c2_mg, self.lambda_mg)
        if not (scales[:2] == (1, 1) or scales == (0, 0, 0)):
            raise NotImplementedError(
                "scale-dependent modified gravity (c1_mg, c2_mg, lambda_mg) needs ISiTGR, as in CCL, where it requires "
                'transfer_function="boltzmann_isitgr"; boltzemu runs no Boltzmann code. mu_0 and sigma_0 alone are '
                "supported"
            )

    def changes_growth(self):
        r"""False only if $\mu_0$ is known to be zero (a traced $\mu_0$ counts as a change)."""
        return not (isinstance(self.mu_0, (int, float)) and self.mu_0 == 0)
