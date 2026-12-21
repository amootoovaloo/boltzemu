"""Modified gravity in the mu-Sigma parametrisation (CCL's modified_gravity.MuSigmaMG), for
Cosmology(mg_parametrization=MuSigmaMG(mu_0=..., sigma_0=...)).

Gravity acts on matter as (1 + mu) and on light as (1 + Sigma) times general relativity, both scale-independent and
growing with dark energy (Abbott et al. 2018, arXiv:1810.02499, eq. 9):

    mu(a) = mu_0 Omega_de(a) / Omega_de(1),    Sigma(a) = sigma_0 Omega_de(a) / Omega_de(1).

mu enters the source of the growth equation (background.Expansion, backends.growth.ode), and through D(z) the power
spectra, sigma8, halofit, f(z) and the halo model. Sigma multiplies the lensing kernels: cosmic shear,
magnification and CMB lensing. The ISW tracer follows CCL: its growth rate includes mu, but Sigma is not applied.
sigma8 is that of the modified cosmology; to compare theories at the same early universe, give A_s.

CCL's scale-dependent parameters (c1_mg, c2_mg, lambda_mg) need an external code there (ISiTGR) and are refused here.
"""

import equinox as eqx


class MuSigmaMG(eqx.Module):
    """mu-Sigma modified gravity; general relativity at mu_0 = sigma_0 = 0. Both are differentiable."""

    mu_0: float = 0.0
    sigma_0: float = 0.0
    c1_mg: float = eqx.field(static=True, default=1.0)
    c2_mg: float = eqx.field(static=True, default=1.0)
    lambda_mg: float = eqx.field(static=True, default=0.0)

    def __check_init__(self):
        scales = (self.c1_mg, self.c2_mg, self.lambda_mg)
        if not (scales[:2] == (1, 1) or scales == (0, 0, 0)):
            raise NotImplementedError("scale-dependent modified gravity (c1_mg, c2_mg, lambda_mg) is not supported")

    def changes_growth(self):
        """False only if mu_0 is known to be zero (a traced mu_0 counts as a change)."""
        return not (isinstance(self.mu_0, (int, float)) and self.mu_0 == 0)
