from __future__ import annotations

from .poisson import PoissonModel


class DixonColesModel(PoissonModel):
    """Poisson amb correcció τ de Dixon–Coles (1997) per a marcadors baixos."""

    name = "dixon-coles"
    use_rho = True
