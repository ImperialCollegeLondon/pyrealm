"""The competition_const module TODO."""

from dataclasses import dataclass

from pyrealm.constants import ConstantsClass


@dataclass(frozen=True)
class C3C4Const(ConstantsClass):
    r"""Model constants for the C3C4Competition class.

    This data class holds statistically estimated coefficients used to calculate the
    fraction of C4 plants based on the relative GPP of C3 and C4 plants for given
    conditions and estimated treecover :cite:p:`lavergne:2026a`.
    """

    # Non-linear regression of fraction C4 plants from proportion GPP advantage
    # of C4 over C3 plants
    adv_to_frac_k: float = 4.28
    """Coefficient k of C4 fraction estimation"""
    adv_to_frac_q: float = 0.23
    """Coefficient 1 of C4 fraction estimation"""

    # Conversion parameters to estimate tree cover from  C3 GPP
    gpp_to_tree_cover: tuple[float, float, float] = (15.85, 1.47, -7.17)
    """Coefficients a, b and c of tree cover estimation equation."""
    c3_forest_closure_gpp: float = 2.8
    """GPP at which forest canopy closure occurs"""
