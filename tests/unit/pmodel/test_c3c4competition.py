"""Test C3C4Competition class.

This is slightly dubious as the test values are those predicted by the first
implementation of the code. That _has_ been checked against an initial reference
implementation by Aliénor Lavergne, so these are a canonical set of predictions
and shouldn't change trivially.

Runs a simple scalar test for each of the different optchi methods.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose

# Values from previous parameterisation kept temporarily to check broad agreement


@pytest.mark.parametrize(
    argnames=["pmodel_c3_args", "pmodel_c4_args", "expected"],
    argvalues=[
        pytest.param(
            dict(method_optchi="prentice14"),
            dict(method_optchi="c4"),
            dict(
                frac_c4=np.array([0.24326492, 0.49976724]),  # 0.2152, 0.6136
                gpp_adv_c4=np.array([-0.09556041, 0.62461349]),  # 0.0956, 0.6246
                gpp_c3_contrib=np.array([154.22351567, 67.6401823]),  # 159.944, 52.242
                gpp_c4_contrib=np.array([44.84001926, 109.78688716]),  # 39.666, 134.803
                Delta13C_C3=np.array([14.9818654, 11.16359273]),  # 15.5375, 8.6222
                Delta13C_C4=np.array([1.52954263, 1.28807364]),  # 1.3531, 1.5816
            ),
            id="C3_prentice14",
        ),
        pytest.param(
            dict(method_optchi="lavergne20_c3"),
            dict(method_optchi="c4"),
            dict(
                frac_c4=np.array([0.23496997, 0.47608887]),  # 0.2035, 0.5783
                gpp_adv_c4=np.array([-0.1245185, 0.5644134]),  # -0.1245, 0.5644
                gpp_c3_contrib=np.array([161.0711687, 73.5679732]),  # 167.70, 59.214
                gpp_c4_contrib=np.array([43.31104468, 104.58531678]),  # 37.512, 127.04
                Delta13C_C3=np.array([15.90946862, 11.99987444]),  # 16.5637, 9.6586
                Delta13C_C4=np.array([1.47738761, 1.22704626]),  # 1.2796, 1.4905
            ),
            id="C3_lavergne20",
        ),
        pytest.param(
            dict(method_optchi="prentice14"),
            dict(method_optchi="c4_no_gamma"),
            dict(
                frac_c4=np.array([0.24326492, 0.49976724]),  # 0.2152, 0.6136
                gpp_adv_c4=np.array([-0.09556041, 0.62461349]),  # -0.09556, 0.62461
                gpp_c3_contrib=np.array([154.22351567, 67.6401823]),  # 159.94, 52.242
                gpp_c4_contrib=np.array([44.84001926, 109.78688716]),  # 39.666, 134.803
                Delta13C_C3=np.array([14.9818654, 11.16359273]),  # 15.5375, 8.6222
                Delta13C_C4=np.array([1.76903751, 1.93318991]),  # 1.5649, 2.3737
            ),
            id="C4",
        ),
        pytest.param(
            dict(method_optchi="lavergne20_c3"),
            dict(method_optchi="c4_no_gamma"),
            dict(
                frac_c4=np.array([0.23496997, 0.47608887]),  # 0.2035, 0.5783
                gpp_adv_c4=np.array([-0.1245185, 0.5644134]),  # -0.1245, 0.5644
                gpp_c3_contrib=np.array([161.0711687, 73.5679732]),  # 167.70, 59.21
                gpp_c4_contrib=np.array([43.31104468, 104.58531678]),  # 37.5120, 127.04
                Delta13C_C3=np.array([15.90946862, 11.99987444]),  # 16.5637, 9.6586
                Delta13C_C4=np.array([1.70871609, 1.8415977]),  # 1.4800, 2.2370
            ),
            id="C4_no_gamma",
        ),
    ],
)
def test_c3c4competition(pmodel_c3_args, pmodel_c4_args, expected):
    """Test the C3/C4 competition model.

    The test values were calculated when PModel still used the Stocker default phi0 and
    the high precision water viscosity and density methods. The parameterisation of the
    model has tweaked since but these settings have been kept the same to check that the
    new test values are broadly similar to the original ones.
    """
    from pyrealm.constants import CoreConst
    from pyrealm.pmodel import (
        C3C4Competition,
        CarbonIsotopes,
        PModelEnvironment,
    )
    from pyrealm.pmodel.pmodel import PModel

    env = PModelEnvironment(
        tc=np.array([20, 35]),
        patm=np.array([101325]),
        co2=np.array([400]),
        vpd=np.array([1000]),
        theta=np.array([0.5]),
        fapar=np.array([1]),
        ppfd=np.array([800]),
        core_const=CoreConst(
            water_density_method="fisher", water_viscosity_method="huber"
        ),
    )

    pmodel_c3 = PModel(env, **pmodel_c3_args, reference_kphio=0.081785)
    pmodel_c4 = PModel(env, **pmodel_c4_args, reference_kphio=0.081785)

    comp = C3C4Competition(
        pmodel_c3.gpp,
        pmodel_c4.gpp,
        treecover=np.array([0, 0]),
        below_t_min=np.array([False, False]),
        cropland=np.array([False, False]),
    )

    d13CO2 = np.array([-8.4])
    D14CO2 = np.array([19.2])

    pmodel_c3_iso = CarbonIsotopes(pmodel_c3, d13CO2=d13CO2, D14CO2=D14CO2)
    pmodel_c4_iso = CarbonIsotopes(pmodel_c4, d13CO2=d13CO2, D14CO2=D14CO2)

    comp.estimate_isotopic_discrimination(
        d13CO2=np.array([-8.4]),
        Delta13C_C3_alone=pmodel_c3_iso.Delta13C,
        Delta13C_C4_alone=pmodel_c4_iso.Delta13C,
    )

    for ky in expected:
        assert_allclose(getattr(comp, ky), expected[ky], atol=0.001)
