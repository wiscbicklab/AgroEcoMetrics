import numpy as np
import pytest

from agroecometrics import equations


def test_fao56_example_20():
    # FAO-56, chapter 4: Lyon, July, ETo = 5.0 mm/day with Equation 52
    # https://www.fao.org/4/x0490e/x0490e08.htm
    eto = equations.hargreaves(np.array([14.8]), np.array([26.6]), np.array([195]), 45.72)
    assert eto[0] == pytest.approx(5.0, abs=0.05)
