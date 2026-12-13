import numpy as np
import pytest

import pynof


@pytest.mark.parametrize("method", ["Softmax", "Trigonometric"])
@pytest.mark.parametrize("ndoc,ncwo", [(2, 1), (3, 2), (2, 3), (2, 9)])
def test_initial_occupations_are_uniform_within_each_pair(method, ndoc, ncwo):
    guess = pynof.compute_gammas_softmax if method == "Softmax" else pynof.compute_gammas_trigonometric
    gamma = guess(ndoc, ncwo)
    n, _ = pynof.ocupacion(gamma, 0, ndoc, ndoc, ndoc * ncwo, ndoc * (1 + ncwo), ndoc, ncwo, False, method)
    np.testing.assert_allclose(n[:ndoc], 0.999)
    np.testing.assert_allclose(n[ndoc:], 0.001 / ncwo)
