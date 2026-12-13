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


@pytest.mark.parametrize("ncwo", [1, 3])
def test_restart_recovers_logits_for_every_partner(ncwo):
    x = np.array([-50.0, -3.0, -4.0, -2.0, -200.0, -1.0])[: 2 * ncwo]
    n, _ = pynof.ocupacion_softmax(x, 0, 2, 2, x.size, x.size + 2, 2, ncwo, False)
    restored = pynof.n_to_gammas_softmax(n, 0, 2, 2, ncwo)
    np.testing.assert_allclose(restored, x, atol=1e-14, rtol=1e-15)


@pytest.mark.parametrize("high_spin,single", [(False, 0.5), (True, 1.0)])
def test_frozen_core_and_single_do_not_move(high_spin, single):
    n = np.array([1.0, 0.9, 0.7, single, 0.3, 0.1])
    x = np.log([0.3 / 0.7, 0.1 / 0.9])
    actual, jac = pynof.ocupacion_softmax(x, 1, 2, 4, 2, 6, 3, 1, high_spin)
    np.testing.assert_allclose(actual, n)
    np.testing.assert_allclose(jac, [[0, 0], [0, -0.09], [-0.21, 0], [0, 0], [0.21, 0], [0, 0.09]])
    np.testing.assert_allclose(pynof.n_to_gammas_softmax(n, 1, 2, 3, 1), x)


def test_restart_from_zero_weak_occupation_has_finite_parameters():
    x = pynof.n_to_gammas_softmax(np.array([1.0, 0.0]), 0, 1, 1, 1)
    assert np.isfinite(x).all()
    n, _ = pynof.ocupacion_softmax(x, 0, 1, 1, 1, 2, 1, 1, False)
    assert n[1] < 1e-300


def test_restart_rejects_short_occupation_vector():
    with pytest.raises(ValueError, match="occupation"):
        pynof.n_to_gammas_softmax(np.array([0.9, 0.7, 0.3]), 0, 2, 2, 1)
