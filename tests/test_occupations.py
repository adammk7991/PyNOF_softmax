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


@pytest.mark.parametrize("logit", [-1000.0, -710.0, -40.0, 0.0, 40.0, 710.0, 1000.0])
def test_single_partner_derivatives_cancel_even_when_one_occupation_rounds_to_one(logit):
    x = np.array([logit])
    n, jac = pynof.ocupacion_softmax(x, 0, 1, 1, 1, 2, 1, 1, False)
    t = np.exp(-abs(logit))
    expected = np.array([1.0, t]) / (1 + t)
    np.testing.assert_allclose(n, expected if logit <= 0 else expected[::-1], rtol=2e-15, atol=0)
    np.testing.assert_allclose(jac[:, 0], [-t / (1 + t)**2, t / (1 + t)**2], rtol=2e-15, atol=0)
    assert jac.sum() == 0


def test_dominant_partner_counts_the_reference_and_all_other_partners():
    n, jac = pynof.ocupacion_softmax(np.array([40.0, 0.0, -1.0]), 0, 1, 1, 3, 4, 1, 3, False)
    assert n[1] == 1.0
    np.testing.assert_allclose(jac[1, 0], (2 + np.exp(-1.0)) * np.exp(-40.0), rtol=2e-15, atol=0)
    np.testing.assert_allclose(jac.sum(axis=0), 0.0, atol=1e-32)


def test_unequal_pairs_have_independent_normalization_and_correct_jacobian():
    x = np.array([999.0, -0.5, 1000.0, 0.75, 998.0, -3.0])

    def occupations(values):
        return pynof.ocupacion_softmax(values, 0, 2, 2, 6, 8, 2, 3, False)

    n, jac = occupations(x)
    for pair in ([0, 3, 5, 7], [1, 2, 4, 6]):
        np.testing.assert_allclose(n[pair].sum(), 1.0, atol=2e-16)
        np.testing.assert_allclose(jac[pair].sum(axis=0), 0.0, atol=1e-16)
    for column, step in enumerate(1e-4 * np.eye(x.size)):
        fd = (occupations(x + step)[0] - occupations(x - step)[0]) / 2e-4
        np.testing.assert_allclose(jac[:, column], fd, rtol=3e-8, atol=1e-12)


@pytest.mark.parametrize("method", ["Softmax", "Trigonometric"])
def test_pair_without_weak_orbitals_has_no_free_parameters(method):
    n, jac = pynof.ocupacion(np.empty(0), 0, 2, 2, 0, 2, 2, 0, False, method)
    np.testing.assert_array_equal(n, [1.0, 1.0])
    assert jac.shape == (2, 0)


def test_short_logits_cannot_broadcast_across_multiple_partners():
    with pytest.raises(ValueError, match="softmax"):
        pynof.ocupacion_softmax(np.array([-1.0]), 0, 1, 1, 2, 3, 1, 2, False)


def test_no_weak_orbitals_skip_minimization():
    mol = pynof.molecule("0 1\nHe 0 0 0\n")
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 7
    assert p.nv == 0
    result = pynof.occoptr(np.empty(0), np.eye(1), np.array([[-1.0]]), np.ones((1, 1, 1, 1)), [], p)
    energy, iterations, success, _, n, _, _ = result
    assert success and iterations == 0
    np.testing.assert_array_equal(n, [1.0])
    assert energy == -1.0
    p.set_ncwo(1)
    assert p.nv == 0 and p.nbf5 == 1


def test_trigonometric_restart_without_weak_orbitals():
    gamma = pynof.n_to_gammas_trigonometric(np.ones(2), 0, 2, 2, 0)
    assert gamma.shape == (0,)


def test_restart_with_zero_reference_and_nonzero_partner():
    x = pynof.n_to_gammas_softmax(np.array([0.0, 1.0]), 0, 1, 1, 1)
    assert np.isfinite(x).all()
    n, jac = pynof.ocupacion_softmax(x, 0, 1, 1, 1, 2, 1, 1, False)
    assert n[0] < 1e-300 and n[1] == 1.0
    assert np.isfinite(jac).all()
