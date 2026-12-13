from types import SimpleNamespace

import numpy as np
import pytest

import pynof


def parameters(ncwo=1, ista=0, method="Softmax"):
    return SimpleNamespace(
        ipnof=7, ista=ista, no1=0, ndoc=2, nsoc=0, nbeta=2, nalpha=2, ndns=2,
        ncwo=ncwo, nbf5=2 + 2 * ncwo, nv=2 * ncwo, MSpin=0, HighSpin=False, occ_method=method,
    )


@pytest.mark.parametrize("logit,dominant", [(-40.0, 0), (40.0, 3)])
@pytest.mark.parametrize("ista", [0, 1])
def test_both_orbitals_of_a_pair_have_the_same_interpair_factor(logit, dominant, ista):
    p = parameters(ista=ista)
    x = np.array([0.0, logit])
    n, _ = pynof.ocupacion_softmax(x, 0, 2, 2, 2, 4, 2, 1, False)
    _, ck = pynof.PNOFi_selector(n, p)
    _, dab = pynof.compute_2RDM(p, n)
    # The other pair has two equal occupations and a factor of 1/2.
    factor = np.exp(-20.0) if ista == 0 else 2 * np.exp(-40.0)
    assert n[dominant] == 1.0
    for i in (0, 3):
        np.testing.assert_allclose(dab[i, i, 1, 1], -factor / 2, rtol=2e-15, atol=0)
        np.testing.assert_allclose(ck[i, 1], (n[i] + factor) / 2, rtol=2e-15, atol=0)


def test_dominant_weak_orbital_includes_all_other_members_of_its_pair():
    p = parameters(ncwo=3)
    # Pair (0,3,5,7) has a unit occupation at 5. Pair (1,2,4,6) is uniform.
    x = np.array([0.0, 0.0, 0.0, 40.0, 0.0, 0.0])
    n, _ = pynof.ocupacion_softmax(x, 0, 2, 2, 6, 8, 2, 3, False)
    _, ck = pynof.PNOFi_selector(n, p)
    expected = 0.25 + np.sqrt(3 * np.exp(-40.0)) * np.sqrt(0.25 * 0.75)
    np.testing.assert_allclose(ck[5, 1], expected, atol=0, rtol=2e-15)


def test_globally_normalized_ebi_keeps_individual_holes():
    n = np.array([0.9, 0.8, 0.1, 0.2])
    _, ck = pynof.PNOFi_selector(n, parameters(method="EBI"))
    np.testing.assert_allclose(ck[0, 1], 0.9 * 0.8 + 0.3 * 0.4)


def test_pnof7_selectors_accept_existing_parameter_records_without_occ_method():
    p = parameters()
    del p.occ_method
    n = np.array([0.9, 0.8, 0.2, 0.1])
    _, ck = pynof.PNOFi_selector(n, p)
    _, dck = pynof.der_PNOFi_selector(n, np.zeros((4, 2)), p)
    del p.ista
    _, dab = pynof.compute_2RDM(p, n)
    np.testing.assert_allclose(ck[0, 1], 0.84)
    np.testing.assert_array_equal(dck, 0)
    np.testing.assert_allclose(dab[0, 0, 1, 1], -0.12)


@pytest.mark.parametrize("logit", [-710.0, -80.0, -37.0, 37.0, 80.0, 710.0])
@pytest.mark.parametrize("partner", [3, 1], ids=["intrapair", "interpair"])
def test_exchange_gradient_at_almost_integer_occupations(logit, partner):
    p = parameters()
    x = np.array([0.0, logit])
    j = np.zeros((4, 4))
    k = np.zeros_like(j)
    k[0, partner] = k[partner, 0] = 1.0
    grad = pynof.calcoccg(x, j, k, np.zeros(4), p)
    # Pair (0,3) has occupations a,b. Pair (1,2) is equally occupied.
    # For these integrals E is either -2 sqrt(ab) or -a - sqrt(ab).
    root = np.exp(-abs(logit) / 2) / (1 + np.exp(-abs(logit)))
    intra = np.tanh(logit / 2) * root
    expected = intra if partner == 3 else root**2 + intra / 2
    np.testing.assert_allclose(grad[1], expected, rtol=3e-15, atol=0)


@pytest.mark.parametrize("logit", [-1000.0, 1000.0])
def test_zero_occupations_at_underflow_produce_finite_derivatives(logit):
    p = parameters()
    x = np.array([0.0, logit])
    grad = pynof.calcoccg(x, np.zeros((4, 4)), np.ones((4, 4)), np.zeros(4), p)
    assert np.isfinite(grad).all()
    assert grad[1] == 0


def test_product_of_two_tiny_weak_occupations_does_not_underflow_before_sqrt():
    p = parameters(ncwo=2)
    x = np.array([0.0, -400.0, 0.0, -420.0])
    n, _ = pynof.ocupacion_softmax(x, 0, 2, 2, 4, 6, 2, 2, False)
    _, ck = pynof.PNOFi_selector(n, p)
    _, dab = pynof.compute_2RDM(p, n)
    j = np.zeros((6, 6))
    k = np.zeros_like(j)
    k[3, 5] = k[5, 3] = 1.0
    grad = pynof.calcoccg(x, j, k, np.zeros(6), p)
    root = np.exp(-410.0)
    np.testing.assert_allclose(ck[3, 5], -root, rtol=2e-15, atol=0)
    np.testing.assert_allclose(dab[3, 3, 5, 5], root, rtol=2e-15, atol=0)
    np.testing.assert_allclose(grad[[1, 3]], root, rtol=2e-15, atol=0)


@pytest.mark.parametrize("ista", [0, 1])
def test_gradient_for_multiple_partners_matches_energy_differences(ista):
    p = parameters(ncwo=3, ista=ista)
    x = np.array([1.4, -3.2, 0.05, -4.2, -4.5, -2.7])
    rng = np.random.default_rng(3)
    j, k = rng.standard_normal((2, 8, 8))
    args = (j + j.T, k + k.T, rng.standard_normal(8), p)
    step = 1e-5
    fd = [(pynof.calcocce(x + dx, *args) - pynof.calcocce(x - dx, *args)) / (2 * step)
          for dx in step * np.eye(p.nv)]
    np.testing.assert_allclose(pynof.calcoccg(x, *args), fd, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("ref", [0.49, 0.9])
def test_short_pnof7_vector_is_rejected_before_partner_indexing(ref):
    n = np.array([ref, 0.9, 0.1])
    p = parameters()
    with pytest.raises(ValueError, match="occupations"):
        pynof.PNOFi_selector(n, p)
    with pytest.raises(ValueError, match="occupations"):
        pynof.der_PNOFi_selector(n, np.zeros((4, 2)), p)
    with pytest.raises(ValueError, match="occupations"):
        pynof.compute_2RDM(p, n)


def test_inconsistent_derivative_dimensions_are_rejected():
    p = parameters()
    n = np.array([0.9, 0.8, 0.2, 0.1])
    with pytest.raises(ValueError, match="dimensions"):
        pynof.der_PNOFi_selector(n, np.zeros((4, 1)), p)


@pytest.mark.parametrize("ref,other", [(0, 3), (3, 0), (5, 0)])
@pytest.mark.parametrize("interpair", [False, True])
def test_cross_derivative_survives_an_underflowed_softmax_product(ref, other, interpair):
    p = parameters(ncwo=2)
    # One dominant orbital and two small ones. Pick different labels for
    # the dominant orbital to exercise the implicit reference as well.
    logits = {ref: 0.0, other: -400.0}
    last = next(i for i in (3, 5) if i not in logits)
    logits[last] = -420.0
    x = np.array([0.0, logits[3] - logits[0], 0.0, logits[5] - logits[0]])
    j = np.zeros((6, 6))
    k = np.zeros_like(j)
    partner = 1 if interpair else ref
    k[other, partner] = k[partner, other] = 1.0
    gradient = pynof.calcoccg(x, j, k, np.zeros(6), p)
    # dE/dx_last is 2 n_last sqrt(n_ref n_other) within the pair.
    # For exchange with the uniform pair it is Phi_1 n_last sqrt(n_other)
    # to FP64 precision. Phi_1 = sqrt((1/3)(2/3)).
    factor = np.sqrt(2.0) / 3 if interpair else 2.0
    np.testing.assert_allclose(gradient[last - 2], factor * np.exp(-620.0), rtol=3e-15, atol=0)


def test_derivative_selector_respects_explicit_zero_jacobian():
    p = parameters(ncwo=2)
    n = np.array([0.7, 0.8, 0.1, 0.2, 0.1, 0.1])
    dj, dk = pynof.der_PNOFi_selector(n, np.zeros((6, 4)), p)
    np.testing.assert_array_equal(dj, 0)
    np.testing.assert_array_equal(dk, 0)
