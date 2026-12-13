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
