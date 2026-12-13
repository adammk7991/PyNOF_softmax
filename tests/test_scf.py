import re
from types import SimpleNamespace

import numpy as np
import pytest

import pynof


@pytest.fixture
def h4(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    mol = pynof.molecule("0 1\nH 0 0 0\nH 0 0 1\nH 0 0 2\nH 0 0 3\n")
    p = pynof.param(mol, "6-31g")
    p.ipnof = 7
    p.orb_method = "ID"
    p.maxit = 2
    s, _, _, h, eri, b, _ = pynof.compute_integrals(p.wfn, mol, p)
    c = np.linalg.inv(np.linalg.cholesky(s).T)
    return mol, p, c, h, eri, b


def test_sort_does_not_swap_equal_occupations(h4):
    _, p, c, h, eri, b = h4
    x = np.zeros(p.nv)
    actual_c, actual_x = pynof.order_occupations_softmax(c, x, h, eri, b, p)
    np.testing.assert_array_equal(actual_c, c)
    np.testing.assert_array_equal(actual_x, x)


def test_iteration_uses_sorted_occupations_for_energy_gradients_and_next_id_step(h4, monkeypatch, capsys):
    mol, p, c, h, eri, b = h4
    # Swap 0 and 3 in the first SCF step, with two other weak partners.
    # This changes the signs of some intrapair exchange terms.
    x = np.array([-2.0, 1.5, -3.0, -1.0, -4.0, -2.0])
    steps = iter((pynof.compute_gammas_softmax(2, 3), x, None))
    states = []

    def optimize(fun, initial, args, **kwargs):
        target = next(steps)
        target = initial if target is None else target
        return SimpleNamespace(x=target, fun=fun(target, *args), nit=1, success=False)

    def record_id(c, n, h, eri, b, cj, ck, iteration, limit, f, p, printmode):
        states.append((c.copy(), n.copy(), cj.copy(), ck.copy()))
        e, *_ = pynof.ENERGY1r(c, n, h, eri, b, cj, ck, p)
        return e, c, 0, False, limit, f

    monkeypatch.setattr(pynof.minimization, "minimize", optimize)
    monkeypatch.setattr(pynof, "orboptr", record_id)
    result = pynof.compute_energy(mol, p, C=c)
    row = next(line.split() for line in capsys.readouterr().out.splitlines() if re.match(r"^\s*0\s+\d+\s+\d+", line))
    expected_c = c[:, [3, 1, 2, 0, 4, 5, 6, 7]]
    expected_x = np.array([-2.0, -1.5, -3.0, -2.5, -4.0, -3.5])
    n, _ = pynof.ocupacion_softmax(expected_x, 0, 2, 2, 6, 8, 2, 3, False)
    cj, ck = pynof.PNOFi_selector(n, p)
    g = pynof.calcorbg(np.zeros(p.nvar), n, cj, ck, expected_c, h, eri, b, p)
    mo = pynof.computeJKH_MO(expected_c, h, eri, b, p)
    e = pynof.calcocce(expected_x, *mo, p)
    go = pynof.calcoccg(expected_x, *mo, p)
    c_id, n_id, cj_id, ck_id = states[1]
    np.testing.assert_allclose(c_id, expected_c)
    np.testing.assert_allclose(n_id, n)
    np.testing.assert_allclose(cj_id, cj)
    np.testing.assert_allclose(ck_id, ck)
    assert float(row[3]) == pytest.approx(e, abs=6e-9)
    assert float(row[4]) == pytest.approx(result[0], abs=6e-9)
    assert float(row[6]) == pytest.approx(np.linalg.norm(g), rel=0.05)
    assert float(row[7]) == pytest.approx(np.linalg.norm(go), rel=0.05)


def test_geometry_gradient_receives_coefficients_in_final_subspace_order(h4, monkeypatch):
    mol, p, c, *_ = h4
    p.freeze_occ = True
    p.set_ncwo(1)
    n = np.array([0.9, 0.7, 0.3, 0.1])
    order = pynof.order_subspaces

    def reverse_pairs(c, n, elag, *args):
        return order(c, n, np.diag(np.arange(p.nbf)[::-1]), *args)

    def check_coefficients(wfn, mol, n, c, cj, ck, elag, p):
        expected_j, expected_k = pynof.PNOFi_selector(n, p)
        offdiag = ~np.eye(p.nbf5, dtype=bool)
        np.testing.assert_allclose(cj[offdiag], expected_j[offdiag])
        np.testing.assert_allclose(ck[offdiag], expected_k[offdiag])
        return np.zeros((4, 3))

    monkeypatch.setattr(pynof, "order_subspaces", reverse_pairs)
    monkeypatch.setattr(pynof, "compute_geom_gradients", check_coefficients)
    p.maxit = 0
    result = pynof.compute_energy(mol, p, C=c, n=n, gradients=True)
    np.testing.assert_allclose(result[2], n[[1, 0, 3, 2]])
