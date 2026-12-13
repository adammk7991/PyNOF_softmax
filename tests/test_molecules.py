"""FP64 regression tests with actual Psi4 integrals and PyNOF optimizers."""

from decimal import Decimal, localcontext

import numpy as np
import psi4
import pytest

import pynof


@pytest.fixture(autouse=True)
def psi4_session(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    psi4.set_options({"scf_type": "pk", "e_convergence": 1e-11, "d_convergence": 1e-11})
    yield
    psi4.core.clean()


def hydrogen(natoms, spacing, method):
    mol = pynof.molecule("0 1\n" + "".join(f"H 0 0 {i * spacing}\n" for i in range(natoms)))
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 7
    p.set_ncwo(1)
    p.orb_method = method
    p.maxit = 100
    return mol, p


def test_h2_matches_full_ci():
    mol, p = hydrogen(2, 0.74, "Rotations")
    energy, *_ = pynof.compute_energy(mol, p, printmode=False)
    assert p.converged
    assert energy == pytest.approx(psi4.energy("fci", molecule=mol), abs=1e-8)


@pytest.mark.parametrize("method", ["Rotations", "ADAM", "ID"])
def test_linear_h4_satisfies_both_gradient_limits_and_restarts(method):
    mol, p = hydrogen(4, 1.0, method)
    energy, c, n, f = pynof.compute_energy(mol, p, printmode=False)
    assert p.converged and p.scf_iterations > 1
    assert n.dtype == c.dtype == np.float64
    np.testing.assert_allclose(n[:2] + n[3:1:-1], 1.0, rtol=0, atol=1e-15)

    s, _, _, h, eri, b, _ = pynof.compute_integrals(p.wfn, mol, p)
    np.testing.assert_allclose(c.T @ s @ c, np.eye(4), atol=1e-10)
    x = np.log(n[2:]) - np.log(n[1::-1])
    mo = pynof.computeJKH_MO(c, h, eri, b, p)
    cj, ck = pynof.PNOFi_selector(n, p)
    orb = pynof.calcorbg(np.zeros(p.nvar), n, cj, ck, c, h, eri, b, p)
    occ = pynof.calcoccg(x, *mo, p)
    assert np.linalg.norm(orb) < p.tol_gorb
    assert np.linalg.norm(occ) < p.tol_gocc
    assert energy == pytest.approx(pynof.calcocce(x, *mo, p) + mol.nuclear_repulsion_energy(), abs=2e-12)

    c_saved, n_saved, f_saved = pynof.read_all(p.title)
    np.testing.assert_array_equal(c_saved, c)
    np.testing.assert_array_equal(n_saved, n)
    np.testing.assert_array_equal(f_saved, f)
    restart, *_ = pynof.compute_energy(mol, p, c_saved, n_saved, f_saved, printmode=False)
    assert p.converged
    assert restart <= energy + 1e-9


def test_real_h4_one_iteration_is_insufficient():
    mol, p = hydrogen(4, 1.0, "Rotations")
    p.maxit = 1
    with pytest.warns(RuntimeWarning, match="maxit=1"):
        pynof.compute_energy(mol, p, printmode=False)
    assert not p.converged


def test_no_rotation_or_occupation_variables():
    mol = pynof.molecule("0 1\nHe 0 0 0\n")
    p = pynof.param(mol, "sto-3g")
    p.orb_method = "Rotations"
    p.ipnof = 7
    energy, _, n, _ = pynof.compute_energy(mol, p, guess="Core", printmode=False)
    assert p.nvar == p.nv == 0
    assert p.converged and np.isfinite(energy)
    np.testing.assert_array_equal(n, [1.0])


def h4_energy_decimal(x, j, k, h):
    """Independent PNOF7 expression for (0,3) and (1,2), with ista=0."""
    a, b = [1 / (1 + t.exp()) for t in x]
    n = [b, a, 1 - a, 1 - b]
    phi03 = (n[0] * n[3]).sqrt()
    phi12 = (n[1] * n[2]).sqrt()
    e = sum(n[i] * (2 * h[i] + j[i, i]) for i in range(4))
    e -= 2 * (phi03 * k[0, 3] + phi12 * k[1, 2])
    for i in (0, 3):
        for q in (1, 2):
            e += 2 * ((2 * j[i, q] - k[i, q]) * n[i] * n[q] - k[i, q] * phi03 * phi12)
    return e


def test_h4_gradient_at_both_softmax_extremes_against_100_digit_energy():
    mol, p = hydrogen(4, 1.0, "Rotations")
    _, wfn = psi4.energy("hf", return_wfn=True, molecule=mol)
    _, _, _, h, eri, b, _ = pynof.compute_integrals(p.wfn, mol, p)
    mo = pynof.computeJKH_MO(wfn.Ca().np, h, eri, b, p)
    decimal_mo = [np.vectorize(Decimal.from_float, otypes=[object])(v) for v in mo]

    with localcontext() as ctx:
        ctx.prec = 100
        step = Decimal("1e-30")
        for value in (-60, -40, -37, -20, 0, 20, 37, 40, 60):
            x = np.array([-3.0, float(value)])
            t = Decimal(value)
            ep = h4_energy_decimal([Decimal(-3), t + step], *decimal_mo)
            em = h4_energy_decimal([Decimal(-3), t - step], *decimal_mo)
            expected = float((ep - em) / (2 * step))
            reference = float(h4_energy_decimal([Decimal(-3), t], *decimal_mo))
            assert pynof.calcocce(x, *mo, p) == pytest.approx(reference, abs=5e-15)
            gradient = pynof.calcoccg(x, *mo, p)[1]
            assert gradient == pytest.approx(expected, rel=1e-13, abs=0)
