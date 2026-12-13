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
    with pytest.warns(RuntimeWarning, match="maxit=2"):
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
    with pytest.warns(RuntimeWarning, match="maxit=0"):
        result = pynof.compute_energy(mol, p, C=c, n=n, gradients=True)
    np.testing.assert_allclose(result[2], n[[1, 0, 3, 2]])


def fixed_steps(monkeypatch, gorb=0.0, gocc=0.0, outer_change=0.0, occ_change=0.0):
    """Hold the state fixed while controlling each outer stopping condition."""
    initial_step = True

    def optimize(fun, x, args, **kwargs):
        nonlocal initial_step
        e = fun(x, *args) + (outer_change if initial_step else 0.0)
        initial_step = False
        return SimpleNamespace(x=x, fun=e, nit=0, success=True)

    def orbital_step(c, n, h, eri, b, cj, ck, iteration, limit, f, p, printmode):
        e, *_ = pynof.ENERGY1r(c, n, h, eri, b, cj, ck, p)
        return e + occ_change, c, 0, True, limit, f

    monkeypatch.setattr(pynof.minimization, "minimize", optimize)
    monkeypatch.setattr(pynof, "orboptr", orbital_step)
    monkeypatch.setattr(pynof, "calcorbg", lambda y, *args: np.full_like(y, gorb))
    monkeypatch.setattr(pynof, "calcoccg", lambda x, *args: np.full_like(x, gocc))


@pytest.mark.parametrize("failed", ["gorb", "gocc", "outer_change", "occ_change"])
def test_inner_success_cannot_mask_a_failed_scf_condition(h4, monkeypatch, failed):
    mol, p, c, *_ = h4
    limits = dict(gorb=1e-4, gocc=1e-4, outer_change=2 * p.threshe, occ_change=2 * p.threshen)
    fixed_steps(monkeypatch, **{failed: limits[failed]})
    p.maxit = 1
    with pytest.warns(RuntimeWarning, match="maxit=1"):
        result = pynof.compute_energy(mol, p, C=c, printmode=False)
    assert not p.converged
    assert p.scf_iterations == 1
    assert len(result) == 4 and np.isfinite(result[0])


def test_unconverged_state_is_labelled_in_output(h4, monkeypatch, capsys):
    mol, p, c, *_ = h4
    fixed_steps(monkeypatch, gorb=0.05)
    with pytest.warns(RuntimeWarning, match="maxit=2"):
        pynof.compute_energy(mol, p, C=c)
    output = capsys.readouterr().out
    assert "not converged" in output.lower()
    assert "Final NOF Total Energy" not in output
    assert p.scf_iterations == 2


def test_configurable_gradient_thresholds_and_quiet_mode(h4, monkeypatch, capsys):
    mol, p, c, *_ = h4
    fixed_steps(monkeypatch, gorb=1e-4, gocc=1e-4)
    p.tol_gorb = p.tol_gocc = 1e-3
    pynof.compute_energy(mol, p, C=c, printmode=False)
    assert p.converged and p.scf_iterations == 1
    assert not capsys.readouterr().out


def test_frozen_occupations_do_not_prevent_orbital_convergence(h4, monkeypatch):
    mol, p, c, *_ = h4
    fixed_steps(monkeypatch, gocc=0.2)
    p.freeze_occ = True
    result = pynof.compute_energy(mol, p, C=c, printmode=False)
    assert p.converged and p.scf_iterations == 1
    np.testing.assert_allclose(result[2][:2], 0.999)


def test_perturbation_on_last_step_returns_the_saved_stationary_state(h4, monkeypatch):
    mol, p, c, *_ = h4
    p.maxit = 1
    fixed_steps(monkeypatch)
    monkeypatch.setattr(pynof, "perturb_solution", lambda c, x, *args: (c, x + 3))
    with pytest.warns(RuntimeWarning, match="maxit=1"):
        result = pynof.compute_energy(mol, p, C=c, perturb=True, printmode=False)
    np.testing.assert_allclose(result[2][:2], 0.999)


def test_id_must_continue_when_lagrange_difference_masks_a_large_gradient(h4, monkeypatch):
    _, p, c, h, eri, b = h4
    elag = np.diag(-np.arange(p.nbf, dtype=float))
    elag[0, 1] = 1e-4
    monkeypatch.setattr(pynof, "ENERGY1r", lambda *args: (-4.0, elag, 1e-4, 1e-4))
    result = pynof.orboptr(c, None, h, eri, b, None, None, 0, 0, None, p, False)
    assert result[-1] is not None


@pytest.mark.parametrize("old_method", ["ADAM", "Rotations"])
def test_restart_files_without_an_id_guess(tmp_path, old_method):
    title = str(tmp_path / "legacy")
    np.save(title + "_C.npy", np.eye(2))
    np.save(title + "_n.npy", np.array([0.8, 0.2]))
    if old_method == "ADAM":
        # Historical ADAM files stored None as a pickled object array.
        np.save(title + "_fmiug0.npy", None)
    c, n, guess = pynof.read_all(title)
    np.testing.assert_array_equal(c, np.eye(2))
    np.testing.assert_array_equal(n, [0.8, 0.2])
    assert guess is None


def test_malformed_id_guess_is_not_silently_ignored(tmp_path):
    path = tmp_path / "broken_fmiug0.npy"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        pynof.read_fmiug0(str(tmp_path / "broken"))


def test_reused_coefficients_keep_both_frozen_orbital_contributions(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    mol = pynof.molecule("0 1\n" + "".join(f"H 0 0 {i}\n" for i in range(6)))
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 7
    p.orb_method = "ID"
    p.freeze_occ = True
    p.no1 = 2
    p.ndoc = p.ndns = 1
    p.set_ncwo(1)
    s, _, _, h, eri, b, _ = pynof.compute_integrals(p.wfn, mol, p)
    c = np.linalg.inv(np.linalg.cholesky(s).T)
    x = pynof.compute_gammas_softmax(p.ndoc, p.ncwo)
    expected, _, _, _, n, cj, ck = pynof.occoptr(x, c, h, eri, b, p)
    for _ in range(2):
        # ID uses the core diagonal, even after other energy/gradient paths.
        e, *_ = pynof.ENERGY1r(c, n, h, eri, b, cj, ck, p)
        assert e == pytest.approx(expected, abs=2e-12)
        mo = pynof.computeJKH_MO(c, h, eri, b, p)
        pynof.calce(n, cj, ck, *mo, p)
        pynof.calcorbg(np.zeros(p.nvar), n, cj, ck, c, h, eri, b, p)


def test_missing_spin_gradient_cannot_report_false_convergence(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    mol = pynof.molecule("0 2\nH 0 0 0\nH 0 0 1\nH 0 0 2\n")
    p = pynof.param(mol, "sto-3g")
    p.ipnof = 7
    p.MSpin = 1
    p.orb_method = "ID"
    p.freeze_occ = True
    p.maxit = 1
    s, *_ = pynof.compute_integrals(p.wfn, mol, p)
    c = np.linalg.inv(np.linalg.cholesky(s).T)
    with pytest.raises(NotImplementedError, match="MSpin"):
        pynof.compute_energy(mol, p, C=c, printmode=False)
    assert not p.converged and p.scf_iterations == 0
    assert not (tmp_path / "pynof_C.npy").exists()
