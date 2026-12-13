import numpy as np
from scipy.linalg import eigh
from time import time
import pynof
import psi4


def _occupation_state(gamma, p):
    """Rebuild occupations and coefficients in the current orbital order."""
    n, _ = pynof.ocupacion(gamma, p.no1, p.ndoc, p.nalpha, p.nv, p.nbf5, p.ndns, p.ncwo, p.HighSpin, p.occ_method)
    cj12, ck12 = pynof.PNOFi_selector(n, p)
    return n, cj12, ck12


def compute_energy(
    mol,
    p=None,
    C=None,
    n=None,
    fmiug0=None,
    guess="HF",
    nofmp2=False,
    mbpt=False,
    gradients=False,
    printmode=True,
    ekt=False,
    mulliken_pop=False,
    lowdin_pop=False,
    m_diagnostic=False,
    perturb=False,
    erpa=False,
    iter_erpa=0,
):
    """Compute Natural Orbital Functional single point energy"""

    t1 = time()

    wfn = p.wfn
    S, T, V, H, I, b_mnl, Dipole = pynof.compute_integrals(wfn, mol, p)

    if printmode:
        print("Number of basis functions                   (NBF)    =", p.nbf)
        if p.RI:
            print("Number of auxiliary basis functions         (NBFAUX) =", p.nbfaux)
        print("Inactive Doubly occupied orbitals up to     (NO1)    =", p.no1)
        print("No. considered Strongly Doubly occupied MOs (NDOC)   =", p.ndoc)
        print("No. considered Strongly Singly occupied MOs (NSOC)   =", p.nsoc)
        print("No. of Weakly occ. per St. Doubly occ.  MOs (NCWO)   =", p.ncwo)
        print("Dimension of the Nat. Orb. subspace         (NBF5)   =", p.nbf5)
        print("No. of electrons                                     =", p.ne)
        print("Multiplicity                                         =", p.mul)
        print("")

    # Nuclear Energy
    E_nuc = mol.nuclear_repulsion_energy()

    # Selection of reference
    if p.mul > 1:
        psi4.set_options({"reference": "rohf"})

    # Guess de MO (C)
    if C is None:
        if guess == "Core" or guess == None:
            Eguess, C = eigh(H, S)  # (HC = SCe)
        elif guess == "HFIDr":
            Eguess, Cguess = eigh(H, S)
            EHF, C, fmiug0guess = pynof.hfidr(Cguess, H, I, b_mnl, E_nuc, p, printmode)
        else:
            EHF, wfn_HF = psi4.energy(guess, return_wfn=True)
            EHF = EHF - E_nuc
            C = wfn_HF.Ca().np
    else:
        guess = None
    C = pynof.check_ortho(C, S, p)

    # Guess Occupation Numbers (n)
    if n is None:
        if p.occ_method == "Trigonometric":
            gamma = pynof.compute_gammas_trigonometric(p.ndoc, p.ncwo)
        if p.occ_method == "Softmax":
             #p.nv = p.nbf5 - p.no1 - p.nsoc
            gamma = pynof.compute_gammas_softmax(p.ndoc, p.ncwo)
        if p.occ_method == "EBI":
            p.nbf5 = p.nbf
            p.nvar = int(p.nbf * (p.nbf - 1) / 2)
            p.nv = p.nbf
            gamma = pynof.compute_gammas_ebi(p.ndoc, p.nbf)
    else:
        if p.occ_method == "Trigonometric":
            gamma = pynof.n_to_gammas_trigonometric(n, p.no1, p.ndoc, p.ndns, p.ncwo)
        if p.occ_method == "Softmax":
            gamma = pynof.n_to_gammas_softmax(n, p.no1, p.ndoc, p.ndns, p.ncwo)
        if p.occ_method == "EBI":
            p.nbf5 = p.nbf
            p.nvar = int(p.nbf * (p.nbf - 1) / 2)
            p.nv = p.nbf
            gamma = pynof.n_to_gammas_ebi(n)

    E_old, _, _, gamma, n, cj12, ck12 = pynof.occoptr(gamma, C, H, I, b_mnl, p)

    itlim = 0
    Estored, Cstored, gammastored = 0, 0, 0

    if printmode:
        print("")
        print("PNOF{} Calculation ({}/{} Optimization)".format(p.ipnof, p.orb_method, p.occ_method))
        print("==================")
        print("")
        print(
            "{:^7} {:^7}  {:^7}  {:^14} {:^14} {:^14}   {:^6}   {:^6} {:^6} {:^6}".format(
                "Nitext", "Nit_orb", "Nit_occ", "Eelec", "Etot", "Ediff", "Grad_orb", "Grad_occ", "Conv Orb", "Conv Occ"
            )
        )
    for i_ext in range(p.maxit):
        if p.orb_method == "ID":
            E_orb, C, nit_orb, success_orb, itlim, fmiug0 = pynof.orboptr(
                C, n, H, I, b_mnl, cj12, ck12, i_ext, itlim, fmiug0, p, printmode
            )
        if p.orb_method == "Rotations":
            E_orb, C, nit_orb, success_orb = pynof.orbopt_rotations(gamma, C, H, I, b_mnl, p)
        if p.orb_method == "ADAM":
            E_orb, C, nit_orb, success_orb = pynof.orbopt_adam(gamma, C, H, I, b_mnl, p)

        _, nit_occ, success_occ, gamma, n, cj12, ck12 = pynof.occoptr(gamma, C, H, I, b_mnl, p)
        if p.occ_method == "Softmax":
            C, sorted_gamma = pynof.order_occupations_softmax(C, gamma, H, I, b_mnl, p)
            if not np.array_equal(sorted_gamma, gamma):
                gamma = sorted_gamma
                n, cj12, ck12 = _occupation_state(gamma, p)

        # A new strong orbital can also change intrapair exchange signs.
        # Evaluate both gradients and the energy on the same ordered state.
        J_MO, K_MO, H_core = pynof.computeJKH_MO(C, H, I, b_mnl, p)
        E = pynof.calce(n, cj12, ck12, J_MO, K_MO, H_core, p)
        E_diff = E - E_old
        E_old = E

        y = np.zeros((p.nvar))
        grad_orb = pynof.calcorbg(y, n, cj12, ck12, C, H, I, b_mnl, p)
        grad_occ = pynof.calcoccg(gamma, J_MO, K_MO, H_core, p)
        print(
            "{:6d} {:6d} {:6d}   {:14.8f} {:14.8f} {:15.8f}      {:3.1e}    {:3.1e}   {}   {}".format(
                i_ext,
                nit_orb,
                nit_occ,
                E,
                E + E_nuc,
                E_diff,
                np.linalg.norm(grad_orb),
                np.linalg.norm(grad_occ),
                success_orb,
                success_occ,
            )
        )

        if (success_orb or np.linalg.norm(grad_orb) < 1e-3) and (success_occ or np.linalg.norm(grad_occ) < 1e-3):

            if perturb and E - Estored < -1e-4:
                print("Increasing Gradient")
                Estored, Cstored, gammastored = E, C.copy(), gamma.copy()
                C, gamma = pynof.perturb_solution(C, gamma, grad_orb, grad_occ, p)
                n, cj12, ck12 = _occupation_state(gamma, p)
            else:
                print("Solution does not improve anymore")
                if Estored < E:
                    E, C, gamma = Estored, Cstored, gammastored
                break

    if p.orb_method == "ID":
        np.save(p.title + "_fmiug0.npy", fmiug0)
    if p.orb_method == "ADAM":
        np.save(p.title + "_fmiug0.npy", fmiug0)

    n, cj12, ck12 = _occupation_state(gamma, p)
    E, elag, sumdiff, maxdiff = pynof.ENERGY1r(C, n, H, I, b_mnl, cj12, ck12, p)
    print("\nLagrage sumdiff {:3.1e} maxfdiff {:3.1e}".format(sumdiff, maxdiff))

    if p.ipnof > 4:
        C, n, elag = pynof.order_subspaces(C, n, elag, H, I, b_mnl, p)
        cj12, ck12 = pynof.PNOFi_selector(n, p)

    np.save(p.title + "_C.npy", C)
    np.save(p.title + "_n.npy", n)

    if printmode:
        print("")
        print("RESULTS OF THE OCCUPATION OPTIMIZATION")
        print("========================================")

        e_val = elag[np.diag_indices(p.nbf5)]
        print(" {:^3}    {:^9}   {:>12}".format("Idx", "n", "E (Hartree)"))
        for i in range(p.nbeta):
            print(" {:3d}    {:9.7f}  {:12.8f}".format(i + 1, 2 * n[i], e_val[i]))
        for i in range(p.nbeta, p.nalpha):
            if not p.HighSpin:
                print(" {:3d}    {:9.7f}  {:12.8f}".format(i + 1, 2 * n[i], e_val[i]))
            else:
                print(" {:3d}    {:9.7f}  {:12.8f}".format(i + 1, n[i], e_val[i]))
        for i in range(p.nalpha, p.nbf5):
            print(" {:3d}    {:9.7f}  {:12.8f}".format(i + 1, 2 * n[i], e_val[i]))

        print("")

        print("----------------")
        print(" Final Energies ")
        print("----------------")

        if guess == "HF" or guess == "HFIDr":
            print("       HF Total Energy = {:15.7f}".format(E_nuc + EHF))
        print("Final NOF Total Energy = {:15.7f}".format(E_nuc + E))
        if guess == "HF" or guess == "HFIDr":
            print("    Correlation Energy = {:15.7f}".format(E - EHF))
        print("")
        print("")

    E_t = E_nuc + E

    pynof.fchk(p.title, wfn, mol, "Energy", E_t, elag, n, C, p)

    t2 = time()
    print("Elapsed Time: {:10.2f} (Seconds)".format(t2 - t1))

    if nofmp2:
        pynof.nofmp2(n, C, H, I, b_mnl, E_nuc, p)

    if mbpt:
        pynof.mbpt(n, C, H, I, b_mnl, Dipole, E_nuc, E, p)

    if ekt:
        pynof.ext_koopmans(p, elag, n)

    if mulliken_pop:
        pynof.mulliken_pop(p, wfn, n, C, S)

    if lowdin_pop:
        pynof.lowdin_pop(p, wfn, n, C, S)

    if m_diagnostic:
        pynof.M_diagnostic(p, n)

    if erpa:
        pynof.ERPA(wfn, mol, n, C, H, I, b_mnl, cj12, ck12, elag, p)

    if iter_erpa > 0:
        pynof.iterative_ERPA0(wfn, mol, n, C, H, I, b_mnl, cj12, ck12, elag, iter_erpa, p)

    if gradients:
        grad = pynof.compute_geom_gradients(wfn, mol, n, C, cj12, ck12, elag, p)
        return E_t, C, n, fmiug0, grad.flatten()
    else:
        return E_t, C, n, fmiug0
