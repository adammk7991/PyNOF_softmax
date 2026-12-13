import pynof
import numpy as np


def read_C(title="pynof"):
    C = np.load(title + "_C.npy")

    return C


def read_n(title="pynof"):
    n = np.load(title + "_n.npy")

    return n


def read_fmiug0(title="pynof"):
    path = title + "_fmiug0.npy"
    try:
        guess = np.load(path, allow_pickle=False)
    except ValueError:
        # Historical ADAM files saved None as a scalar object array.
        # Recognize its header without deserializing the object.
        with open(path, "rb") as stream:
            if np.lib.format.read_magic(stream) == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                if shape == () and dtype.hasobject:
                    return None
        raise
    return guess if guess.size else None


def read_all(title="pynof"):
    C = read_C(title)
    n = read_n(title)
    try:
        fmiug0 = read_fmiug0(title)
    except FileNotFoundError:
        # Older Rotations runs wrote only the orbitals and occupations.
        fmiug0 = None

    return C, n, fmiug0


def order_subspaces(old_C, old_n, elag, H, I, b_mnl, p):
    """Order subspaces according to the diagonal lagrange
    multipliers of the strong occupations"""

    C = np.zeros((p.nbf, p.nbf))
    n = np.zeros((p.nbf5))

    # Sort no1 orbitals
    elag_diag = np.diag(elag)[0 : p.no1]
    sort_idx = elag_diag.argsort()
    for i in range(p.no1):
        i_old = sort_idx[i]
        C[0 : p.nbf, i] = old_C[0 : p.nbf, i_old]
        n[i] = old_n[i_old]

    # Sort ndoc subspaces
    elag_diag = np.diag(elag)[p.no1 : p.nbeta]
    sort_idx = elag_diag.argsort()
    for i in range(p.ndoc):
        i_old = sort_idx[i]
        ll = p.no1 + p.ndns + (p.ndoc - i - 1)
        ul = ll + p.ndoc * p.ncwo

        ll_old = p.no1 + p.ndns + (p.ndoc - i_old - 1)
        ul_old = ll_old + p.ndoc * p.ncwo

        C[0 : p.nbf, p.no1 + i] = old_C[0 : p.nbf, p.no1 + i_old]
        C[0 : p.nbf, ll:ul:p.ndoc] = old_C[0 : p.nbf, ll_old:ul_old:p.ndoc]
        n[p.no1 + i] = old_n[p.no1 + i_old]
        n[ll:ul:p.ndoc] = old_n[ll_old:ul_old:p.ndoc]

    # Sort nsoc orbitals
    elag_diag = np.diag(elag)[p.no1 + p.ndoc : p.no1 + p.ndns]
    sort_idx = elag_diag.argsort()
    for i in range(p.nsoc):
        i_old = sort_idx[i]
        C[0 : p.nbf, p.no1 + p.ndoc + i] = old_C[0 : p.nbf, p.no1 + p.ndoc + i_old]
        n[p.no1 + p.ndoc + i] = old_n[p.no1 + p.ndoc + i_old]

    C[0 : p.nbf, p.nbf5 : p.nbf] = old_C[0 : p.nbf, p.nbf5 : p.nbf]

    cj12, ck12 = pynof.PNOFi_selector(n, p)
    Etmp, elag, sumdiff, maxdiff = pynof.ENERGY1r(C, n, H, I, b_mnl, cj12, ck12, p)

    return C, n, elag


def order_occupations_softmax(old_C, old_gamma, H, I, b_mnl, p):
    """Order the occupation numbers inside each subspace to ensure that the
    strongly occupied orbitals have the largest occupations"""

    C = old_C.copy()
    gamma = np.zeros((p.nv))

    # Sort ndoc subspaces
    C_tmp = np.zeros((p.nbf, 1 + p.ncwo))
    for i in range(p.ndoc):
        old_ll = p.no1 + p.ndns + (p.ndoc - i - 1)
        old_ul = old_ll + p.ndoc * (p.ncwo)

        C_tmp[:, 0] = old_C[:, p.no1 + i]
        C_tmp[:, 1:] = old_C[:, old_ll:old_ul:p.ndoc]

        old_ll_x = old_ll - p.ndns - p.no1
        old_ul_x = old_ll_x + p.ndoc * (p.ncwo)

        gamma_tmp = np.concatenate(([0], old_gamma[old_ll_x:old_ul_x:p.ndoc]))
        # Keep ties in their original order across successive SCF steps.
        sort_idx = np.argsort(-gamma_tmp, kind="stable")

        gamma_tmp = gamma_tmp[sort_idx] - max(gamma_tmp)
        C_tmp = C_tmp[:, sort_idx]

        gamma[old_ll_x:old_ul_x:p.ndoc] = gamma_tmp[1:]
        C[:, p.no1 + i] = C_tmp[:, 0]
        C[:, old_ll:old_ul:p.ndoc] = C_tmp[:, 1:]

    return C, gamma
