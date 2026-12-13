# Reproducing the PNOF7 checks

Use a Python environment with Psi4, NumPy, SciPy, Numba and pytest. Run the
following from the repository root. The temporary working directory keeps
Psi4's timer and scratch files separate from the source tree.

```sh
repo="$(git rev-parse --show-toplevel)"
scratch="$(mktemp -d)"
cd "$scratch"
export PYTHONPATH="$repo/src"
export PYTHONDONTWRITEBYTECODE=1
export PSI_SCRATCH="$scratch"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=2
NUMBA_CACHE_DIR="$scratch/jit" python -m pytest -p no:cacheprovider -q "$repo/tests"
NUMBA_BOUNDSCHECK=1 NUMBA_CACHE_DIR="$scratch/checked" python -m pytest -p no:cacheprovider -q "$repo/tests"
NUMBA_DISABLE_JIT=1 python -m pytest -p no:cacheprovider -q "$repo/tests"
```

## What each file checks

* `test_occupations.py` covers initialization, restart, frozen and singly
  occupied rows, independent pair normalization and the softmax Jacobian.
* `test_pnof7.py` isolates intra- and interpair exchange, compares gradients
  with analytic values and central differences, and checks the 2-RDM.
* `test_scf.py` forces orbital swaps, unsuccessful outer steps despite
  successful subproblems, and constrained or perturbed solutions.
* `test_molecules.py` uses real integrals. It compares H₂ at 0.74 Å with
  full CI and runs linear H₄ at 1.0 Å spacing in STO-3G with `ncwo=1`.
  The H₄ reference test holds the RHF orbitals and one logit fixed. It
  differentiates an independent energy expression with 100 decimal digits
  and a step of `1e-30`. The input integrals are the same FP64 values for
  both evaluations.

For a two-orbital pair with logits `[0, x]` and occupations `[a, b]`,
`db/dx = a*b` and `da/dx = -a*b`. The small partner remains useful even
when the large occupation rounds to one. The tests cover nonzero partners
at `|x|=710`. At `|x|=1000` the small FP64 occupation underflows to zero,
so only finite limiting values are expected.

## Interpreting SCF output

After `compute_energy`, check `p.converged` and `p.scf_iterations`. The
energy and both gradient norms use the same orbitals and occupations after
sorting. The outer SCF step must satisfy all applicable conditions.

| Quantity | Parameter | Default |
| --- | --- | --- |
| Orbital gradient 2-norm | `p.tol_gorb` | `1e-5` |
| Occupation gradient 2-norm | `p.tol_gocc` | `1e-5` |
| Absolute change over the full step | `p.threshe` | `1e-4` Eh |
| Absolute change from the orbital step through occupation sorting | `p.threshen` | `1e-10` Eh |

The occupation checks are skipped when the occupations are frozen or
there are no occupation variables. Optional perturbations use
`p.perturb_gorb` and `p.perturb_gocc` (formerly `p.tol_gorb` and
`p.tol_gocc`), with the same amplitudes of `1e-3` and `1e-2`.

An exhausted iteration limit emits a `RuntimeWarning` even in quiet mode.
The return tuple stays available for diagnostics or a restart. Convergence
only establishes stationarity within these tolerances. Different orbital
optimizers can reach different stationary points, including saddles.

The orbital gradient implementation currently supports the default
`p.MSpin = 0`. With an explicit nonzero `MSpin`, `compute_energy` raises
`NotImplementedError` before starting SCF. The missing spin-specific
orbital multipliers would otherwise give a spurious zero gradient.
This check concerns the `MSpin` setting, which is distinct from the
multiplicity supplied in the molecular geometry.
