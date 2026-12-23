# Transferable reactive subspaces (TRS)

Code for *Transferable Reactive Subspaces: Uncovering and Harnessing Shared
Nuclear Motion in Chemical Reactions* (S. Nirenberg, Y. Liu, B. Rubenstein).

Methods such as PNO-LCCSD(T) or NEVPT2 often have no analytical gradient, so a
transition-state (TS) optimization at that level differentiates the energy by
finite differences, at a cost of 2(3N − 6) + 1 single points per gradient. The
nuclear motions a reaction explores are largely shared between levels of
theory. TRS takes them from a cheap surrogate pathway and differentiates the
target-level energy only along those motions.

![Workflow](docs/method_overview.png)

1. Align a surrogate IRC (or NEB) and compute its principal components.
2. Keep the `d` components with amplitude ratio `σ_k/σ_0 ≥ α`; `α` alone sets
   `d`. Rotate them into the eigenbasis of the surrogate Hessian restricted to
   the retained space.
3. Differentiate the target energy by central differences along **every**
   retained direction (`2d + 1` single points per gradient).
4. Give the projected gradient to a TS optimizer.

Details: [docs/method.md](docs/method.md). Options and how the reported runs
were set: [docs/protocol.md](docs/protocol.md).

## Installation

```bash
git clone https://github.com/SimonNir/transferable-reactive-subspaces
cd transferable-reactive-subspaces
pip install -e ".[pyscf,viz,test]"
pytest
```

To use the package without the examples and tests:

```bash
pip install "trs[pyscf,viz] @ git+https://github.com/SimonNir/transferable-reactive-subspaces"
```

The package is imported as `trs`. It is not on PyPI; `pip install trs` installs
an unrelated package.

Requires Python ≥ 3.10, NumPy < 2.4, SciPy, scikit-learn and geomeTRIC 1.1.1.
Single points come from PySCF (installed as an extra), ORCA or Molpro, run
locally or as SLURM job arrays.

## Try it on a laptop

```bash
python examples/laptop_formaldehyde/run.py --full
```

runs the whole pipeline with open-source software in about 2 minutes: a PySCF
surrogate, the subspace, a CCSD(T) TS refinement with numerical gradients and
the full-space reference. See
[examples/laptop_formaldehyde](examples/laptop_formaldehyde/README.md) for what
it shows and what it does not.

## The paper's calculations

| Example | System, surrogate | d | Optimizer | Target level |
|---|---|---|---|---|
| [`cyclobutene_b3lyp_d9`](examples/cyclobutene_b3lyp_d9) | cyclobutene ring opening, B3LYP IRC | 9 | Cartesian P-RFO | CCSD(T) (ORCA) |
| [`claisen_d14`](examples/claisen_d14) | Claisen rearrangement, B3LYP IRC | 14 | geomeTRIC | CCSD(T) (ORCA) |
| [`cope_d13`](examples/cope_d13) | Cope rearrangement, B3LYP IRC | 13 | geomeTRIC | PNO-LCCSD(T) (Molpro) |

Each holds the configuration of one reported run, with its settings written
out, and the endpoint geometry it produced:

```bash
python -m trs.workflow examples/cope_d13/config.py      # needs Molpro and SLURM
```

Without them, `pytest -m replay` reruns the optimizers on stored energies and
gradients of the reported runs and checks the visited geometries, step
decisions and Hessians (`tests/data/PROVENANCE.md` lists their origin). The
data archive that accompanies the paper holds the inputs, logs, trajectories
and Hessians of every run; `python analysis/table_internal_metrics.py <data folder>`
recomputes the ESI table of TS energy differences, distance metrics and costs
from it.

## Use it on your reaction

You need a surrogate TS, a Hessian at it and a path through it (IRC or NEB),
from any program, or from the built-in PySCF driver:

```bash
trs-surrogate ts_guess.xyz --method b3lyp --basis def2-svp --out surrogate
```

Then write a `config.py` like the examples and run `trs-run config.py`; see
[docs/usage.md](docs/usage.md). Plots and 3D mode viewers:

```bash
trs-view-modes examples/claisen_d14/config.py --kind trs     # HTML, arrow keys step through modes
trs-subspace-map examples/claisen_d14/config.py              # amplitude spectrum and d(α)
trs-plot-convergence path/to/run_directory
```

## Package layout

| Module | Content |
|---|---|
| `trs.subspace` | path PCA, `d(α)`, `W`, curvatures; Hessian-mode control basis |
| `trs.fd` | finite-difference steps, stencils and the PNO-branch screen |
| `trs.gradient`, `trs.execution` | subspace gradient; local or SLURM single points with warm starts and resume |
| `trs.backends` | PySCF, ORCA, Molpro |
| `trs.surrogate` | surrogate TS, Hessian and IRC with PySCF |
| `trs.optimizers` | Cartesian P-RFO/Bofill; geomeTRIC driver and protocol options |
| `trs.replay` | replay of stored runs |
| `trs.viz` | mode viewers, amplitude spectrum, convergence plots |

## How to cite

> S. Nirenberg, Y. Liu, B. Rubenstein, *Transferable Reactive Subspaces:
> Uncovering and Harnessing Shared Nuclear Motion in Chemical Reactions*,
> arXiv:XXXX.XXXXX (2026).

<!-- After publication: add the Chemical Science reference here (volume, pages, DOI). -->

Machine-readable form: [CITATION.cff](CITATION.cff). License: MIT.
