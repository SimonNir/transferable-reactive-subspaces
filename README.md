# Transferable reactive subspaces (TRS)

Code for *Transferable Reactive Subspaces: Transferability of Reactive Motions Enables High-Accuracy Transition States at Lower Cost* (S. Nirenberg, Y. Liu, B. Rubenstein).

Transition-state (TS) optimization is expensive when the target method has no
analytical gradient, as is the case for PNO-LCCSD(T) and for NEVPT2 in many
programs. Each numerical gradient then takes $2(3N - 6) + 1$ single-point
energies. In the paper, we show that different electronic structure methods
often agree on the main nuclear motions of a reaction, even when their pathways
differ. This package uses that agreement: it takes the motions from an
inexpensive surrogate pathway and differentiates the target-level energy only
along them.

![Workflow](docs/method_overview.png)

1. Align the frames of a surrogate IRC (or NEB path) and compute their principal
   components.
2. Keep the components whose amplitude is at least a fraction $\alpha$ of the largest,
   $\sigma_k/\sigma_1 \ge \alpha$. This sets the dimension $d$. In the code,
   $\alpha$ is the setting `alpha`. The surrogate Hessian is then used to rotate them
   into directions with well-defined curvatures.
3. Compute the target-level gradient by central differences along all $d$
   directions, which takes $2d + 1$ single points.
4. Pass this gradient to a TS optimizer and repeat until it converges.

The method is described in more detail in [docs/method.md](docs/method.md), and
the settings used for the calculations in the paper are listed in
[docs/protocol.md](docs/protocol.md).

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

Requires Python >= 3.10, NumPy < 2.4, SciPy, scikit-learn and geomeTRIC 1.1.1.
Single points come from PySCF (installed as an extra), ORCA or Molpro, run
locally or as SLURM job arrays.

## Try it on a laptop

```bash
python examples/laptop_formaldehyde/run.py --full
```

This runs the full workflow in about 2 minutes using only open-source software. It
computes a surrogate pathway with PySCF, builds the subspace, refines the TS with
CCSD(T) numerical gradients, and compares the result with a full-dimensional
optimization. The molecule is too small to show a real saving; see the
[example's README](examples/laptop_formaldehyde/README.md) for the results.

## The paper's calculations

| Example | System, surrogate | d | Optimizer | Target level |
|---|---|---|---|---|
| [`cyclobutene_b3lyp_d9`](examples/cyclobutene_b3lyp_d9) | cyclobutene ring opening, B3LYP IRC | 9 | Cartesian P-RFO | CCSD(T) (ORCA) |
| [`claisen_d14`](examples/claisen_d14) | Claisen rearrangement, B3LYP IRC | 14 | geomeTRIC | CCSD(T) (ORCA) |
| [`cope_d13`](examples/cope_d13) | Cope rearrangement, B3LYP IRC | 13 | geomeTRIC | PNO-LCCSD(T) (Molpro) |

Each folder contains the configuration of one run from the paper and its final
geometry. To repeat a run:

```bash
python -m trs.workflow examples/cope_d13/config.py      # needs Molpro and SLURM
```

If you do not have Molpro or a cluster, `pytest -m replay` repeats the
optimizations using the stored energies and gradients, and checks that the
geometries, steps, and Hessians match those of the original runs. The sources of
the stored data are listed in `tests/data/PROVENANCE.md`.

The inputs, logs, trajectories, and Hessians are in the data archive that
accompanies the paper ([10.5281/zenodo.25771041](https://doi.org/10.5281/zenodo.25771041)). To recompute the ESI table of energy differences, distance
metrics, and costs from it, run
`python analysis/table_internal_metrics.py <data folder>`.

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
trs-subspace-map examples/claisen_d14/config.py              # amplitude spectrum and d(alpha)
trs-plot-convergence path/to/run_directory
```

## Package layout

| Module | Content |
|---|---|
| `trs.subspace` | path PCA, $d(\alpha)$, $W$, curvatures; Hessian-mode control basis |
| `trs.fd` | finite-difference steps, stencils, and the screen and repair for PNO energy jumps |
| `trs.gradient`, `trs.execution` | subspace gradient; local or SLURM single points with warm starts and resume |
| `trs.backends` | PySCF, ORCA, Molpro |
| `trs.surrogate` | surrogate TS, Hessian and IRC with PySCF |
| `trs.optimizers` | Cartesian P-RFO/Bofill; geomeTRIC driver and protocol options |
| `trs.replay` | replay of stored runs |
| `trs.viz` | mode viewers, amplitude spectrum, convergence plots |

## How to cite

> S. Nirenberg, Y. Liu, B. Rubenstein, *Transferable Reactive Subspaces: Transferability of
> Reactive Motions Enables High-Accuracy Transition States at Lower Cost*,
> ChemRxiv (2026), [10.26434/chemrxiv.15015290/v1](https://doi.org/10.26434/chemrxiv.15015290/v1).

<!-- After publication: add the Chemical Science reference here (volume, pages, DOI). -->

Machine-readable form: [CITATION.cff](CITATION.cff). License: MIT.
