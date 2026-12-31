# Usage

## Install

    pip install -e ".[pyscf,viz,test]"   # pyscf and matplotlib are optional
    pytest                               # replays of reported runs; a few small PySCF calculations
    pytest -m "not integration"          # skip the 2-minute end-to-end example

For ORCA (5 or later) or Molpro (2024), put the program on `PATH` (or set the
backend's `binary`).

## 1. Surrogate data

Three files at the surrogate level:

| Key | File |
|---|---|
| `ts` | XYZ of the surrogate TS |
| `hessian` | Hessian at that geometry: ORCA `.hess`, or `.npy` in $\mathrm{Ha}/a_0^2$ |
| `path` | XYZ trajectory through the TS (IRC or converged NEB) |

The TS and the Hessian must be in the same orientation. Without another
program, `trs-surrogate` (module `trs.surrogate`) makes all three with PySCF
(HF or DFT) and geomeTRIC.

## 2. Build a subspace

```python
from trs.geometry import read_xyz
from trs.hessian import read_hessian_ang
from trs.subspace import build_subspace

_, path, _ = read_xyz("path.xyz")
_, ts, _ = read_xyz("ts.xyz")
S = build_subspace(path, ts[0], read_hessian_ang("hessian.npy"), alpha=1e-3)
print(S.d, S.curvatures[:3])     # dimension and surrogate curvatures (Ha/angstrom^2)
```

Linear molecules are not supported.

## 3. Optimize

A configuration file (see `examples/`) names the surrogate files, `alpha`, the
backend, how to execute and the optimizer:

```python
CONFIG = {
    "surrogate": {"path": "path.xyz", "ts": "ts.xyz", "hessian": "hessian.npy"},
    "alpha": 1e-3,                       # None: all 3N - 6 directions
    "backend": {"name": "pyscf", "method": "ccsd(t)", "basis": "cc-pvtz", "nthreads": 4},
    "execution": {"mode": "local", "warm_start": True, "max_workers": 4},
    "optimizer": "tric",                 # or "cartesian"
    "output_dir": "run",
}
```

    trs-run config.py

The run directory holds `iter_NNNN/sp_NNNN/` single points (stencil order
$+h_0, -h_0, +h_1, \ldots$, center), the target-energy trajectory and, for
geomeTRIC runs, `geometric_opt.log` and the Bofill Hessian after every
iteration. Interrupted runs resume from finished single points; a stored point
whose input geometry differs from the requested one stops the run.

With `"mode": "slurm"` each stencil is a job array; `"slurm"` holds the
resources (`trs.slurm.SlurmSettings`).

### PySCF as the target level

| `method` | Analytic gradient available elsewhere? | Use with TRS |
|---|---|---|
| `hf`, a DFT functional, `mp2`, `ccsd`, `casscf` | yes (PySCF and others) | testing only; an ordinary optimizer is cheaper |
| `ccsd(t)` | yes for canonical CCSD(T) (PySCF, CFOUR and others) | useful when gradients are too expensive in memory |
| `nevpt2` (needs `ncas`, `nelecas`) | unavailable in many implementations | a natural target when gradients are unavailable |

Local-correlation CCSD(T) (DLPNO in ORCA, PNO in Molpro) is the other natural
target. The paper uses PNO-LCCSD(T). For `casscf` and `nevpt2`, check that the active
space stays the same across the stencil (warm start helps); a change of active
space shows up as a discontinuous energy. PySCF's `ccsd(t)` and `mp2` freeze
the chemical core by default (`frozen_core`).

### Choosing `alpha` and the optimizer

Smaller `alpha` keeps more directions: more single points per gradient and a
smaller truncation error. Compare two thresholds before trusting a result.
`trs-subspace-map` shows $d(\alpha)$.

geomeTRIC's trust-restricted steps are not confined to the span of `W`. If the
truncation is severe, the gradient outside the span can make a geomeTRIC run
drift without converging (see the laptop example); use a smaller `alpha` or
the Cartesian optimizer, whose steps stay in the span.

## Plots and viewers

    trs-view-modes config.py --kind pc|trs|hessian     # 3D viewer in one HTML file
    trs-subspace-map config.py [--stiffness]           # amplitude spectrum, d(alpha)
    trs-plot-convergence run_directory

The viewer loads 3Dmol.js from a CDN when the page is opened.

## Replay a stored run

`trs.replay.replay_geometric` reruns geomeTRIC on a run's stored energies and
gradients and fails if it asks for a geometry the run never visited; see
`tests/test_tric_replay.py`.
