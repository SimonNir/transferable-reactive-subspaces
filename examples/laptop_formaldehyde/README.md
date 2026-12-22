# Laptop example: H₂CO → HCOH with PySCF

The whole pipeline with open-source software only: an HF/3-21G surrogate (TS,
Hessian, IRC, made by `trs.surrogate`), the path subspace, and a CCSD(T)/cc-pVDZ
TS refinement with numerical gradients.

```bash
pip install -e ".[pyscf]"
python examples/laptop_formaldehyde/run.py --full
```

About 2 minutes on 8 cores (the surrogate takes 10 s).

## Results

| Subspace | Optimizer | Converged | Gradients × energies | Energy above full space (kcal/mol) | RMSD to full space (Å) |
|---|---|---|---|---|---|
| all 6 directions (reference) | geomeTRIC | yes | 6 × 13 | — | — |
| α = 10⁻³, d = 5 (this example) | geomeTRIC | yes | 6 × 11 | < 0.0001 | 0.00004 |
| α = 10⁻², d = 3 | Cartesian P-RFO | yes | 5 × 7 | 0.44 | 0.018 |
| α = 10⁻², d = 3 | geomeTRIC | no (25 steps) | — | — | — |

The surrogate TS itself is 0.021 Å from the full-space CCSD(T) TS.

## What it shows, and what it does not

It shows the mechanics: how the three surrogate files are made, how d follows
from α, and how the target level is only ever asked for energies.

It does not show the method's savings. The molecule has six internal degrees of
freedom; d = 5 keeps all in-plane ones (the reaction is planar, so the sixth,
out-of-plane, gradient is zero by symmetry) and saves little. Savings come from
larger molecules, where d stays far below 3N − 6 (see the paper).

It also shows a limit. When the truncation is severe (d = 3 here), geomeTRIC's
trust-restricted steps in internal coordinates still move partly outside the
subspace, where the gradient is not measured, and the run can drift without
converging. The Cartesian optimizer (`"optimizer": "cartesian"`) keeps every
step inside the subspace. Check the loss of accuracy against a smaller α.
