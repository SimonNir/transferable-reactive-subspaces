# Laptop example: H2CO to HCOH with PySCF

This example runs the full workflow using only open-source software. An HF/3-21G
calculation provides the surrogate TS, Hessian, and IRC (through `trs.surrogate`),
and the TS is then refined with CCSD(T)/cc-pVDZ numerical gradients in the
resulting subspace.

```bash
pip install -e ".[pyscf]"
python examples/laptop_formaldehyde/run.py --full
```

About 2 minutes on 8 cores (the surrogate takes 10 s).

## Results

| Subspace | Optimizer | Converged | Gradients $\times$ energies | Energy above full space (kcal/mol) | RMSD to full space (angstrom) |
|---|---|---|---|---|---|
| all 6 directions (reference) | geomeTRIC | yes | $6 \times 13$ | n/a | n/a |
| $\alpha = 10^{-3}$, $d = 5$ (this example) | geomeTRIC | yes | $6 \times 11$ | < 0.0001 | 0.00004 |
| $\alpha = 10^{-2}$, $d = 3$ | Cartesian P-RFO | yes | $5 \times 7$ | 0.44 | 0.018 |
| $\alpha = 10^{-2}$, $d = 3$ | geomeTRIC | no (25 steps) | n/a | n/a | n/a |

The surrogate TS itself is 0.021 angstrom from the full-space CCSD(T) TS.

## Notes on the results

The example is meant to show how the workflow fits together, and the molecule is
too small for a real saving. It has six internal degrees of freedom, and d = 5
already includes all of the in-plane ones. The remaining out-of-plane gradient is
zero by symmetry because the reaction is planar. The savings in the paper come from
larger molecules, where $d$ is much smaller than $3N - 6$.

The d = 3 results show what can happen when too few directions are kept. geomeTRIC
takes its steps in internal coordinates, so the geometry can still move slightly
outside the subspace, where the gradient is not measured, and the optimization may
not converge. The Cartesian optimizer (`"optimizer": "cartesian"`) stays inside the
subspace and does converge here, but with an error of 0.44 kcal/mol. We recommend
repeating a calculation with a smaller $\alpha$ (`alpha`) to check how much accuracy is lost.
