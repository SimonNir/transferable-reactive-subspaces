"""TRS end to end on a laptop: the 1,2-hydrogen shift H2CO -> HCOH, PySCF only.

1. Surrogate (HF/3-21G): TS optimization, analytic Hessian, IRC.
2. Subspace: PCA of the path; d directions with amplitude ratio >= ALPHA.
3. Target (CCSD(T)/cc-pVDZ): TS refinement with numerical gradients along the
   d directions only, 2d + 1 energies per gradient.

    pip install -e ".[pyscf]"
    python examples/laptop_formaldehyde/run.py            # about 2 minutes
    python examples/laptop_formaldehyde/run.py --full     # adds the full-space reference
"""

import argparse
import os
from pathlib import Path

from trs.geometry import kabsch_rmsd, read_xyz
from trs.surrogate import build_surrogate
from trs.workflow import run

HERE = Path(__file__).resolve().parent
ALPHA = 1e-3


def config(surrogate, alpha, output_dir, workers):
    return {
        "name": f"formaldehyde_alpha_{alpha}",
        "surrogate": surrogate,
        "alpha": alpha,                       # None: all 3N - 6 directions (reference)
        "steps": "error_dependent",
        "backend": {"name": "pyscf", "method": "ccsd(t)", "basis": "cc-pvdz"},
        "execution": {"mode": "local", "warm_start": True, "max_workers": workers},
        "optimizer": "tric",
        "settings": {"max_iter": 25},         # defaults: no trust cap, confined optimizer Hessian
        "output_dir": output_dir,
    }


def result(output_dir):
    """Last geometry and target-level energy of a run."""
    _, frames, comments = read_xyz(os.path.join(output_dir, "trajectory_target_energies.xyz"))
    return frames[-1], float(comments[-1].split("=")[1].split(";")[0]), len(frames)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=str(HERE / "run"))
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--full", action="store_true", help="also optimize in all 3N - 6 directions")
    a = p.parse_args(argv)

    surrogate = build_surrogate(HERE / "ts_guess.xyz", os.path.join(a.out, "surrogate"), "hf", "3-21g")
    out = {}
    for label, alpha in [("trs", ALPHA)] + ([("full", None)] if a.full else []):
        directory = os.path.join(a.out, label)
        converged = run(config(surrogate, alpha, directory, a.workers)).converged
        x, energy, n = result(directory)
        out[label] = dict(converged=converged, geometry=x, energy=energy, gradients=n)

    ts = read_xyz(surrogate["ts"])[1][0]
    for label, r in out.items():
        print(f"{label:>5s}: converged={r['converged']}  E = {r['energy']:.7f} Ha  gradients = {r['gradients']}  "
              f"RMSD from surrogate TS = {kabsch_rmsd(r['geometry'], ts):.4f} A")
    if a.full:
        d = out["trs"]["energy"] - out["full"]["energy"]
        print(f"TRS - full: {d * 627.5095:+.4f} kcal/mol, "
              f"RMSD {kabsch_rmsd(out['trs']['geometry'], out['full']['geometry']):.5f} A")
    return out


if __name__ == "__main__":
    main()
