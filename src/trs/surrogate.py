"""Surrogate TS, Hessian and reaction path with PySCF and geomeTRIC.

A small driver for users without another source of surrogate data: it
optimizes the TS (geomeTRIC, analytic PySCF gradients), computes the analytic
HF or DFT Hessian there and follows the IRC in both
directions. Pathways from any other program work as well; see ``docs/usage.md``.

    python -m trs.surrogate ts_guess.xyz --method hf --basis 3-21g --out surrogate

writes ``ts.xyz``, ``hessian.npy`` (Ha/a0²) and ``path.xyz``, the three files of
a ``surrogate`` configuration block.
"""

import argparse
import os
import shutil

import numpy as np

from .backends.pyscf import mean_field
from .geometry import read_xyz, write_xyz
from .units import BOHR_TO_ANG


class SurrogateMethod:
    """HF or Kohn-Sham energies, gradients and Hessians; coordinates in bohr."""

    def __init__(self, symbols, method="hf", basis="3-21g", charge=0, mult=1):
        self.symbols, self.method, self.basis = list(symbols), method, basis
        self.charge, self.mult = charge, mult
        self._dm = None

    def _scf(self, coords_bohr):
        from pyscf import gto

        xyz = np.asarray(coords_bohr, float).reshape(-1, 3)
        mol = gto.M(atom=[(s, tuple(c)) for s, c in zip(self.symbols, xyz)], basis=self.basis,
                    charge=self.charge, spin=self.mult - 1, unit="Bohr", verbose=0)
        mf = mean_field(mol, self.method)
        mf.kernel(dm0=self._dm)
        if not mf.converged:
            raise RuntimeError("surrogate SCF did not converge")
        self._dm = mf.make_rdm1()
        return mf

    def gradient(self, coords_bohr):
        """``(energy (Ha), gradient (Ha/a0, flat))``."""
        mf = self._scf(coords_bohr)
        return float(mf.e_tot), np.asarray(mf.nuc_grad_method().kernel()).ravel()

    def hessian(self, coords_bohr):
        """Analytic Cartesian Hessian, (3N, 3N) in Ha/a0²."""
        mf = self._scf(coords_bohr)
        H = mf.Hessian().kernel()                    # (N, N, 3, 3)
        n = len(self.symbols)
        H = np.asarray(H).transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        return 0.5 * (H + H.T)


def _geometric(model, xyz_path, prefix, hessian_path, **options):
    """One geomeTRIC run with the surrogate method; returns ``(coords (Å), energies)`` per step."""
    import geometric.engine
    import geometric.molecule
    import geometric.optimize

    class Engine(geometric.engine.Engine):
        def calc_new(self, coords, dirname):
            energy, gradient = model.gradient(coords)
            return {"energy": energy, "gradient": gradient}

    engine = Engine(geometric.molecule.Molecule(xyz_path))
    progress = geometric.optimize.run_optimizer(customengine=engine, input=xyz_path, prefix=prefix,
                                                hessian=f"file:{hessian_path}", **options)
    return np.array(progress.xyzs), list(progress.qm_energies)


def optimize_ts(model, guess, out_dir, max_iter=200):
    """TS optimization from ``guess`` (n_atoms, 3, Å); returns the TS in Å."""
    xyz, hess = os.path.join(out_dir, "ts_guess.xyz"), os.path.join(out_dir, "guess_hessian.txt")
    write_xyz(xyz, model.symbols, guess)
    np.savetxt(hess, model.hessian(np.asarray(guess) / BOHR_TO_ANG))
    frames, _ = _geometric(model, xyz, os.path.join(out_dir, "ts_opt"), hess, transition=True,
                           maxiter=max_iter, trust=0.02, tmax=0.1)
    return frames[-1]


def reaction_path(model, ts, hessian_bohr, out_dir, max_iter=80, log=print):
    """IRC through ``ts``: frames (Å) from one end to the other, and their energies.

    A side that is still moving after ``max_iter`` steps (flat valleys do this)
    keeps the frames it reached; the PCA needs the path, not converged ends.
    """
    from geometric.errors import GeomOptNotConvergedError

    xyz, hess = os.path.join(out_dir, "ts.xyz"), os.path.join(out_dir, "ts_hessian.txt")
    write_xyz(xyz, model.symbols, ts)
    np.savetxt(hess, hessian_bohr)
    sides = {}
    for direction in ("forward", "backward"):
        prefix = os.path.join(out_dir, f"irc_{direction}")
        try:
            _geometric(model, xyz, prefix, hess, irc=True, irc_direction=direction, maxiter=max_iter)
        except GeomOptNotConvergedError:
            log(f"[trs] {direction} path stopped after {max_iter} steps")
        _, frames, comments = read_xyz(f"{prefix}_{direction}_irc.xyz")   # written at every step
        sides[direction] = frames, [float(c.split()[-1]) for c in comments]
    (fx, fe), (bx, be) = sides["forward"], sides["backward"]
    return np.concatenate([bx[::-1], fx[1:]]), be[::-1] + fe[1:]


def build_surrogate(guess_xyz, out_dir="surrogate", method="hf", basis="3-21g", charge=0, mult=1, log=print):
    """TS, Hessian and path from a TS guess. Returns the ``surrogate`` configuration block."""
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    symbols, frames, _ = read_xyz(guess_xyz)
    model = SurrogateMethod(symbols, method, basis, charge, mult)
    log(f"[trs] surrogate {method}/{basis}: optimizing the TS")
    ts = optimize_ts(model, frames[0], out_dir)
    H = model.hessian(ts / BOHR_TO_ANG)
    from .hessian import rigid_body_complement
    Q = rigid_body_complement(ts)
    eig = np.linalg.eigvalsh(Q.T @ H @ Q)
    if int((eig < 0).sum()) != 1:
        raise RuntimeError(f"the optimized structure has {int((eig < 0).sum())} negative curvatures, not 1; "
                           "start from a better TS guess")
    log("[trs] following the reaction path in both directions")
    path, energies = reaction_path(model, ts, H, out_dir, log=log)
    cfg = {"path": os.path.join(out_dir, "path.xyz"), "ts": os.path.join(out_dir, "ts.xyz"),
           "hessian": os.path.join(out_dir, "hessian.npy")}
    write_xyz(cfg["path"], symbols, path, comments=[f"energy={e:.10f}" for e in energies])
    write_xyz(cfg["ts"], symbols, ts)
    np.save(cfg["hessian"], H)
    for name in os.listdir(out_dir):        # geomeTRIC scratch
        if name.endswith(".tmp"):
            shutil.rmtree(os.path.join(out_dir, name), ignore_errors=True)
    log(f"[trs] surrogate written to {out_dir}: {len(path)} path frames")
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description="Surrogate TS, Hessian and reaction path with PySCF")
    p.add_argument("guess", help="XYZ file with a TS guess (Å)")
    p.add_argument("--out", default="surrogate")
    p.add_argument("--method", default="hf", help="hf or a PySCF functional such as b3lyp")
    p.add_argument("--basis", default="3-21g")
    p.add_argument("--charge", type=int, default=0)
    p.add_argument("--mult", type=int, default=1)
    a = p.parse_args(argv)
    build_surrogate(a.guess, a.out, a.method, a.basis, a.charge, a.mult)


if __name__ == "__main__":
    main()
