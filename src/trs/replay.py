"""Replay stored optimizations without electronic-structure calculations.

A replay feeds an optimizer the energies and gradients a reported run logged,
in the order it logged them, and checks that the optimizer asks for them at
the geometries the run visited. Agreement of the geometries, step sizes,
trust radii and convergence decisions shows that the code here takes the
same decisions as the code that produced the run.

Stored precision limits the agreement: gradients are logged to 10
significant digits and trajectory energies and coordinates to 10 decimals,
so replayed geometries drift from the stored ones by roughly 1e-9 Å per
step, more where the step is trust-limited by a Brent root search.
"""

import os
import re

import numpy as np

from .geometry import kabsch_rotation, read_xyz
from .units import ANG_TO_BOHR

_GRAD_RE = re.compile(r"^\[GRAD iter=(\d+)\]\s+(.*)$")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_STEP_RE = re.compile(
    r"Step\s+(\d+) : Displace = ([-+.\deE]+)/([-+.\deE]+) \(rms/max\) Trust = ([-+.\deE]+) "
    r"\((.)\) Grad(?:_T)? = ([-+.\deE]+)/([-+.\deE]+) \(rms/max\) E \(change\) = ([-+.\deE]+) "
    r"\(([-+.\deE]+)\)(?: Quality = ([-+.\deE]+))?")
_STEP0_RE = re.compile(r"Step\s+0 : Gradient = ([-+.\deE]+)/([-+.\deE]+) \(rms/max\) Energy = ([-+.\deE]+)")


def read_grad_lines(path):
    """Cartesian gradients (Ha/a₀) from ``[GRAD iter=k]`` lines, in file order."""
    grads = []
    with open(path) as fh:
        for line in fh:
            m = _GRAD_RE.match(line.strip())
            if m:
                grads.append((int(m.group(1)), np.array(m.group(2).split(), dtype=float)))
    return grads


def read_trajectory(path):
    """``(symbols, frames (Å), energies (Ha))`` from a target-energy trajectory file."""
    symbols, frames, comments = read_xyz(path)
    energies = [float(re.search(r"energy=\s*([-+.\deE]+)", c).group(1)) for c in comments]
    return symbols, frames, np.array(energies)


def read_geometric_steps(path):
    """Per-step records from a geomeTRIC log (step 0 has no displacement)."""
    steps = []
    with open(path) as fh:
        for raw in fh:
            line = _ANSI_RE.sub("", raw)
            m0 = _STEP0_RE.search(line)
            if m0:
                steps.append(dict(step=0, grms=float(m0.group(1)), gmax=float(m0.group(2)),
                                  energy=float(m0.group(3))))
                continue
            m = _STEP_RE.search(line)
            if m:
                g = m.groups()
                steps.append(dict(step=int(g[0]), drms=float(g[1]), dmax=float(g[2]),
                                  trust=float(g[3]), trust_flag=g[4], grms=float(g[5]),
                                  gmax=float(g[6]), energy=float(g[7]), dE=float(g[8]),
                                  quality=None if g[9] is None else float(g[9])))
    return steps


def converged_in_log(path):
    with open(path) as fh:
        return "Converged!" in fh.read()


class ReplayMismatch(RuntimeError):
    pass


class StoredPoints:
    """Stored ``(geometry, energy, gradient)`` points served in order.

    ``lookup(x)`` returns the next stored point and records the RMS distance
    between ``x`` and the stored geometry (Å); it raises
    :class:`ReplayMismatch` when the distance exceeds ``tolerance`` or the
    stored points run out, so a replay can never silently invent data.

    With ``rigid=True`` the distance is measured after Kabsch alignment and the
    stored gradient is rotated into the frame of ``x``. Use it where the
    optimizer's rigid-body motion is numerically ill-determined (a full-space
    Hessian with near-zero rigid-body eigenvalues), so that differences in
    linear-algebra libraries move the molecule rigidly; ``rigid_shifts``
    records the RMS rigid-body part of each deviation.
    """

    def __init__(self, frames, energies, gradients_bohr, tolerance=1e-4, rigid=False):
        if not (len(frames) == len(energies) == len(gradients_bohr)):
            raise ValueError(f"{len(frames)} frames, {len(energies)} energies, "
                             f"{len(gradients_bohr)} gradients")
        self.frames = [np.asarray(f, float).reshape(-1, 3) for f in frames]
        self.energies = list(energies)
        self.gradients = [np.asarray(g, float) for g in gradients_bohr]
        self.tolerance = tolerance
        self.rigid = rigid
        self.deviations = []
        self.rigid_shifts = []
        self.i = 0

    def lookup(self, x_ang):
        if self.i >= len(self.frames):
            raise ReplayMismatch(f"optimizer asked for point {self.i + 1}; only "
                                 f"{len(self.frames)} are stored")
        x = np.asarray(x_ang, float).reshape(-1, 3)
        stored, grad = self.frames[self.i], self.gradients[self.i]
        raw = float(np.sqrt(np.mean((x - stored) ** 2)))
        if self.rigid:
            U = kabsch_rotation(stored - stored.mean(0), x - x.mean(0))
            moved = (stored - stored.mean(0)) @ U + x.mean(0)
            dev = float(np.sqrt(np.mean((x - moved) ** 2)))
            grad = (grad.reshape(-1, 3) @ U).ravel()
            self.rigid_shifts.append(raw)
        else:
            dev = raw
        self.deviations.append(dev)
        if dev > self.tolerance:
            raise ReplayMismatch(f"point {self.i}: RMS deviation {dev:.3e} Å from the stored "
                                 f"geometry exceeds {self.tolerance:.1e} Å")
        out = self.energies[self.i], grad
        self.i += 1
        return out


def geometric_replay_engine(molecule, points, ang_to_bohr=ANG_TO_BOHR):
    """geomeTRIC engine serving :class:`StoredPoints` (gradients in Ha/a₀)."""
    import geometric.engine

    class ReplayEngine(geometric.engine.Engine):
        n_calls = 0

        def calc_new(self, coords, dirname):
            energy, grad = points.lookup(coords / ang_to_bohr)
            self.n_calls += 1
            return {"energy": float(energy), "gradient": grad.copy()}

    return ReplayEngine(molecule)


def replay_geometric(start, symbols, frames, energies, gradients_bohr, output_dir, settings,
                     initial_hessian_bohr_file, W=None, tolerance=1e-6, rigid=False, log=print,
                     offsets=()):
    """Rerun geomeTRIC on stored points; returns ``(TricResult, StoredPoints)``.

    ``start`` is the geometry geomeTRIC was started from (``saddle_aligned.xyz``
    or the surrogate TS), ``frames``/``energies`` the target-energy trajectory
    of the same segment and ``gradients_bohr`` its ``[GRAD]`` lines. ``W`` is
    needed only for ``omitted_hessian="confined"``. ``offsets`` are the energy-level
    offsets (Ha) the run measured (:func:`trs.optimizers.tric.patch_center_energy`). A
    replay that asks for a geometry the run never visited stops with
    :class:`ReplayMismatch`, recorded in ``TricResult.notes``.
    """
    from types import SimpleNamespace

    import geometric.molecule

    from .geometry import write_xyz
    from .optimizers import tric

    os.makedirs(output_dir, exist_ok=True)
    points = StoredPoints(frames, energies, gradients_bohr, tolerance=tolerance, rigid=rigid)
    start_xyz = os.path.join(output_dir, "start.xyz")
    write_xyz(start_xyz, symbols, np.asarray(start).reshape(-1, 3))
    engine = geometric_replay_engine(geometric.molecule.Molecule(start_xyz), points, settings.ang_to_bohr)
    if W is None:
        W = np.zeros((3 * len(symbols), 0))
    try:
        result = tric.optimize(np.asarray(start).reshape(-1, 3), symbols, W, None, None,
                               SimpleNamespace(offsets=[abs(o) for o in offsets]),
                               output_dir, settings=settings, engine=engine,
                               initial_hessian_bohr_file=initial_hessian_bohr_file, log=log)
    except ReplayMismatch as exc:
        result = tric.TricResult(converged=False, n_gradients=engine.n_calls,
                                 output_dir=output_dir, notes=[str(exc)])
    return result, points
