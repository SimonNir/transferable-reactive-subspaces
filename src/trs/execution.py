"""Evaluate the energies of one finite-difference stencil.

Directory layout: ``<base_dir>/iter_<n:04d>/sp_<i:04d>/sp.{inp,out}`` with the
stencil indexing of :mod:`trs.fd`.

Orbital warm start (``warm_start=True``, needs the center point): the center
runs first and alone; its converged orbitals seed the SCF of every displaced
point of the same stencil and of the next center. The guess changes only the
SCF starting point, never the geometry or the method.

Resume: a point whose output already terminated normally is not rerun. Its
stored input geometry must equal the requested one: ``resume_check="strict"``
(default) stops the run on a mismatch, ``"warn"`` logs it and reuses the
point, ``"off"`` reuses by index alone, as the code behind the reported runs
did.
"""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import slurm as _slurm

RESUME_TOLERANCE_ANG = 1e-8


def read_input_geometry(path):
    """Cartesian coordinates (Å) from an ORCA or Molpro ``sp.inp`` written by trs."""
    text = open(path).read()
    if "* xyz" in text:
        block = text.split("* xyz", 1)[1].split("\n", 1)[1].split("\n*", 1)[0]
    else:
        block = "\n".join(text.split("geometry={", 1)[1].split("}", 1)[0].strip().splitlines()[2:])
    rows = [line.split() for line in block.strip().splitlines()]
    return np.array([[float(v) for v in r[1:4]] for r in rows])


class StencilEnergies(dict):
    """``{index: energy}``; ``diagnostics`` holds ``{index: backend.parse_diagnostics(...)}`` where available."""

    def __init__(self, *args):
        super().__init__(*args)
        self.diagnostics = {}


@dataclass
class StencilEvaluator:
    """Runs stencils through a backend, locally or as SLURM job arrays.

    Resume, the geometry check and warm starts are the same in both modes.
    """
    backend: object
    mode: str = "slurm"                  # "local" | "slurm"
    slurm: _slurm.SlurmSettings = field(default_factory=_slurm.SlurmSettings)
    max_workers: int = 1                 # local mode
    warm_start: bool = False
    resume_check: str = "strict"         # "strict" | "warn" | "off"
    log: object = print

    def __post_init__(self):
        if self.resume_check not in ("strict", "warn", "off"):
            raise ValueError(f"unknown resume_check {self.resume_check!r}")

    def evaluate(self, symbols, geoms, iteration, base_dir, with_center=True):
        """Energies ``{index: Ha}`` for ``geoms`` (n_points, n_atoms, 3)."""
        if self.mode not in ("local", "slurm"):
            raise ValueError(f"mode must be 'local' or 'slurm', not {self.mode!r}")
        iter_dir = os.path.join(base_dir, f"iter_{iteration:04d}")
        os.makedirs(iter_dir, exist_ok=True)
        return self._evaluate(symbols, geoms, iteration, base_dir, iter_dir, with_center)

    def _check_resumed(self, work_dir, geom, index, iteration):
        if self.resume_check == "off":
            return
        inp = os.path.join(work_dir, "sp.inp")
        try:
            dev = float(np.max(np.abs(read_input_geometry(inp) - geom)))
        except (OSError, IndexError, ValueError):
            dev = float("inf")
        if dev > RESUME_TOLERANCE_ANG:
            msg = (f"resumed output iter {iteration} point {index} was computed at a different "
                   f"geometry (max deviation {dev:.2e} A): {inp}")
            if self.resume_check == "strict":
                raise RuntimeError(msg)
            self.log("WARNING: " + msg)

    def _run(self, iter_dir, n_jobs, task_ids, copy_back=("sp.out", "sp.property.txt")):
        """Run the prepared points ``task_ids``: a local pool, or one SLURM array."""
        if self.mode == "local":
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:   # each point is a subprocess
                list(pool.map(self.backend.run, [os.path.join(iter_dir, f"sp_{i:04d}") for i in task_ids]))
            return
        script = os.path.join(iter_dir, f"sp_array_{task_ids[0]:04d}.sh" if len(task_ids) == 1
                              else "sp_array.sh")
        _slurm.write_array_script(script, iter_dir, n_jobs, self.backend.array_command(),
                                  self.slurm, task_ids=task_ids, copy_back=copy_back)
        job = _slurm.submit(script, work_dir=iter_dir)
        self.log(f"  submitted SLURM array {job} tasks {task_ids}")
        _slurm.wait_for_array(job, task_ids, self.slurm, log=self.log)

    def _evaluate(self, symbols, geoms, iteration, base_dir, iter_dir, with_center):
        b = self.backend
        n = len(geoms)
        center = n - 1
        warm = self.warm_start and with_center
        energies, work_dirs = StencilEnergies(), {}

        def read(i, out):
            energies[i] = b.parse_energy(out)
            found = b.parse_diagnostics(out) if hasattr(b, "parse_diagnostics") else None
            if found is not None:
                energies.diagnostics[i] = found

        guess_store = os.path.join(base_dir, f"latest_orbitals.{b.guess_extension}")
        guess_local = f"guess.{b.guess_extension}"

        if warm:
            cdir = os.path.join(iter_dir, f"sp_{center:04d}")
            os.makedirs(cdir, exist_ok=True)
            cout = os.path.join(cdir, "sp.out")
            if b.completed(cout):
                self._check_resumed(cdir, geoms[center], center, iteration)
            else:
                have = os.path.exists(guess_store)
                if have:
                    shutil.copy2(guess_store, os.path.join(cdir, guess_local))
                b.write_input(os.path.join(cdir, "sp.inp"), symbols, geoms[center],
                              guess_file=guess_local if have else None, dump_file=b.dump_name)
                self.log(f"  iter {iteration:03d} center point first "
                         f"({'warm start' if have else 'cold start'})")
                orbital = b.dump_name or f"sp.{b.guess_extension}"
                self._run(iter_dir, n, [center], ("sp.out", "sp.property.txt", orbital))
            read(center, cout)
            harvest = os.path.join(cdir, b.dump_name or f"sp.{b.guess_extension}")
            if os.path.exists(harvest):
                shutil.copy2(harvest, guess_store)
            b.cleanup(cdir)

        to_run = []
        for i in range(n):
            if warm and i == center:
                continue
            wdir = os.path.join(iter_dir, f"sp_{i:04d}")
            work_dirs[i] = wdir
            if b.completed(os.path.join(wdir, "sp.out")):
                self._check_resumed(wdir, geoms[i], i, iteration)
                continue
            os.makedirs(wdir, exist_ok=True)
            guess = None
            if warm and os.path.exists(guess_store):
                shutil.copy2(guess_store, os.path.join(wdir, guess_local))
                guess = guess_local
            b.write_input(os.path.join(wdir, "sp.inp"), symbols, geoms[i], guess_file=guess)
            to_run.append(i)
        if to_run:
            self._run(iter_dir, n - 1 if warm else n, to_run)
        else:
            self.log(f"  iter {iteration:03d} all points resumed from disk")
        for i, wdir in work_dirs.items():
            out = os.path.join(wdir, "sp.out")
            try:
                read(i, out)
            except RuntimeError as exc:
                raise RuntimeError(f"iter {iteration} point {i}: {exc}") from exc
            b.cleanup(wdir)
        return energies

