"""Stencil execution and resume, with a fake backend (no calculations)."""
import numpy as np
import pytest

from trs.backends import MolproBackend
from trs.execution import StencilEvaluator, read_input_geometry


class FakeMolpro(MolproBackend):
    def run(self, work_dir):
        x = read_input_geometry(f"{work_dir}/sp.inp")
        with open(f"{work_dir}/sp.out", "w") as fh:
            fh.write(f" !PNO-LCCSD(T) total energy  {-np.sum(x ** 2):.12f}\n Molpro calculation terminated\n")


def finished_point(tmp_path, i, symbols, coords, energy):
    d = tmp_path / "iter_0000" / f"sp_{i:04d}"
    d.mkdir(parents=True)
    FakeMolpro().write_input(d / "sp.inp", symbols, coords)
    (d / "sp.out").write_text(f" !PNO-LCCSD(T) total energy  {energy:.12f}\n Molpro calculation terminated\n")


def test_resume_detects_outputs_from_another_geometry(tmp_path, rng):
    # regression: the original code reused sp.out by index alone
    sym = ["H", "H"]
    x = rng.normal(size=(2, 3))
    finished_point(tmp_path, 0, sym, x + 1e-3, -1.0)
    finished_point(tmp_path, 1, sym, x, -2.0)
    msgs = []
    ev = StencilEvaluator(FakeMolpro(), mode="slurm", resume_check="warn", log=msgs.append)
    E = ev.evaluate(sym, np.array([x, x]), 0, str(tmp_path), with_center=False)
    assert E == {0: -1.0, 1: -2.0}                     # "warn" reuses the points
    assert len(msgs) == 2 and "point 0" in msgs[0] and "different geometry" in msgs[0]
    strict = StencilEvaluator(FakeMolpro(), mode="slurm", resume_check="strict", log=msgs.append)
    with pytest.raises(RuntimeError, match="different geometry"):
        strict.evaluate(sym, np.array([x, x]), 0, str(tmp_path), with_center=False)


def test_local_mode(tmp_path, rng):
    x = rng.normal(size=(2, 2, 3))
    E = StencilEvaluator(FakeMolpro(), mode="local").evaluate(["H", "H"], x, 0, str(tmp_path))
    assert E[1] == pytest.approx(-float(np.sum(x[1] ** 2)), abs=1e-8)


def test_diagnostics_travel_with_the_energies(tmp_path, rng):
    class Pno(FakeMolpro):
        def run(self, work_dir):
            super().run(work_dir)
            i = int(str(work_dir)[-4:])
            with open(f"{work_dir}/sp.out") as fh:
                text = fh.read()
            with open(f"{work_dir}/sp.out", "w") as fh:
                fh.write(f" !RHF STATE 1.1 Energy  -{i}.5\n Number of strong pairs:  {i}\n Number of close pairs:  2\n"
                         " Number of weak pairs:  3\n Number of distant pairs:  4\n" + text)
    x = rng.normal(size=(3, 2, 3))
    for _ in range(2):                                 # computed, then resumed from disk
        E = StencilEvaluator(Pno(), mode="local", warm_start=True).evaluate(["H", "H"], x, 0, str(tmp_path))
        assert E.diagnostics == {i: {"hf": -i - 0.5, "pairs": (i, 2, 3, 4)} for i in range(3)}
