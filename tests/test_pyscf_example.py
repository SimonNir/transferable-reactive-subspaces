"""PySCF backend and the laptop example. The integration test runs real calculations (about 2 minutes)."""
import runpy

import numpy as np
import pytest

from conftest import EXAMPLES

pytest.importorskip("pyscf")

from trs.backends import PySCFBackend  # noqa: E402
from trs.execution import StencilEvaluator, read_input_geometry  # noqa: E402

H2O = (["O", "H", "H"], np.array([[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]]))


def test_pyscf_input_round_trip(tmp_path):
    PySCFBackend().write_input(tmp_path / "sp.inp", *H2O)
    assert np.allclose(read_input_geometry(tmp_path / "sp.inp"), H2O[1], atol=1e-10)


def test_multireference_needs_an_active_space():
    with pytest.raises(ValueError, match="ncas"):
        PySCFBackend(method="nevpt2")


@pytest.mark.parametrize("kwargs, energy", [
    (dict(method="hf"), -74.9630), (dict(method="b3lyp"), -75.31), (dict(method="mp2"), -74.999),
    (dict(method="ccsd(t)"), -75.013), (dict(method="casscf", ncas=4, nelecas=4), -74.99),
    (dict(method="nevpt2", ncas=4, nelecas=4), -75.01)])
def test_pyscf_methods_warm_start_and_resume(tmp_path, kwargs, energy):
    sym, x = H2O
    ev = StencilEvaluator(PySCFBackend(basis="sto-3g", **kwargs), mode="local", warm_start=True,
                          log=lambda *a: None)
    geoms = np.array([x + 0.002, x - 0.002, x])
    E = ev.evaluate(sym, geoms, 0, str(tmp_path))
    assert E[2] == pytest.approx(energy, abs=0.05)
    assert (tmp_path / "latest_orbitals.chk").exists()
    assert '"guess": "guess.chk"' in (tmp_path / "iter_0000" / "sp_0000" / "sp.inp").read_text()
    again = ev.evaluate(sym, geoms, 0, str(tmp_path))            # resumed from disk
    assert again == E


@pytest.mark.integration
def test_laptop_example(tmp_path):
    mod = runpy.run_path(str(EXAMPLES / "laptop_formaldehyde" / "run.py"))
    out = mod["main"](["--out", str(tmp_path), "--full"])
    trs, full = out["trs"], out["full"]
    assert trs["converged"] and full["converged"]
    assert abs(trs["energy"] - full["energy"]) < 2e-6
    assert full["energy"] == pytest.approx(-114.08025, abs=2e-4)
