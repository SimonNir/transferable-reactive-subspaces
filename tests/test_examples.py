"""Every example configuration loads and rebuilds its subspace; nothing is calculated."""
import os
import runpy
from pathlib import Path

import pytest

from trs.backends import make_backend
from trs.optimizers.cartesian import CartesianSettings
from trs.optimizers.tric import TricSettings
from trs.workflow import load_surrogate

EX = Path(__file__).parents[1] / "examples"
DIMS = {"cyclobutene_b3lyp_d9": 9, "claisen_d14": 14, "cope_d13": 13}
LEGACY = {"cyclobutene_b3lyp_d9": {}, "claisen_d14": {"trust_cap": "none", "omitted_hessian": "confined"},
          "cope_d13": {"trust_cap": "gradient_converged", "omitted_hessian": "surrogate"}}


@pytest.mark.parametrize("name", sorted(DIMS))
def test_example_config(name):
    cfg = runpy.run_path(str(EX / name / "config.py"))["CONFIG"]
    for k in ("path", "ts", "hessian"):
        cfg["surrogate"][k] = os.path.join(EX / name, cfg["surrogate"][k])
    symbols, start, W, lam, H = load_surrogate(cfg)
    assert W.shape[1] == DIMS[name]
    # the examples replay the paper: every legacy value is explicit
    assert cfg["ang_to_bohr"] == 1.88973 and cfg["execution"]["resume_check"] == "warn"
    assert LEGACY[name].items() <= cfg["settings"].items()
    b = dict(cfg["backend"]); make_backend(b.pop("name"), **b)
    (CartesianSettings if cfg["optimizer"] == "cartesian" else TricSettings)(**cfg["settings"])
    assert (EX / name / "endpoint.xyz").exists()


@pytest.mark.calculation
def test_running_an_example_needs_a_cluster():
    pytest.skip("would launch target-level single points (ORCA/Molpro via SLURM)")
