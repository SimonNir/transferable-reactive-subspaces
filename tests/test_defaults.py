"""Defaults for new runs. Changing one of these changes behavior; the paper's settings are explicit elsewhere."""
import numpy as np
import pytest

from trs.execution import StencilEvaluator
from trs.optimizers.cartesian import CartesianSettings
from trs.optimizers.tric import TricSettings
from trs.units import ANG_TO_BOHR, LEGACY_ANG_TO_BOHR


def test_one_bohr_constant_matching_geometric():
    import geometric.nifty
    assert ANG_TO_BOHR == pytest.approx(1.0 / geometric.nifty.bohr2ang, rel=1e-12)
    assert LEGACY_ANG_TO_BOHR == 1.88973


@pytest.mark.parametrize("cls", [TricSettings, CartesianSettings])
def test_settings_use_the_single_constant(cls):
    assert cls().ang_to_bohr == ANG_TO_BOHR
    assert cls().trust_min == pytest.approx(1e-4 / ANG_TO_BOHR, rel=1e-15)


def test_no_trust_cap_and_confined_optimizer_hessian():
    s = TricSettings()
    assert s.trust_cap == "none" and s.omitted_hessian == "confined"
    assert TricSettings(omitted_hessian="decoupled").omitted_hessian == "confined"   # former name
    with pytest.raises(ValueError):
        TricSettings(omitted_hessian="other")


def test_restart_geometry_check_is_strict(tmp_path):
    assert StencilEvaluator(backend=None).resume_check == "strict"
    (tmp_path / "sp.inp").write_text("* xyz 0 1\nH 0.0 0.0 0.0\n*\n")
    ev = StencilEvaluator(backend=None, log=lambda *a: None)
    ev._check_resumed(str(tmp_path), np.zeros((1, 3)), 0, 0)
    with pytest.raises(RuntimeError, match="different geometry"):
        ev._check_resumed(str(tmp_path), np.full((1, 3), 1e-3), 0, 0)
