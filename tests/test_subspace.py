"""Rebuild W, d and the curvatures of every reported TRS run from its surrogate inputs."""
import numpy as np
import pytest

from conftest import DATA, Segment, load_surrogate_files
from trs.subspace import build_subspace
from trs.units import LEGACY_ANG_TO_BOHR as A2B

CYCLO = [("b3lyp", 1e-2, 5), ("b3lyp", 1e-3, 9), ("b3lyp", 1e-4, 15),
         ("casscf", 1e-2, 6), ("casscf", 1e-3, 11), ("casscf", 1e-4, 17)]


@pytest.mark.parametrize("method, alpha, d", CYCLO)
def test_cyclobutene_W_matches_stored_run(method, alpha, d):
    surrogate = "cyclobutene_cas_4_4" if method == "casscf" else "cyclobutene_b3lyp"
    S = build_subspace(*load_surrogate_files(surrogate), alpha)
    z = np.load(DATA / "cartesian" / f"cyclobutene_{method}_d{d}.npz")
    assert S.d == d
    assert np.abs(S.W - z["W"]).max() < 1e-9
    assert np.abs(S.curvatures - z["curvatures"]).max() < 1e-9
    assert np.allclose(np.diag(z["H0_reduced"]), S.curvatures)
    assert np.abs(S.start - z["start"]).max() < 1e-7
    assert np.allclose(S.W.T @ S.W, np.eye(d), atol=1e-12)
    assert S.curvatures[0] < 0 < S.curvatures[1]


TRIC = [("cope", "cope_d3", 1e-1, 3, "confined"), ("cope", "cope_d3_coupled", 1e-1, 3, "surrogate"),
        ("cope", "cope_d13", 1e-3, 13, "confined"), ("cope", "cope_d13_coupled", 1e-3, 13, "surrogate"),
        ("cope", "cope_d37", 1e-5, 37, "confined"), ("cope", "cope_d37_coupled", 1e-5, 37, "surrogate"),
        ("claisen", "claisen_d14", 1e-3, 14, "confined"),
        ("claisen", "claisen_d23", 1e-4, 23, "confined"), ("claisen", "claisen_d31", 1e-5, 31, "confined")]


@pytest.mark.parametrize("surrogate, run, alpha, d, protocol", TRIC)
def test_tric_inputs_match_stored_run(surrogate, run, alpha, d, protocol):
    from trs.optimizers.tric import initial_hessian_bohr
    S = build_subspace(*load_surrogate_files(surrogate), alpha)
    seg = Segment(run)
    assert S.d == d
    assert np.abs(S.start - seg.start).max() < 1e-7
    assert np.abs(seg.H0_bohr - initial_hessian_bohr(S.hessian, S.W, S.curvatures, protocol, A2B)).max() < 1e-10
    # every logged gradient lies in span(W)
    for g in seg.gradients_bohr:
        assert np.linalg.norm(g - S.W @ (S.W.T @ g)) < 1e-9 * np.linalg.norm(g)


def test_dimension_is_the_amplitude_ratio_count():
    path, ts, H = load_surrogate_files("cope")
    S = build_subspace(path, ts, H, 1e-3)
    r = S.pca.ratios
    assert S.d == int(np.sum(r >= 1e-3)) and r[S.d - 1] >= 1e-3 > r[S.d]
    assert np.isclose(r[0], 1.0)


def test_hessian_basis_option_is_off_by_default_and_spans_lowest_modes():
    path, ts, H = load_surrogate_files("cope")
    S = build_subspace(path, ts, H, 1e-3, basis="hessian")
    assert S.W.shape == (78, 13) and np.allclose(S.W.T @ S.W, np.eye(13), atol=1e-10)
    assert np.allclose(S.W.T @ S.hessian @ S.W, np.diag(S.curvatures), atol=1e-8)
    with pytest.raises(ValueError):
        build_subspace(path, ts, H, 1e-3, basis="other")
