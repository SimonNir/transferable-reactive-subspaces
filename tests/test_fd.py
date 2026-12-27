"""Finite-difference steps, gradients and the local-correlation screen."""
import numpy as np
import pytest

from trs.execution import read_input_geometry
from trs.fd import (FIXED_STEP_ANG, ScreenSettings, UnresolvedJump, assemble_gradient, central_differences,
                    error_dependent_steps, screen_triplets, stencil_geometries)
from trs.gradient import SubspaceGradient
from trs.optimizers.tric import corrected_energy
from trs.units import ANG_TO_BOHR
from trs.units import LEGACY_ANG_TO_BOHR as A2B


@pytest.fixture
def gradcheck(data):
    d = data / "gradient_check_cope"
    z = np.load(d / "gradient_check.npz")
    return d, dict(enumerate(z["energies"])), z


def test_error_dependent_step_formula():
    lam = np.array([-0.3745, 1.0e-4, 2.0, 1e-30])
    h = error_dependent_steps(lam)
    lam_b = np.abs(lam[:3]) / ANG_TO_BOHR ** 2
    assert np.allclose(h[:3], (3e-9 * 0.1 / lam_b) ** (1 / 3) / ANG_TO_BOHR, rtol=1e-14)
    assert h[3] == pytest.approx(0.1 / ANG_TO_BOHR)          # flat-direction fallback
    assert FIXED_STEP_ANG == pytest.approx(0.005 / ANG_TO_BOHR)


def test_gradcheck_steps_match_stored_inputs(gradcheck):
    d, E, z = gradcheck
    h = error_dependent_steps(z["curvatures"], ang_to_bohr=A2B)
    assert h.min() == pytest.approx(float(z["deltas_min"]), rel=1e-14)
    assert h.max() == pytest.approx(float(z["deltas_max"]), rel=1e-14)
    x0 = read_input_geometry(d / "sp_0144.inp")
    for i, sign in ((0, 1), (1, -1)):
        disp = (read_input_geometry(d / f"sp_{i:04d}.inp") - x0).ravel() @ z["W"][:, 0]
        assert disp == pytest.approx(sign * h[0], rel=1e-7)    # limited by the 10-decimal inputs


def test_gradcheck_gradient_reproduced_exactly(gradcheck):
    d, E, z = gradcheck
    h = error_dependent_steps(z["curvatures"], ang_to_bohr=A2B)
    g = central_differences(E, h)
    assert np.array_equal(g, z["g_dir"])
    g_bohr = (z["W"] @ g / A2B).reshape(-1, 3)
    per_atom = np.linalg.norm(g_bohr, axis=1)
    assert np.sqrt(np.mean(per_atom ** 2)) == pytest.approx(float(z["g_rms"]), rel=1e-12)
    assert per_atom.max() == pytest.approx(float(z["g_max"]), rel=1e-12)
    assert E[144] == float(z["E_center"])
    # a clean stencil: the screen changes nothing
    g2, Ec, res = assemble_gradient(E, h, z["curvatures"], iteration=0)
    assert not res.repairs and not res.noted and np.array_equal(g2, g)


def test_stencil_layout(rng):
    x = rng.normal(size=(3, 3)); W = np.linalg.qr(rng.normal(size=(9, 2)))[0]; h = np.array([0.01, 0.02])
    G = stencil_geometries(x, W, h)
    assert G.shape == (5, 3, 3)
    assert np.allclose((G[0] - x).ravel(), h[0] * W[:, 0]) and np.allclose((G[3] - x).ravel(), -h[1] * W[:, 1])
    assert np.array_equal(G[4], x)


def quadratic_stencil(rng, d=12):
    lam = np.concatenate([[-0.3], rng.uniform(0.05, 3.0, d - 1)])
    h = error_dependent_steps(lam)
    g = rng.normal(scale=1e-3, size=d)
    E = {}
    for k in range(d):
        E[2 * k] = -100 + g[k] * h[k] + 0.5 * lam[k] * h[k] ** 2
        E[2 * k + 1] = -100 - g[k] * h[k] + 0.5 * lam[k] * h[k] ** 2
    E[2 * d] = -100.0
    return E, h, lam, g


JUMP = -1.6e-4       # Ha, a PNO level offset as in the Cope runs
ONE_SIDED = ScreenSettings(levels=False)


def test_one_sided_repair_of_a_branch_jump(rng):
    E, h, lam, g = quadratic_stencil(rng)
    E[2 * 4 + 1] += JUMP                         # the -h point of direction 4 lands on another branch
    out, Ec, res = assemble_gradient(E, h, lam, g_prev=g + 1e-6, iteration=3, screen=ONE_SIDED)
    assert list(res.repairs) == [4] and res.repairs[4][0] == +1
    assert abs(out[4] - g[4]) < lam[4] * h[4]   # one-sided truncation error only
    assert np.allclose(np.delete(out, 4), np.delete(g, 4), atol=1e-9)


def test_central_difference_is_kept_when_both_halves_moved(rng):
    E, h, lam, g = quadratic_stencil(rng)
    E[2 * 4] += JUMP; E[2 * 4 + 1] += JUMP       # both halves on the other branch: central is valid
    out, _, res = assemble_gradient(E, h, lam, g_prev=g + 1e-6, iteration=3, screen=ONE_SIDED)
    assert 4 in res.noted and not res.repairs
    assert out[4] == pytest.approx(g[4], abs=1e-9)


@pytest.mark.parametrize("jumped", [[(4, 1)], [(4, 0), (4, 1)], [(k, k % 2) for k in range(12)],
                                    [(k, 0) for k in range(11)] + [(3, 1)],
                                    [(k, s) for k in range(12) for s in (0, 1)]],
                         ids=["one half", "both halves", "every direction", "11 of 12", "center only"])
def test_level_offsets_are_removed(rng, jumped):
    """Also where the median test is blind because most directions jumped."""
    E, h, lam, g = quadratic_stencil(rng)
    for k, side in jumped:
        E[2 * k + side] += JUMP
    out, Ec, res = assemble_gradient(E, h, lam, iteration=0)
    assert np.allclose(out, g, atol=1e-8) and Ec == -100.0
    if len(jumped) > 1:
        assert res.offsets == pytest.approx([JUMP], abs=1e-6 * 5)


def test_level_offsets_with_a_large_slope_need_the_previous_gradient(rng):
    E, h, lam, g = quadratic_stencil(rng)
    big = rng.normal(scale=0.1, size=len(h))
    for k in range(len(h)):
        E[2 * k] += big[k] * h[k]; E[2 * k + 1] -= big[k] * h[k]
    for k in (1, 5, 7):
        E[2 * k] += JUMP
    out, _, _ = assemble_gradient(E, h, lam, g_prev=g + big + 1e-3, iteration=3)
    assert np.allclose(out, g + big, atol=1e-8)


def test_unresolved_jumps_stop_the_run(rng):
    E, h, lam, g = quadratic_stencil(rng)
    for k in range(8):
        E[2 * k] += 3e-5 * (k + 1) ** 1.5         # no two points share a level
    with pytest.raises(UnresolvedJump, match="not resolved"):
        assemble_gradient(E, h, lam, iteration=2)


def test_both_halves_moved_is_never_repaired_one_sided(rng):
    """First gradient with large slopes: the levels cannot be assigned and there is no previous
    gradient, so the screen alone would keep one half of a direction where both jumped."""
    E, h, lam, g = quadratic_stencil(rng)
    for k, slope in ((1, 3e-5), (2, -6e-5)):      # Ha, well above the level tolerance
        E[2 * k] += slope; E[2 * k + 1] -= slope
    E[2 * 4] += JUMP; E[2 * 4 + 1] += JUMP
    assert 4 in screen_triplets(E, h, lam).repairs
    with pytest.raises(UnresolvedJump, match=r"\[4\]"):
        assemble_gradient(E, h, lam, iteration=0)


def test_offset_is_reported_for_the_center_energy(rng):
    E, h, lam, g = quadratic_stencil(rng)
    for k in (1, 2, 3):
        E[2 * k] += JUMP
    grad = SubspaceGradient(["H"] * 4, np.eye(12), h, lam, lambda *a: E, log=lambda *a: None)
    grad(np.zeros((4, 3)))
    assert grad.offsets == pytest.approx([-JUMP], abs=1e-8)
    assert corrected_energy(-100.0 + JUMP - 1e-6, -100.0, -1e-6, grad.offsets) == pytest.approx(-100.0 - 1e-6, abs=1e-8)
    assert corrected_energy(-100.0 - 5e-5, -100.0, -1e-6, grad.offsets) == -100.0 - 5e-5


def test_screen_alarm_when_median_is_contaminated(rng):
    E, h, lam, g = quadratic_stencil(rng, d=6)
    for k in range(4):
        E[2 * k] += 5e-5                         # most directions contaminated
    res = screen_triplets(E, h, lam, iteration=1)
    assert any("ALARM" in m for m in res.messages)


def test_screen_can_be_disabled(rng):
    E, h, lam, g = quadratic_stencil(rng)
    E[3] -= 1e-3
    out, _, res = assemble_gradient(E, h, lam, screen=ScreenSettings(enabled=False))
    assert not res.repairs and np.array_equal(out, central_differences(E, h))
