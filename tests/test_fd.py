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


def test_error_dependent_steps_are_limited_for_soft_directions():
    lam = np.array([1e-4, 1e-8, -1e-12, 0.0])
    h = error_dependent_steps(lam) * ANG_TO_BOHR
    assert h[0] == pytest.approx((3e-10 / (1e-4 / ANG_TO_BOHR ** 2)) ** (1 / 3)) and h[0] < 0.1
    assert np.allclose(h[1:], 0.1)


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
ONE_SIDED = ScreenSettings(levels=False)          # the earlier screen alone
SUBTRACT = ScreenSettings(offset_derivative="subtract")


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
    out, Ec, res = assemble_gradient(E, h, lam, iteration=0, screen=SUBTRACT)
    assert np.allclose(out, g, atol=1e-8) and Ec == -100.0
    if len(jumped) > 1:
        assert res.offsets == pytest.approx([JUMP], abs=1e-6 * 5)
    # default, as in the reported runs: one-sided where one half is offset, central elsewhere
    out, _, res1 = assemble_gradient(E, h, lam, iteration=0)
    expected = g.copy()
    for k in range(12):
        sides = [s for q, s in jumped if q == k]
        if len(sides) == 1:                            # from the center and the half that is not offset
            expected[k] += (0.5 if sides[0] == 1 else -0.5) * lam[k] * h[k]
    assert np.allclose(out, expected, atol=1e-8) and res1.offsets == res.offsets


def test_halves_with_different_offsets_need_subtraction(rng):
    E, h, lam, g = quadratic_stencil(rng)
    for i, o in ((2, JUMP), (7, JUMP), (4, JUMP), (5, 1.1e-4), (9, 1.1e-4)):
        E[i] += o
    with pytest.raises(UnresolvedJump, match=r"directions \[2\] have different offsets"):
        assemble_gradient(E, h, lam)
    assert np.allclose(assemble_gradient(E, h, lam, screen=SUBTRACT)[0], g, atol=1e-8)
    with pytest.raises(ValueError, match="offset_derivative"):
        assemble_gradient(E, h, lam, screen=ScreenSettings(offset_derivative="central"))


def test_level_offsets_with_a_large_slope_need_the_previous_gradient(rng):
    E, h, lam, g = quadratic_stencil(rng)
    big = rng.normal(scale=0.1, size=len(h))
    for k in range(len(h)):
        E[2 * k] += big[k] * h[k]; E[2 * k + 1] -= big[k] * h[k]
    for k in (1, 5, 7):
        E[2 * k] += JUMP
    out, _, _ = assemble_gradient(E, h, lam, g_prev=g + big + 1e-3, iteration=3, screen=SUBTRACT)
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


# --- Hartree-Fock and pair-count checks (backends that report them)

def with_diagnostics(E, h, lam, moved=()):
    d = len(h)
    hf = {i: -90.0 + (0.5 * lam[i // 2] * h[i // 2] ** 2 if i < 2 * d else 0.0) for i in range(2 * d + 1)}
    return {i: {"hf": hf[i], "pairs": (322, 97, 62, 15) if i in moved else (322, 97, 63, 14)} for i in hf}


@pytest.mark.parametrize("moved", [[2], [2, 3], [2, 7, 9, 15], list(range(24))])
def test_validated_offsets_are_removed(rng, moved):
    E, h, lam, g = quadratic_stencil(rng)
    for i in moved:
        E[i] += JUMP
    out, _, res = assemble_gradient(E, h, lam, iteration=3, diagnostics=with_diagnostics(E, h, lam, moved))
    assert np.abs(out - g).max() <= 0.51 * np.abs(lam * h).max()     # one-sided truncation error at most
    assert np.array_equal(out, assemble_gradient(E, h, lam, iteration=3)[0])    # same result, now confirmed


def test_offset_without_a_change_in_pair_counts_stops_the_run(rng):
    E, h, lam, g = quadratic_stencil(rng)
    for i in (2, 7, 9):
        E[i] += JUMP
    with pytest.raises(UnresolvedJump, match=r"iteration 3: points \[9\]"):
        assemble_gradient(E, h, lam, iteration=3, diagnostics=with_diagnostics(E, h, lam, moved=[2, 7]))
    off = ScreenSettings(validate=False, offset_derivative="subtract")
    assert np.allclose(assemble_gradient(E, h, lam, screen=off, diagnostics=with_diagnostics(E, h, lam))[0], g, atol=1e-8)


def test_no_one_sided_fallback_with_diagnostics(rng):
    """Steep first gradient: the levels cannot be assigned. With energies alone the screen keeps one half;
    with the diagnostics the run stops, as the production code did."""
    E, h, lam, g = quadratic_stencil(rng)
    for k, slope in ((1, 3e-5), (2, -6e-5)):
        E[2 * k] += slope; E[2 * k + 1] -= slope
    E[8] += JUMP
    assert assemble_gradient(E, h, lam)[2].repairs.keys() == {4}
    with pytest.raises(UnresolvedJump, match=r"directions \[4\] not resolved"):
        assemble_gradient(E, h, lam, diagnostics=with_diagnostics(E, h, lam, [8]))


def test_rough_hartree_fock_energy_stops_the_run(rng):
    E, h, lam, g = quadratic_stencil(rng)
    diag = with_diagnostics(E, h, lam)
    diag[4]["hf"] += 2e-5
    with pytest.raises(UnresolvedJump, match=r"Hartree-Fock second differences of directions \[2\]"):
        assemble_gradient(E, h, lam, iteration=1, diagnostics=diag)


def test_equal_and_opposite_offsets_need_the_pair_counts(rng):
    E, h, lam, g = quadratic_stencil(rng)
    for i, s in ((4, 1), (5, -1), (10, 1), (13, -1)):
        E[i] += s * JUMP
    diag = with_diagnostics(E, h, lam, [4, 5, 10, 13])
    with pytest.raises(UnresolvedJump, match="different offsets"):
        assemble_gradient(E, h, lam, diagnostics=diag)
    out, _, _ = assemble_gradient(E, h, lam, screen=SUBTRACT, diagnostics=diag)
    assert np.allclose(out, g, atol=1e-8)


def test_steep_slope_with_changed_counts_is_not_mistaken_for_offsets(rng):
    E, h, lam, g = quadratic_stencil(rng)
    E[4] += 5e-5; E[5] -= 5e-5
    out, _, res = assemble_gradient(E, h, lam, g_prev=central_differences(E, h) + 1e-3,
                                    diagnostics=with_diagnostics(E, h, lam, [4, 5]))
    assert np.array_equal(out, central_differences(E, h)) and not res.offsets


@pytest.mark.parametrize("broken", ["hf", "pairs", "point", "nan"])
def test_incomplete_results_never_pass(rng, broken):
    E, h, lam, g = quadratic_stencil(rng)
    diag = with_diagnostics(E, h, lam)
    if broken == "point":
        del diag[3]
    elif broken == "nan":
        E[3] = float("nan")
    else:
        diag[3][broken] = None
    with pytest.raises(UnresolvedJump, match="not finite" if broken == "nan" else r"missing for points \[3\]"):
        assemble_gradient(E, h, lam, iteration=1, diagnostics=diag)


def test_validation_on_stored_molpro_outputs(gradcheck):
    """All 145 outputs of a real stencil pass; an offset is accepted only with the pair counts to match."""
    d, E, z = gradcheck
    h, lam = error_dependent_steps(z["curvatures"], ang_to_bohr=A2B), z["curvatures"]
    diag = {i: {"hf": float(z["hf"][i]), "pairs": tuple(map(int, z["pairs"][i]))} for i in range(145)}
    out, _, res = assemble_gradient(E, h, lam, diagnostics=diag)
    assert np.array_equal(out, z["g_dir"]) and not res.messages
    points = [0, 31, 60, 61, 100]
    for i in points:
        E[i] += JUMP
    with pytest.raises(UnresolvedJump, match="pair counts"):
        assemble_gradient(E, h, lam, g_prev=z["g_dir"], diagnostics=diag)
    for i in points:
        diag[i]["pairs"] = (322, 104, 59, 11)
    out, _, _ = assemble_gradient(E, h, lam, g_prev=z["g_dir"], diagnostics=diag)
    assert np.abs(out - z["g_dir"]).max() < 5e-3          # Ha/A; an offset left in is 0.05 or more


def test_stop_reports_where_to_restart(rng):
    E, h, lam, g = quadratic_stencil(rng)
    for k in range(8):
        E[2 * k] += 3e-5 * (k + 1) ** 1.5
    said = []
    grad = SubspaceGradient(["H"] * 4, np.eye(12), h, lam, lambda *a: E, base_dir="run/orca", log=said.append)
    with pytest.raises(UnresolvedJump, match=r"run/orca/iter_0000"):
        grad(np.zeros((4, 3)))
    assert grad.g_prev is None and not grad.history and "optimizer has not received" in said[-1]


def test_default_reproduces_the_gradients_of_the_reported_cope_d13_run(data):
    """All seven stencils from their Molpro energies; steps 3, 5 and 6 hold PNO offsets."""
    from conftest import load_surrogate_files
    from trs.subspace import build_subspace
    S = build_subspace(*load_surrogate_files("cope"), 1e-3, "pca")
    z = np.load(data / "cope_d13_stencils.npz")
    used = np.load(data / "geometric" / "cope_d13.npz")["gradients_bohr"].reshape(7, -1) * A2B @ S.W
    h, prev, seen = error_dependent_steps(S.curvatures, ang_to_bohr=A2B), None, []
    for i in range(7):
        diag = {k: {"hf": z["hf"][i, k], "pairs": tuple(z["pairs"][i, k])} for k in range(27)}
        g, _, res = assemble_gradient(dict(enumerate(z["energies"][i])), h, S.curvatures, g_prev=prev,
                                      iteration=i, diagnostics=diag)
        assert np.abs(g - used[i]).max() < 1e-8                # Ha/A
        seen += [i] * bool(res.offsets)
        prev = g
    assert seen == [3, 5, 6]
