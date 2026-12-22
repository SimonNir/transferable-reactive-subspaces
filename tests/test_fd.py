"""Finite-difference steps, gradients and the local-correlation screen."""
import numpy as np
import pytest

from trs.execution import read_input_geometry
from trs.fd import (FIXED_STEP_ANG, ScreenSettings, assemble_gradient, central_differences,
                    error_dependent_steps, screen_triplets, stencil_geometries)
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


def test_screen_repairs_a_one_sided_branch_jump(rng):
    E, h, lam, g = quadratic_stencil(rng)
    E[2 * 4 + 1] -= 1.6e-4                       # the -h point of direction 4 lands on another branch
    out, Ec, res = assemble_gradient(E, h, lam, g_prev=g + 1e-6, iteration=3)
    assert list(res.repairs) == [4] and res.repairs[4][0] == +1
    assert abs(out[4] - g[4]) < lam[4] * h[4]   # one-sided truncation error only
    assert np.allclose(np.delete(out, 4), np.delete(g, 4), atol=1e-9)


def test_screen_keeps_central_difference_when_both_halves_moved(rng):
    E, h, lam, g = quadratic_stencil(rng)
    E[2 * 4] -= 1.6e-4; E[2 * 4 + 1] -= 1.6e-4   # both halves on the other branch: central is valid
    out, _, res = assemble_gradient(E, h, lam, g_prev=g + 1e-6, iteration=3)
    assert 4 in res.noted and not res.repairs
    assert out[4] == pytest.approx(g[4], abs=1e-9)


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
