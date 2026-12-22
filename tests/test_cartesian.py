"""Cartesian P-RFO optimizer: replay of the six cyclobutene runs and regression tests."""
import numpy as np
import pytest
from scipy.optimize import least_squares

from conftest import DATA
from trs.optimizers.cartesian import (CartesianSettings, bofill_update, optimize, prfo_step,
                                      repair_index, rfo_step_1d)
from trs.units import LEGACY_ANG_TO_BOHR as A2B

RUNS = ["b3lyp_d5", "b3lyp_d9", "b3lyp_d15", "casscf_d6", "casscf_d11", "casscf_d17"]
SP_COUNTS = dict(zip(RUNS, [33, 57, 93, 52, 115, 175]))   # ESI table of internal metrics


def forward(gs, H0, dxs, trust):
    H, u, steps = H0.copy(), np.linalg.eigh(H0)[1][:, 0].copy(), []
    for k, g in enumerate(gs):
        if k:
            Hn = bofill_update(H, dxs[k - 1], g - gs[k - 1]); Hn = 0.5 * (Hn + Hn.T)
            H, u = repair_index(H, Hn, u, "ts", lambda *a: None)
        steps.append(prfo_step(g, H, trust[k])[0])
    return steps, H


def recover_gradients(z, C, trust, H0):
    """Gradients consistent with the logged steps and gradient norms (only g_final is stored)."""
    n, d = C.shape
    dxs = [C[k + 1] - C[k] for k in range(n - 1)]

    def unpack(v):
        return [v[i * d:(i + 1) * d] for i in range(n - 1)] + [z["g_final"]]

    def residual(v):
        gs = unpack(v); steps, _ = forward(gs, H0, dxs, trust)
        r = [(steps[k] - dxs[k]) * 1e6 for k in range(n - 1)]
        r.append([(np.linalg.norm(gs[k]) / z["grad_norms"][k] - 1) * 1e3 for k in range(n - 1)])
        return np.concatenate(r)

    vals, vecs = np.linalg.eigh(H0)
    guess = []
    for k in range(n - 1):     # unclipped inverse of P-RFO: g = -h α / (1 - α²) per eigenmode
        a = vecs.T @ (dxs[k] * (2 if abs(np.linalg.norm(dxs[k]) - trust[k]) < 1e-6 else 1))
        guess.append(vecs @ (-vals * a / (1 - a ** 2)))
    sol = least_squares(residual, np.concatenate(guess), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return unpack(sol.x), dxs


@pytest.mark.replay
@pytest.mark.parametrize("tag", RUNS)
def test_cyclobutene_replay(tag):
    z = np.load(DATA / "cartesian" / f"cyclobutene_{tag}.npz")
    C, trust, E, H0, W, xs = z["c"], z["trust"], z["energies"], z["H0_reduced"], z["W"], z["start"]
    gs, dxs = recover_gradients(z, C, trust, H0)
    steps, H = forward(gs, H0, dxs, trust)
    # independent checks against full-precision stored quantities
    assert np.abs(H - z["H_final"]).max() < 3e-5
    assert np.abs(np.linalg.eigvalsh(H) - z["eigvals_final"]).max() < 5e-6
    # the optimizer loop, served the recovered gradients, visits the logged points and stops where the run stopped
    it, visited = iter(range(len(C))), []

    def gradient(x):
        k = next(it); visited.append(np.abs(W.T @ (x.ravel() - xs.ravel()) - C[k]).max()); return gs[k], E[k]

    res = optimize(xs, W, H0, gradient, CartesianSettings(trust=trust[0], trust_max=trust[0], ang_to_bohr=A2B),
                   log=lambda *a: None)
    assert res.converged and len(res.history) == len(C) and max(visited) < 1e-7
    assert all(h["accepted"] for h in res.history) and z["accepted"].all()
    assert len(C) * (2 * W.shape[1] + 1) == SP_COUNTS[tag] == int(z["n_single_points"])
    # convergence table of the last iteration (ORCA TightOpt thresholds in Ha/Å and Å)
    gc = W @ gs[-1]
    assert np.sqrt(np.mean(gc ** 2)) == pytest.approx(float(z["grad_rms_last"]), rel=1e-6)
    assert np.abs(gc).max() == pytest.approx(float(z["grad_max_last"]), rel=1e-6)


def test_rfo_1d_signs():
    assert rfo_step_1d(1.0, 0.1, maximize=False) < 0      # downhill along a positive mode
    assert rfo_step_1d(-0.3, 0.1, maximize=True) > 0      # uphill along the TS mode
    assert rfo_step_1d(2.0, 0.0, maximize=False) == 0.0


def test_bofill_satisfies_secant(rng):
    A = rng.normal(size=(5, 5)); H = A + A.T
    s, y = rng.normal(size=5), rng.normal(size=5)
    assert np.allclose(bofill_update(H, s, y) @ s, y)


def test_rejected_step_is_followed_by_an_evaluated_trial_point():
    """Regression: production reused the old gradient at an unevaluated point.

    On a double well with a much too large trust radius the first step overshoots and is
    rejected; the next gradient must be computed at the new, shorter trial step taken from
    the last accepted point, and every geometry the optimizer reports must have been evaluated.
    """
    W = np.eye(6)[:, :2]
    xs = np.zeros((2, 3))

    def energy_grad(c):
        x, y = c
        return (x ** 2 - 1) ** 2 * -0.5 + 2.0 * y ** 2, np.array([-2 * x * (x ** 2 - 1), 4.0 * y])

    calls = []

    def gradient(x):
        c = W.T @ x.ravel(); calls.append(c.copy())
        E, g = energy_grad(c); return g, E

    H0 = np.diag([-1.0, 4.0])
    s = CartesianSettings(trust=1.5, trust_max=1.5, grad_rms=1e-6, grad_max=1e-6, step_rms=1e-5,
                          step_max=1e-5, energy=1e-9, max_iter=40, energy_noise_floor=0.0)
    xs[0, 0], xs[0, 1] = 0.3, 0.4
    res = optimize(xs, W, H0, gradient, s, log=lambda *a: None)
    rejected = [h for h in res.history if not h["accepted"]]
    assert rejected, "the test surface must trigger a rejection"
    evaluated = [c - W.T @ xs.ravel() for c in calls]
    for h in res.history:      # every reported point was evaluated
        assert any(np.allclose(h["c"], e) for e in evaluated)
    i = next(i for i, h in enumerate(res.history) if not h["accepted"])
    back = res.history[i]
    assert np.allclose(back["c"], res.history[i - 1]["c"])     # reverted to the last accepted point
    assert np.allclose(evaluated[i + 1], back["c"] + back["dx"])  # next evaluation = new trial step
    assert res.converged


def test_one_dimensional_subspace_optimizes():
    """d = 1 has no minimization modes; the index repair must not fail."""
    W = np.zeros((6, 1))
    W[0, 0] = 1.0
    x0 = np.zeros((2, 3))

    def gradient(x):
        u = x[0, 0] - 0.3
        return np.array([-1.0 * u + 0.8 * u ** 2]), -0.5 * u ** 2 + 0.8 * u ** 3 / 3

    res = optimize(x0, W, np.array([[-0.4]]), gradient, CartesianSettings(), log=lambda *a: None)
    assert res.converged and res.geometry[0, 0] == pytest.approx(0.3, abs=1e-3)
