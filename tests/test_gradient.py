import numpy as np

from trs.fd import error_dependent_steps
from trs.gradient import SubspaceGradient


def test_subspace_gradient_on_a_quadratic(rng):
    n = 4
    A = rng.normal(size=(3 * n, 3 * n)); H = A @ A.T + np.eye(3 * n)
    b = rng.normal(size=3 * n)
    energy = lambda x: float(b @ x.ravel() + 0.5 * x.ravel() @ H @ x.ravel())
    W = np.linalg.qr(rng.normal(size=(3 * n, 5)))[0]
    lam = np.diag(W.T @ H @ W)
    calls = []

    def evaluate(symbols, geoms, iteration, base_dir, with_center):
        calls.append(len(geoms))
        return {i: energy(g) for i, g in enumerate(geoms)}

    grad = SubspaceGradient(["H"] * n, W, error_dependent_steps(lam), lam, evaluate, log=lambda *a: None)
    x = rng.normal(size=(n, 3)) * 0.1
    g, Ec = grad(x)
    assert np.allclose(g, W.T @ (b + H @ x.ravel()), atol=1e-8)     # exact for a quadratic
    assert Ec == energy(x)
    grad(x + 0.01)
    assert calls == [11, 11] and grad.n_evaluations == 22 == 2 * grad.points_per_gradient
    # the stencil steps never change during a run
    assert np.array_equal(grad.steps, error_dependent_steps(lam))
