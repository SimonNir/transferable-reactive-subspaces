"""geomeTRIC replays of the reported Claisen and Cope runs (stored data only, no calculations).

Each replay feeds geomeTRIC the stored energies and gradients of one segment
and checks that it asks for them at the stored geometries, logs the same step
quantities, reaches the same convergence decision and writes the same final
Bofill Hessian. Every legacy setting is stated here explicitly.
"""
import numpy as np
import pytest

from conftest import Segment, load_surrogate_files
from trs.geometry import kabsch_rmsd, read_xyz
from trs.optimizers import tric
from trs.replay import read_geometric_steps, read_trajectory, replay_geometric
from trs.subspace import build_subspace
from trs.units import LEGACY_ANG_TO_BOHR as A2B

pytestmark = pytest.mark.replay
# The reported runs: truncated Bohr constant in the engine, geomeTRIC's own inside geomeTRIC.
GEOMETRIC_TO_ENGINE = 1.0 / (0.529177210903 * A2B)


def cope_settings(**kw):
    """The protocol of the reported Cope runs; keywords override it."""
    base = dict(ang_to_bohr=A2B, omitted_hessian="confined", trust_cap="gradient_converged")
    base.update(kw)
    return tric.TricSettings(**base)


def claisen_settings(**kw):
    """The protocol of the reported Claisen runs (TightOpt thresholds)."""
    base = dict(ang_to_bohr=A2B, trust_cap="none", omitted_hessian="confined")
    base.update(kw)
    return tric.tightopt_settings(**base)


def same_steps(stored, replayed, keys=("drms", "dmax", "trust", "grms", "gmax", "energy")):
    assert len(stored) == len(replayed)
    for a, b in zip(stored, replayed):
        assert a.get("trust_flag") == b.get("trust_flag"), a["step"]
        for k in keys:
            if k in a:
                assert b[k] == pytest.approx(a[k], rel=1e-9, abs=1e-12), (a["step"], k)


def run_replay(tmp_path, seg, settings, grads=None, start=None, W=None, H0=None, tol=1e-9, rigid=False, n=None,
               energies=None, frames=None, offsets=(), log=lambda *a: None):
    """Replay ``grads`` at ``frames`` (default: the segment's own); returns ``(result, points, log steps)``."""
    grads = seg.gradients_bohr if grads is None else grads
    n = n or len(grads)
    hess = tmp_path / "H0.txt"
    np.savetxt(hess, seg.H0_bohr if H0 is None else H0)
    out = tmp_path / "out"
    res, pts = replay_geometric(seg.start if start is None else start, seg.symbols,
                                (seg.frames if frames is None else frames)[:n],
                                (seg.energies if energies is None else energies)[:n], grads[:n], out, settings,
                                hess, W=W, tolerance=tol, rigid=rigid, log=log,
                                offsets=offsets)
    return res, pts, read_geometric_steps(out / "geometric_opt.log")


def surrogate_ts(name):
    return load_surrogate_files(name)[1]


def subspace(name, alpha):
    return build_subspace(*load_surrogate_files(name), alpha)


def check_exact(tmp_path, seg, res, pts, log):
    assert not res.notes and res.converged and seg.converged
    assert max(pts.deviations) < 1e-9
    same_steps(seg.steps(), log)
    assert np.abs(np.loadtxt(tmp_path / "out" / "final_bofill_hessian_cart.txt") - seg.H_final_bohr).max() < 1e-9


COPE = {"cope_d3": (1e-1, "none"), "cope_d13": (1e-3, "gradient_converged"), "cope_d37": (1e-5, "gradient_converged")}


@pytest.mark.parametrize("name", sorted(COPE))
def test_cope_trs_runs_replay_exactly(tmp_path, name):
    seg, (alpha, cap) = Segment(name), COPE[name]
    out = run_replay(tmp_path, seg, cope_settings(trust_cap=cap), W=subspace("cope", alpha).W,
                     offsets=getattr(seg, "level_offsets", ()))
    check_exact(tmp_path, seg, *out)


@pytest.mark.parametrize("name", sorted(COPE))
def test_cope_coupled_runs_replay_exactly(tmp_path, name):
    """The runs with the full surrogate Hessian, which the ESI compares with."""
    seg = Segment(name + "_coupled")
    out = run_replay(tmp_path, seg, cope_settings(trust_cap=COPE[name][1], omitted_hessian="surrogate"))
    check_exact(tmp_path, seg, *out)


def test_center_energy_correction_is_needed_in_cope_d13(tmp_path):
    """The center energy of the fifth step sits one PNO level away; geomeTRIC would misjudge that step."""
    seg = Segment("cope_d13")
    res, pts, log = run_replay(tmp_path, seg, cope_settings(), W=subspace("cope", 1e-3).W, tol=np.inf)
    assert log[5]["energy"] == pytest.approx(seg.energies[5], abs=1e-9)
    assert log[5]["energy"] - seg.steps()[5]["energy"] == pytest.approx(-seg.level_offsets[0], abs=1e-8)
    assert log[5]["quality"] != pytest.approx(seg.steps()[5]["quality"], abs=1.0)


@pytest.mark.parametrize("name, alpha", [("claisen_d14", 1e-3), ("claisen_d23", 1e-4), ("claisen_d31", 1e-5)])
def test_claisen_trs_runs_replay_exactly_confined(tmp_path, name, alpha):
    seg = Segment(name)
    res, pts, log = run_replay(tmp_path, seg, claisen_settings(), W=subspace("claisen", alpha).W)
    assert not res.notes and res.converged and max(pts.deviations) < 1e-9
    same_steps(seg.steps(), log)


def test_claisen_full_replays_up_to_rigid_body_motion(tmp_path):
    seg = Segment("claisen_full")
    res, pts, log = run_replay(tmp_path, seg, claisen_settings(omitted_hessian="surrogate"),
                               start=surrogate_ts("claisen"), tol=2e-5, rigid=True)
    assert not res.notes and res.converged and len(log) == len(seg.steps())
    assert max(pts.deviations) < 2e-5          # internal geometry; the rigid part is ill-determined
    same_steps(seg.steps(), log, keys=("trust", "grms", "gmax", "energy"))


def test_cope_full_reused_points_match_claimed_geometries(tmp_path):
    seg, early = Segment("cope_full"), Segment("cope_full_uncapped")
    first = Segment("cope_full_first_segment").frames
    grads = early.gradients_bohr
    energies = [s["energy"] for s in early.steps()]
    frames = list(first[:3]) + [first[0]] * (len(grads) - 3)
    res, pts, log = run_replay(tmp_path, seg, cope_settings(trust_cap="none", omitted_hessian="surrogate",
                                                                max_iter=14), grads=grads,
                               start=surrogate_ts("cope"), tol=np.inf, frames=frames, energies=energies)
    same_steps(early.steps(), log)
    assert max(pts.deviations[:3]) < 1e-9
    computed = read_xyz(tmp_path / "out" / "geometric_opt_optim.xyz")[1] * GEOMETRIC_TO_ENGINE
    for k in range(1, 8):
        assert kabsch_rmsd(first[k] if k <= 2 else computed[k], seg.frames[k]) < 3e-5


@pytest.mark.parametrize("name, first", [("cope_d13", 5), ("cope_d37", 4)])
def test_trust_cap_acts_in_the_reported_cope_runs(tmp_path, name, first):
    """Without the cap the trajectory departs from the stored one at the step the ESI states."""
    seg = Segment(name)
    res, pts, log = run_replay(tmp_path, seg, cope_settings(trust_cap="none"), W=subspace("cope", COPE[name][0]).W,
                               offsets=getattr(seg, "level_offsets", ()))
    assert res.notes and f"point {first}:" in res.notes[0]


@pytest.mark.parametrize("name, act", [("cope_d3", None), ("cope_d13", 5), ("cope_d37", 4)])
def test_auto_trust_cap_reproduces_the_reported_cope_runs(tmp_path, name, act):
    """``"auto"`` picks the reported rule: off for d = 3, whose starting gradient is converged."""
    seg, W = Segment(name), subspace("cope", COPE[name][0]).W
    lines = []
    out = run_replay(tmp_path, seg, cope_settings(trust_cap="auto"), W=W,
                     offsets=getattr(seg, "level_offsets", ()), log=lines.append)
    check_exact(tmp_path, seg, *out)
    text = "\n".join(map(str, lines))
    assert ("trust cap: off" in text) == (act is None)
    assert (f"trust cap acts from step {act}:" in text) if act else ("trust cap acts" not in text)


def test_auto_trust_cap_is_on_in_cope_full(tmp_path):
    """The capped reference segment is followed to its end, as with the explicit setting."""
    seg, logs = Segment("cope_full"), []
    for cap in ("gradient_converged", "auto"):
        (tmp_path / cap).mkdir()
        res, pts, log = run_replay(tmp_path / cap, seg, cope_settings(trust_cap=cap, omitted_hessian="surrogate"),
                                   start=surrogate_ts("cope"), tol=1e-4, rigid=True)
        assert res.converged and not res.notes
        logs.append(log)
    same_steps(*logs)


def test_trust_cap_never_bound_in_coupled_cope_d13(tmp_path):
    seg = Segment("cope_d13_coupled")
    res, pts, log = run_replay(tmp_path, seg, cope_settings(trust_cap="none", omitted_hessian="surrogate"))
    assert res.converged and not res.notes
    same_steps(seg.steps(), log)


def test_trust_cap_bound_in_cope_full(tmp_path):
    """Without the cap the reference trajectory departs from the stored one at the eighth step."""
    res, pts, log = run_replay(tmp_path, Segment("cope_full"),
                               cope_settings(trust_cap="none", omitted_hessian="surrogate"),
                               start=surrogate_ts("cope"), tol=1e-4, rigid=True)
    assert res.notes and "point 8" in res.notes[0]


def test_patches_are_removed_after_a_run(tmp_path):
    import geometric.optimize as gopt
    names = ("evaluateStep", "prepareFirstStep", "optimize_step", "UpdateHessian", "calcEnergyForce")
    before = [getattr(gopt.Optimizer, n) for n in names]
    run_replay(tmp_path, Segment("claisen_d23"), claisen_settings(trust_cap="half_drms"),
               W=subspace("claisen", 1e-4).W, tol=np.inf)
    assert [getattr(gopt.Optimizer, n) for n in names] == before


def test_trust_cap_patch_refuses_unknown_geometric_source(monkeypatch):
    import inspect
    monkeypatch.setattr(inspect, "getsource", lambda f: "def evaluateStep(self):\n    pass\n")
    with pytest.raises(RuntimeError, match="has changed"):
        tric.patch_trust_cap("gradient_converged", log=lambda *a: None)


def test_refuses_to_overwrite_its_own_initial_hessian(tmp_path):
    from trs.subspace import full_space_basis
    x = np.array([[0.0, 0.0, 0.117], [0.0, 0.757, -0.469], [0.0, -0.757, -0.469]])
    H = np.eye(9)
    W, lam = full_space_basis(x, H)
    same = tmp_path / "final_bofill_hessian_cart.txt"
    np.savetxt(same, np.eye(9))
    import geometric.optimize as gopt
    before = gopt.Optimizer.evaluateStep
    with pytest.raises(ValueError, match="must differ"):
        tric.optimize(x, ["O", "H", "H"], W, lam, H, lambda y: (np.zeros(W.shape[1]), 0.0), str(tmp_path),
                      settings=tric.TricSettings(trust_cap="gradient_converged"), engine=object(),
                      initial_hessian_bohr_file=str(same), log=lambda *a: None)
    assert gopt.Optimizer.evaluateStep is before   # the trust-cap patch was undone


def test_unresolved_gradient_stops_before_the_optimizer_and_restarts(tmp_path, rng):
    """The run ends with the exception, the Hessian on file is that of the last good step, geomeTRIC is
    restored, and a rerun returns to the same geometry and finishes."""
    import geometric.optimize as gopt
    from trs.fd import UnresolvedJump, error_dependent_steps
    from trs.gradient import SubspaceGradient
    from trs.subspace import full_space_basis

    x0 = np.array([[0.0, 0, 0], [1.4, 0, 0], [2.0, 1.2, 0.2], [-0.5, 1.0, 0.4]])
    Q = full_space_basis(x0, np.eye(12))[0]
    H = Q @ np.diag([-0.4, 0.5, 0.8, 1.0, 1.5, 2.0]) @ Q.T
    W, lam = full_space_basis(x0, H)
    target = x0.ravel() + W @ (0.05 * rng.choice([-1, 1], size=6))
    energy = lambda x: float(-10 + 0.5 * (x.ravel() - target) @ H @ (x.ravel() - target))
    methods = {k: getattr(gopt.Optimizer, k) for k in ("evaluateStep", "UpdateHessian", "optimize_step", "calcEnergyForce")}
    hess = tmp_path / "final_bofill_hessian_cart.txt"

    def run(broken):
        asked, on_file = [], []

        def evaluate(symbols, geoms, iteration, base_dir, with_center):
            asked.append(geoms[-1].copy())
            on_file.append(hess.read_text() if hess.exists() else None)
            E = {i: energy(g) for i, g in enumerate(geoms)}
            if broken and iteration == 2:
                E.update({2 * k: E[2 * k] + 3e-5 * (k + 1) ** 1.5 for k in range(6)})
            return E
        grad = SubspaceGradient(["C", "C", "O", "H"], W, error_dependent_steps(lam), lam, evaluate, log=lambda *a: None)
        go = lambda: tric.optimize(x0, ["C", "C", "O", "H"], W, lam, H, grad, str(tmp_path), log=lambda *a: None)
        if broken:
            with pytest.raises(UnresolvedJump, match="iteration 2"):
                go()
            assert hess.read_text() == on_file[-1]              # no update after the failed gradient
            assert len(read_trajectory(tmp_path / "trajectory_target_energies.xyz")[1]) == 2
        else:
            assert go().converged
        assert all(getattr(gopt.Optimizer, k) is f for k, f in methods.items())
        return asked

    first = run(True)
    hess.unlink()
    again = run(False)
    assert len(first) == 3 < len(again) and np.array_equal(np.array(first), np.array(again[:3]))
