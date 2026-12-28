"""Transition-state optimization with geomeTRIC (TRIC coordinates) and subspace gradients.

geomeTRIC receives the energy and the Cartesian projected gradient
``g_d = W g_dir`` (Ha/a₀), builds its own redundant internal coordinates and
takes P-RFO steps with its Bofill-updated internal-coordinate Hessian. Its
steps are not confined to ``x_s + span(W)``.

Two protocol options exist. Their defaults are what a new study should use;
the reported runs set the other values explicitly (``docs/protocol.md``).

``omitted_hessian``
    How the optimizer Hessian treats the space outside ``span(W)``, where no
    gradient information is computed. ``"confined"`` (default; the legacy name
    ``"decoupled"`` is accepted) makes that block a stiff constant ``ε = 0.2
    Ha/Å²``, decoupled from the retained block before every step and after every
    update, so steps stay close to the subspace (the reported Claisen and Cope
    runs). ``"surrogate"`` keeps the full surrogate Hessian, whose couplings let
    steps leave the span (both full-dimensional references, and the Cope runs
    the ESI compares with).

``trust_cap``
    ``"none"`` (default): geomeTRIC's own trust control (the reported Claisen runs).
    ``"auto"`` (the rule of the reported Cope runs): no cap if the starting geometry
    already meets both gradient criteria, ``"gradient_converged"`` otherwise.
    ``"gradient_converged"``: once both gradient criteria hold,
    a good step (quality > 0.75) cannot grow the trust radius beyond the
    RMS-displacement threshold, and caps it there. A step on the trust boundary
    can then fail the maximum-displacement criterion indefinitely.
    ``"half_drms"``: the same trigger with the cap at half the threshold; used
    by no reported run.

When the gradient screen has removed an energy-level offset from a stencil
(``trs.fd.remove_level_offsets``), the center energy can sit on another level
too. :func:`patch_center_energy` takes that jump out of the energy geomeTRIC
judges the step by.
"""

import inspect
import linecache
import os
from dataclasses import dataclass, field

import numpy as np

from ..units import ANG_TO_BOHR

FROZEN_STIFFNESS = 0.2
"""ε of the ``"confined"`` omitted-space Hessian, Ha/Å²."""


@dataclass
class TricSettings:
    trust: float = 0.01                     # Å
    trust_max: float = 0.03                 # Å
    trust_min: float = None                 # Å; default 1e-4 a₀
    max_iter: int = 300
    grad_rms: float = 3.0e-3                # Ha/a₀, RMS of per-atom gradient norms
    grad_max: float = 4.5e-3                # Ha/a₀, largest per-atom gradient norm
    disp_rms: float = 6.35e-4               # Å, RMS of per-atom displacements after alignment
    disp_max: float = 9.53e-4               # Å
    energy: float = 1e-5                    # Ha
    omitted_hessian: str = "confined"       # "confined" | "surrogate"
    trust_cap: str = "none"                 # "none" | "auto" | "gradient_converged" | "half_drms"
    ang_to_bohr: float = ANG_TO_BOHR        # LEGACY_ANG_TO_BOHR reproduces reported runs

    def __post_init__(self):
        if self.omitted_hessian == "decoupled":
            self.omitted_hessian = "confined"
        if self.omitted_hessian not in ("confined", "surrogate"):
            raise ValueError(f"omitted_hessian must be 'confined' or 'surrogate', not {self.omitted_hessian!r}")
        if self.trust_cap not in ("none", "auto", "gradient_converged", "half_drms"):
            raise ValueError(f"unknown trust_cap {self.trust_cap!r}")
        if self.trust_min is None:
            self.trust_min = 1e-4 / self.ang_to_bohr


def tightopt_settings(**overrides):
    """ORCA TightOpt thresholds in geomeTRIC units (the Claisen runs)."""
    a2b = overrides.get("ang_to_bohr", ANG_TO_BOHR)
    base = dict(grad_rms=3.0e-5, grad_max=1.0e-4, disp_rms=6.0e-4 / a2b,
                disp_max=1.0e-3 / a2b, energy=1.0e-6, trust=0.159, trust_max=0.159,
                max_iter=50)
    base.update(overrides)
    return TricSettings(**base)


def initial_hessian_bohr(hessian_ang, W, curvatures, omitted_hessian, ang_to_bohr=ANG_TO_BOHR):
    """Initial Cartesian Hessian handed to geomeTRIC, Ha/a₀²."""
    if omitted_hessian == "surrogate":
        return hessian_ang / ang_to_bohr ** 2
    if omitted_hessian in ("confined", "decoupled"):
        P_omit = np.eye(W.shape[0]) - W @ W.T
        return (W @ np.diag(curvatures) @ W.T + FROZEN_STIFFNESS * P_omit) / ang_to_bohr ** 2
    raise ValueError(f"omitted_hessian must be 'confined' or 'surrogate', not {omitted_hessian!r}")


# ---------------------------------------------------------------------------
# geomeTRIC patches. Each returns a dict of the methods it replaced, so that
# :func:`restore` can undo it; patches are applied for one run only.
# ---------------------------------------------------------------------------

_GOOD_BRANCH = (
    "        elif step_state == StepState.Good:\n"
    "            new_trust = min(params.tmax, np.sqrt(2)*self.trust)\n"
    "            self.trustprint = \"\\x1b[92m+\\x1b[0m\" if new_trust > self.trust else \"=\"\n"
    "            self.trust = new_trust\n")


def _capped_branch(factor):
    cap = "params.Convergence_drms" if factor == 1.0 else f"{factor!r} * params.Convergence_drms"
    return (
        "        elif step_state == StepState.Good:\n"
        "            new_trust = min(params.tmax, np.sqrt(2)*self.trust)\n"
        "            grad_converged = Converged_grms and Converged_gmax\n"
        "            if grad_converged and self._trs_cap_on:\n"
        f"                if new_trust > {cap}: _trs_cap_acts(self)\n"
        f"                new_trust = min(new_trust, {cap})\n"
        "            if new_trust > self.trust: self.trustprint = \"\\x1b[92m+\\x1b[0m\"\n"
        "            elif new_trust < self.trust: self.trustprint = \"\\x1b[91m-\\x1b[0m\"\n"
        "            else: self.trustprint = \"=\"\n"
        "            self.trust = new_trust\n")


def patch_trust_cap(rule, log=print):
    """Install the trust rule ``rule`` (see module docstring) into geomeTRIC.

    ``Optimizer.evaluateStep`` updates the trust radius inline, so its source
    is edited at the one 'Good step' branch and recompiled in geomeTRIC's own
    namespace. Fails loudly if that branch is not found (geomeTRIC changed).
    ``"auto"`` decides once, from the gradient at the starting geometry.
    """
    import geometric.optimize as gopt

    if rule == "none":
        return {}
    factor = {"auto": 1.0, "gradient_converged": 1.0, "half_drms": 0.5}[rule]
    saved = {"evaluateStep": gopt.Optimizer.evaluateStep,
             "prepareFirstStep": gopt.Optimizer.prepareFirstStep}
    src = inspect.getsource(gopt.Optimizer.evaluateStep)
    if _GOOD_BRANCH not in src:
        raise RuntimeError("geomeTRIC Optimizer.evaluateStep has changed; trust-cap patch not applied")
    new_branch = _capped_branch(factor)
    src = src.replace(_GOOD_BRANCH, new_branch, 1).replace(
        "    def evaluateStep(self):", "def _patched_evaluateStep(self):", 1)
    fname = f"<trs_trust_cap:{rule}>"

    def prepare(self):
        saved["prepareFirstStep"](self)
        self._trs_cap_on, self._trs_cap_reported = True, False
        if rule == "auto":
            rms, largest = self.calcGradNorm()
            self._trs_cap_on = not (rms < self.params.Convergence_grms and largest < self.params.Convergence_gmax)
            log("[trs] trust cap: " + ("on once the gradient converges" if self._trs_cap_on else
                                       "off, the starting gradient already meets both criteria"))

    def report(self):
        if not self._trs_cap_reported:
            log(f"[trs] trust cap acts from step {self.Iteration + 1}: both gradient criteria are met, so the "
                f"trust radius is held at {'half ' if factor == 0.5 else ''}the RMS-displacement threshold")
            self._trs_cap_reported = True

    ns = dict(vars(gopt), _trs_cap_acts=report)
    exec(compile(src, fname, "exec"), ns)
    linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
    gopt.Optimizer.evaluateStep = ns["_patched_evaluateStep"]
    if new_branch.strip() not in inspect.getsource(gopt.Optimizer.evaluateStep):
        gopt.Optimizer.evaluateStep = saved["evaluateStep"]
        raise RuntimeError("trust-cap patch could not be verified on the installed method")
    gopt.Optimizer.prepareFirstStep = prepare
    log(f"[trs] geomeTRIC trust rule: {rule}")
    return saved


def patch_confined_hessian(W, eps_bohr):
    """``"confined"`` Hessian: reset the omitted block before each step and after each update."""
    import geometric.optimize as gopt

    P = W @ W.T
    P_omit = np.eye(P.shape[0]) - P
    saved = {"optimize_step": gopt.Optimizer.optimize_step,
             "UpdateHessian": gopt.Optimizer.UpdateHessian}

    def decouple(self):
        if getattr(self, "H", None) is None:
            return
        Hx = self.IC.calcHessCart(self.X, self.G, self.H)
        self.H = self.IC.calcHess(self.X, self.gradx, P @ Hx @ P + eps_bohr * P_omit)

    def optimize_step(self):
        decouple(self)
        return saved["optimize_step"](self)

    def update(self):
        saved["UpdateHessian"](self)
        decouple(self)

    gopt.Optimizer.optimize_step = optimize_step
    gopt.Optimizer.UpdateHessian = update
    return saved


OFFSET_MATCH = 0.20
"""Relative agreement needed to identify an energy change as a known level offset."""


def corrected_energy(energy, previous, expected_change, offsets):
    """``energy`` without a level offset, if the change since ``previous`` shows one.

    The excess over the predicted change must match one of ``offsets`` (Ha,
    magnitudes) to within 20 %; otherwise ``energy`` is returned unchanged.
    """
    excess = energy - previous - expected_change
    hits = [o for o in offsets if abs(abs(excess) - o) <= OFFSET_MATCH * o]
    if not hits:
        return energy
    return energy - np.sign(excess) * min(hits, key=lambda o: abs(abs(excess) - o))


def patch_center_energy(gradient, log=print):
    """Take level offsets measured by ``gradient`` out of the energy geomeTRIC uses.

    The trajectory file keeps the calculated energies.
    """
    import geometric.optimize as gopt

    saved = {"calcEnergyForce": gopt.Optimizer.calcEnergyForce}

    def calc_energy_force(self):
        saved["calcEnergyForce"](self)
        if self.Iteration == 0:
            return
        raw = float(self.E)
        energy = corrected_energy(raw, float(self.Eprev), float(self.expect), gradient.offsets)
        if energy != raw:
            self.E = energy
            self.progress.qm_energies[-1] = energy
            self.progress.comms[-1] = "Iteration %i Energy % .8f" % (self.Iteration, energy)
            log(f"[trs] step {self.Iteration}: level offset {raw - energy:+.3e} Ha removed from the energy "
                f"({raw:.10f} -> {energy:.10f} Ha)")

    gopt.Optimizer.calcEnergyForce = calc_energy_force
    return saved


def patch_hessian_autosave(path):
    """Write the Cartesian Bofill Hessian (Ha/a₀²) to ``path`` after every iteration.

    On the terminating iteration geomeTRIC has not yet applied that
    iteration's update, so it is applied first (as geomeTRIC's own
    ``write_cart_hess`` does on convergence).
    """
    import geometric.optimize as gopt

    saved = {"evaluateStep": gopt.Optimizer.evaluateStep}

    def evaluate_step(self):
        saved["evaluateStep"](self)
        if self.state in (gopt.OPT_STATE.CONVERGED, gopt.OPT_STATE.FAILED):
            self.UpdateHessian()
        np.savetxt(path, self.IC.calcHessCart(self.X, self.G, self.H), fmt="% 14.10f")

    gopt.Optimizer.evaluateStep = evaluate_step
    return saved


def restore(*saved_dicts):
    """Undo patches, most recent first."""
    import geometric.optimize as gopt

    for saved in reversed(saved_dicts):
        for name, fn in saved.items():
            setattr(gopt.Optimizer, name, fn)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

def make_engine(molecule, symbols, W, gradient, output_dir, log=print, ang_to_bohr=ANG_TO_BOHR):
    """geomeTRIC engine that returns ``W g_dir`` from finite differences.

    ``gradient(x_ang)`` returns ``(g_dir (Ha/Å), energy (Ha))``, e.g. a
    :class:`trs.gradient.SubspaceGradient`. The Cartesian gradient is
    reconstructed with the Gram-matrix formula ``W (WᵀW)⁻¹ g_dir``, identical
    to ``W g_dir`` for an orthonormal ``W`` (checked at construction).
    """
    import geometric.engine

    gram = W.T @ W
    off = float(np.max(np.abs(gram - np.eye(gram.shape[0]))))
    if off > 1e-8:
        raise ValueError(f"W is not orthonormal (max|WᵀW - I| = {off:.2e})")
    log(f"[trs] W orthonormality check passed (max|W^T W - I| = {off:.1e})")
    gram_inv = np.linalg.inv(gram)
    n_atoms = len(symbols)
    traj_path = os.path.join(output_dir, "trajectory_target_energies.xyz")
    open(traj_path, "w").close()

    class SubspaceFDEngine(geometric.engine.Engine):
        def __init__(self, mol):
            super().__init__(mol)
            self.n_calls = 0

        def calc_new(self, coords, dirname):
            x = (coords / ang_to_bohr).reshape(n_atoms, 3)
            g_dir, energy = gradient(x)
            g_bohr = (W @ (gram_inv @ g_dir)) / ang_to_bohr
            self.n_calls += 1
            log(f"[GRAD iter={self.n_calls}] " + " ".join(f"{v:.10e}" for v in g_bohr))
            with open(traj_path, "a") as fh:
                fh.write(f"{n_atoms}\nenergy={energy:.10f}; target-level energy\n")
                for s, p in zip(symbols, x):
                    fh.write(f"  {s:<3}  {p[0]:>16.10f}  {p[1]:>16.10f}  {p[2]:>16.10f}\n")
            return {"energy": float(energy), "gradient": g_bohr}

    return SubspaceFDEngine(molecule)


@dataclass
class TricResult:
    converged: bool
    n_gradients: int
    output_dir: str
    notes: list = field(default_factory=list)


def optimize(start, symbols, W, curvatures, hessian_ang, gradient, output_dir,
             settings=None, engine=None, initial_hessian_bohr_file=None, log=print):
    """Run geomeTRIC from ``start`` (n_atoms, 3, Å) with the given protocol settings.

    ``hessian_ang`` is the surrogate Hessian in the frame of ``start``. Writes
    ``initial_hessian_cart_bohr.txt``, ``final_bofill_hessian_cart.txt``,
    ``geometric_opt.log``/``_optim.xyz`` and the target-energy trajectory to
    ``output_dir``. ``engine`` overrides the finite-difference engine and
    ``initial_hessian_bohr_file`` the initial Hessian (both for replays).
    """
    import geometric.molecule
    import geometric.optimize
    from geometric.errors import GeomOptNotConvergedError

    from ..geometry import write_xyz

    s = settings or TricSettings()
    if s.omitted_hessian == "confined" and W.shape[1] == 0:
        raise ValueError("omitted_hessian='confined' needs the subspace directions W")
    os.makedirs(output_dir, exist_ok=True)
    start_xyz = os.path.join(output_dir, "start.xyz")
    write_xyz(start_xyz, symbols, start)
    hess_txt = initial_hessian_bohr_file
    if hess_txt is None:
        hess_txt = os.path.join(output_dir, "initial_hessian_cart_bohr.txt")
        np.savetxt(hess_txt, initial_hessian_bohr(hessian_ang, W, curvatures, s.omitted_hessian,
                                                  s.ang_to_bohr))
    molecule = geometric.molecule.Molecule(start_xyz)
    if engine is None:
        engine = make_engine(molecule, symbols, W, gradient, output_dir, log=log,
                             ang_to_bohr=s.ang_to_bohr)

    patches = [patch_trust_cap(s.trust_cap, log=log)]
    if s.omitted_hessian == "confined":
        patches.append(patch_confined_hessian(W, FROZEN_STIFFNESS / s.ang_to_bohr ** 2))
    final_hess = os.path.join(output_dir, "final_bofill_hessian_cart.txt")
    if os.path.abspath(hess_txt) == os.path.abspath(final_hess):
        # The autosave would overwrite the run's own starting Hessian.
        restore(*patches)
        raise ValueError("initial_hessian_bohr_file must differ from the final-Hessian output; copy it first")
    patches.append(patch_hessian_autosave(final_hess))
    if hasattr(gradient, "offsets"):
        patches.append(patch_center_energy(gradient, log=log))
    converged = True
    try:
        geometric.optimize.run_optimizer(
            customengine=engine, input=start_xyz, prefix=os.path.join(output_dir, "geometric_opt"),
            transition=True, hessian=f"file:{hess_txt}", maxiter=s.max_iter,
            trust=s.trust, tmax=s.trust_max, tmin=s.trust_min,
            convergence_grms=s.grad_rms, convergence_gmax=s.grad_max,
            convergence_drms=s.disp_rms, convergence_dmax=s.disp_max,
            convergence_energy=s.energy, verbose=1, write_cart_hess=final_hess)
    except GeomOptNotConvergedError:
        converged = False
    finally:
        restore(*patches)
    return TricResult(converged=converged, n_gradients=getattr(engine, "n_calls", 0),
                      output_dir=output_dir)
