"""One TRS optimization from a configuration dictionary.

Keys (see ``examples/*/config.py`` for every reported run):

``surrogate``
    ``path`` (IRC or NEB trajectory, XYZ), ``ts`` (surrogate TS, XYZ) and
    ``hessian`` (ORCA ``.hess`` at the TS).
``alpha``
    Amplitude-ratio threshold; ``None`` for the full-dimensional reference.
``basis``
    ``"pca"`` (the TRS, default) or ``"hessian"`` (lowest surrogate Hessian
    modes, a control).
``steps``
    ``"error_dependent"`` or ``"fixed"`` (0.005 a₀).
``ang_to_bohr``
    Optional; :data:`trs.units.LEGACY_ANG_TO_BOHR` reproduces the reported runs.
``backend``
    ``{"name": "orca" | "molpro" | "pyscf", ...backend fields}``.
``execution``
    ``{"mode": "slurm" | "local", "warm_start": bool, "slurm": {...}, ...}``.
``optimizer``
    ``"cartesian"`` or ``"tric"``; ``settings`` holds the fields of
    :class:`~trs.optimizers.cartesian.CartesianSettings` or
    :class:`~trs.optimizers.tric.TricSettings`.
``output_dir``
    Run directory.
"""

import csv
import os
import runpy
import sys

import numpy as np

from .backends import make_backend
from .execution import StencilEvaluator
from .fd import ScreenSettings, error_dependent_steps, fixed_step
from .geometry import read_xyz, write_xyz
from .gradient import SubspaceGradient
from .hessian import read_hessian_ang
from .slurm import SlurmSettings
from .subspace import build_subspace, full_space_basis
from .units import ANG_TO_BOHR


def load_surrogate(cfg):
    s = cfg["surrogate"]
    symbols, ts, _ = read_xyz(s["ts"])
    H = read_hessian_ang(s["hessian"], cfg.get("ang_to_bohr", ANG_TO_BOHR))
    if cfg.get("alpha") is None:
        W, lam = full_space_basis(ts[0], H)
        return symbols, ts[0], W, lam, H
    _, path, _ = read_xyz(s["path"])
    sub = build_subspace(path, ts[0], H, cfg["alpha"], basis=cfg.get("basis", "pca"))
    return symbols, sub.start, sub.W, sub.curvatures, sub.hessian


def write_history(path, history):
    """Per-iteration table of a Cartesian run, read by :mod:`trs.viz.convergence`."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["iteration", "energy_Ha", "grad_norm_Ha_per_Ang", "step_norm_Ang", "trust_Ang",
                    "accepted"])
        for h in history:
            w.writerow([h["iteration"], f"{h['energy']:.12f}", f"{np.linalg.norm(h['g']):.8e}",
                        f"{np.linalg.norm(h['dx']):.8e}", f"{h['trust']:.8f}", int(h["accepted"])])


def run(cfg, log=print):
    out = os.path.abspath(cfg["output_dir"])
    os.makedirs(out, exist_ok=True)
    symbols, start, W, lam, H = load_surrogate(cfg)
    log(f"[trs] {cfg.get('name', 'run')}: {len(symbols)} atoms, d = {W.shape[1]}, "
        f"{2 * W.shape[1] + 1} single points per gradient")
    a2b = cfg.get("ang_to_bohr", ANG_TO_BOHR)
    if cfg.get("steps", "error_dependent") == "error_dependent":
        steps = error_dependent_steps(lam, ang_to_bohr=a2b)
    else:
        steps = np.full(W.shape[1], fixed_step(a2b))
    settings = {"ang_to_bohr": a2b, **cfg.get("settings", {})}
    if cfg.get("alpha") is None and cfg["optimizer"] == "tric":
        settings.setdefault("omitted_hessian", "surrogate")   # nothing is omitted in full space
    backend_cfg = dict(cfg["backend"])
    backend = make_backend(backend_cfg.pop("name"), **backend_cfg)
    ex = dict(cfg.get("execution", {}))
    slurm = SlurmSettings(**ex.pop("slurm", {}))
    evaluator = StencilEvaluator(backend, slurm=slurm, log=log, **ex)
    screen = ScreenSettings(**cfg.get("screen", {}))
    grad = SubspaceGradient(symbols, W, steps, lam, evaluator.evaluate, base_dir=out, screen=screen, log=log)
    write_xyz(os.path.join(out, "start.xyz"), symbols, start)

    if cfg["optimizer"] == "cartesian":
        from .optimizers.cartesian import CartesianSettings, optimize
        res = optimize(start, W, np.diag(lam), grad, CartesianSettings(**settings), log=log)
        write_history(os.path.join(out, "history.csv"), res.history)
        write_xyz(os.path.join(out, "final.xyz"), symbols, res.geometry,
                  comments=[f"energy={res.history[-1]['energy']:.12f}"])
        log(f"[trs] {res.stop_reason}; {grad.n_evaluations} single points")
        return res
    if cfg["optimizer"] == "tric":
        from .optimizers.tric import TricSettings, optimize
        res = optimize(start, symbols, W, lam, H, grad, out, TricSettings(**settings), log=log)
        log(f"[trs] converged = {res.converged}; {grad.n_evaluations} single points")
        return res
    raise ValueError(f"optimizer must be 'cartesian' or 'tric', not {cfg['optimizer']!r}")


def load_config(path):
    """The ``CONFIG`` of a configuration file, with its paths made absolute."""
    path = os.path.abspath(path)
    cfg = runpy.run_path(path)["CONFIG"]
    here = os.path.dirname(path)
    for key in ("path", "ts", "hessian"):
        if key in cfg["surrogate"]:
            cfg["surrogate"][key] = os.path.join(here, cfg["surrogate"][key])
    cfg["output_dir"] = os.path.join(here, cfg.get("output_dir", "run"))
    return cfg


def main(argv=None):
    """``python -m trs.workflow examples/cope_d13/config.py``"""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        raise SystemExit("usage: python -m trs.workflow path/to/config.py")
    run(load_config(argv[0]))


if __name__ == "__main__":
    main()
