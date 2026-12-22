"""Convergence plots from ``geometric_opt.log`` (geomeTRIC runs) or ``history.csv`` (Cartesian runs)."""

import argparse
import csv
import os

import numpy as np

from ..replay import read_geometric_steps

def read_history(run_dir):
    """``(kind, {name: array}, thresholds)`` of a run directory.

    The thresholds are the :class:`~trs.optimizers.tric.TricSettings` defaults; pass others to
    :func:`plot_convergence` for a run that used different ones.
    """
    log = os.path.join(run_dir, "geometric_opt.log")
    if not os.path.exists(log):
        log = os.path.join(run_dir, "geometric_run", "geometric_opt.log")   # layout of the data archive
    if os.path.exists(log):
        steps = read_geometric_steps(log)
        keys = ("grms", "gmax", "drms", "dmax", "energy", "trust")
        data = {k: np.array([s.get(k, np.nan) for s in steps], float) for k in keys}
        from ..optimizers.tric import TricSettings
        s = TricSettings()
        return "tric", data, dict(grms=s.grad_rms, gmax=s.grad_max, drms=s.disp_rms, dmax=s.disp_max)
    table = os.path.join(run_dir, "history.csv")
    if not os.path.exists(table):
        raise FileNotFoundError(f"no geometric_opt.log or history.csv in {run_dir}")
    with open(table) as fh:
        rows = list(csv.DictReader(fh))
    names = {"gradient norm (Ha/Å)": "grad_norm_Ha_per_Ang", "step norm (Å)": "step_norm_Ang",
             "energy": "energy_Ha", "trust": "trust_Ang"}
    return "cartesian", {k: np.array([float(r[v]) for r in rows]) for k, v in names.items()}, {}


def plot_convergence(run_dir, out=None, thresholds=None):
    """Plot one run; ``thresholds`` overrides the dashed reference lines. Returns the file written."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kind, data, defaults = read_history(run_dir)
    lines = {**defaults, **(thresholds or {})}
    n = len(data["energy"])
    if kind == "tric":
        panels = [("grms", "RMS gradient (Ha/a0)"), ("gmax", "max gradient (Ha/a0)"),
                  ("drms", "RMS step (Å)"), ("dmax", "max step (Å)")]
    else:
        panels = [("gradient norm (Ha/Å)", "gradient norm (Ha/Å)"), ("step norm (Å)", "step norm (Å)")]
    panels += [("energy", "energy − final (Ha)"), ("trust", "trust radius")]
    fig, axes = plt.subplots(len(panels) // 2, 2, figsize=(8, 1.4 * len(panels)), squeeze=False)
    for ax, (key, label) in zip(axes.ravel(), panels):
        y = data[key] - data[key][-1] if key == "energy" else data[key]
        ax.plot(range(n), y, "o-", ms=3)
        if key not in ("energy", "trust"):
            ax.set_yscale("log")
        if key in lines:
            ax.axhline(lines[key], color="0.5", ls="--", lw=1)
        ax.set(xlabel="iteration", ylabel=label)
    fig.tight_layout()
    out = out or os.path.join(run_dir, "convergence.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Convergence plot of an optimization run")
    p.add_argument("run_dir", nargs="+")
    p.add_argument("-o", "--out", help="output file (single run only); default <run_dir>/convergence.png")
    a = p.parse_args(argv)
    if a.out and len(a.run_dir) > 1:
        p.error("-o takes a single run directory")
    for d in a.run_dir:
        print(f"wrote {plot_convergence(d, a.out)}")


if __name__ == "__main__":
    main()
