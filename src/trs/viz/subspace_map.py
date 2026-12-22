"""Amplitude spectrum of the path PCA and the subspace size it implies."""

import argparse

import numpy as np

from ..geometry import read_xyz
from ..hessian import read_hessian_ang
from ..subspace import align_to_path, fit_path_pca
from ..units import ANG_TO_BOHR
from ..workflow import load_config

ALPHAS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
BETAS = (0.5, 0.1, 0.05, 0.01, 0.005, 0.001, 1e-4)


def stiffness_counts(pca, hessian_ang, alphas=ALPHAS, betas=BETAS):
    """Number of directions per (beta, alpha) with negative curvature or ``|curvature| >= beta``.

    A diagnostic of how soft the retained directions are. The method itself keeps all d(alpha)
    directions; there is no stiffness cutoff.
    """
    counts = np.zeros((len(betas), len(alphas)), int)
    for j, alpha in enumerate(alphas):
        V = pca.components[:pca.dimension(alpha)]
        lam = np.linalg.eigvalsh(V @ hessian_ang @ V.T)
        for i, beta in enumerate(betas):
            counts[i, j] = int(np.sum((lam < 0) | (np.abs(lam) >= beta)))
    return counts


def plot_subspace_map(cfg, out, stiffness=False, alphas=ALPHAS, betas=BETAS):
    """Plot σ_k/σ_1 and d(alpha); with ``stiffness``, add the curvature diagnostic heatmap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = cfg["surrogate"]
    ts = read_xyz(s["ts"])[1][0]
    pca = fit_path_pca(read_xyz(s["path"])[1], ts)
    fig, axes = plt.subplots(1, 3 if stiffness else 2, figsize=(13 if stiffness else 9, 3.6))
    k = np.arange(1, len(pca.sigma) + 1)
    keep = pca.ratios > 1e-10
    axes[0].semilogy(k[keep], pca.ratios[keep], "o-", ms=3)
    axes[0].set(xlabel="component", ylabel="amplitude ratio")
    if cfg.get("alpha"):
        axes[0].axhline(cfg["alpha"], color="0.5", ls="--", lw=1)
    d = [pca.dimension(a) for a in alphas]
    axes[1].semilogx(alphas, d, "o-")
    axes[1].invert_xaxis()
    axes[1].set(xlabel="threshold α", ylabel="directions d")
    for a, n in zip(alphas, d):
        axes[1].annotate(str(n), (a, n), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    if stiffness:
        U = align_to_path(ts, pca)[0]
        from ..hessian import rotate_hessian
        H = rotate_hessian(read_hessian_ang(s["hessian"], cfg.get("ang_to_bohr", ANG_TO_BOHR)), U)
        grid = stiffness_counts(pca, H, alphas, betas)
        axes[2].imshow(grid, aspect="auto", cmap="viridis")
        for (i, j), v in np.ndenumerate(grid):
            axes[2].text(j, i, v, ha="center", va="center", fontsize=8,
                         color="white" if v < 0.6 * grid.max() else "black")
        axes[2].set_xticks(range(len(alphas)), [f"{a:.0e}" for a in alphas], fontsize=8)
        axes[2].set_yticks(range(len(betas)), [f"{b:g}" for b in betas])
        axes[2].set(xlabel="threshold α", ylabel="curvature floor (Ha/Å²)", title="curvature diagnostic")
    fig.suptitle(cfg.get("name", "surrogate path"))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="Path amplitude spectrum and subspace size")
    p.add_argument("config", help="configuration file (config.py)")
    p.add_argument("--stiffness", action="store_true", help="add the curvature diagnostic heatmap")
    p.add_argument("-o", "--out", default="subspace_map.png")
    a = p.parse_args(argv)
    plot_subspace_map(load_config(a.config), a.out, stiffness=a.stiffness)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
