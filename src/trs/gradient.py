"""Projected gradients from finite differences along the fixed directions W."""

from dataclasses import dataclass, field

import numpy as np

from .fd import ScreenSettings, assemble_gradient, stencil_geometries


@dataclass
class SubspaceGradient:
    """Central-difference gradient along the columns of ``W``.

    ``steps`` (Å) and ``curvatures`` (Ha/Å²) are fixed for the whole run: the
    stencil never depends on the optimizer Hessian. ``evaluate`` maps
    ``(symbols, geoms, iteration, base_dir, with_center)`` to ``{index: energy}``,
    e.g. :meth:`trs.execution.StencilEvaluator.evaluate` or a replay.

    Calling the object with a geometry (Å) returns ``(g_dir, E_center)``:
    directional derivatives in Ha/Å and the center energy in Ha. ``offsets``
    holds the energy-level offsets (Ha) last removed from a stencil; the
    geomeTRIC driver uses them to recognize a jump of the center energy.
    """
    symbols: list
    W: np.ndarray
    steps: np.ndarray
    curvatures: np.ndarray
    evaluate: object
    base_dir: str = "."
    screen: ScreenSettings = field(default_factory=ScreenSettings)
    log: object = print
    iteration: int = 0
    n_evaluations: int = 0
    g_prev: np.ndarray = None
    history: list = field(default_factory=list)
    offsets: list = field(default_factory=list)

    @property
    def points_per_gradient(self):
        return 2 * self.W.shape[1] + 1

    def __call__(self, x):
        geoms = stencil_geometries(x, self.W, self.steps, with_center=True)
        energies = self.evaluate(self.symbols, geoms, self.iteration, self.base_dir, True)
        g, Ec, screen = assemble_gradient(energies, self.steps, self.curvatures,
                                          g_prev=self.g_prev, iteration=self.iteration,
                                          screen=self.screen)
        for msg in screen.messages:
            self.log("  " + msg)
        if screen.offsets:
            self.offsets = [abs(o) for o in screen.offsets]
        self.history.append(dict(iteration=self.iteration, x=x.copy(), energies=energies,
                                 g=g.copy(), repairs=dict(screen.repairs),
                                 offsets=list(screen.offsets)))
        self.g_prev = g.copy()
        self.iteration += 1
        self.n_evaluations += len(geoms)
        return g, Ec

    def cartesian(self, g_dir):
        """Cartesian projected gradient ``W g_dir`` (Ha/Å)."""
        return self.W @ g_dir
