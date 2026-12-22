"""Finite-difference gradients along fixed directions, with the local-correlation screen.

Stencil layout (shared with every backend and with the on-disk ``sp_NNNN``
directories): index ``2k`` is ``x + h_k w_k``, index ``2k + 1`` is
``x - h_k w_k`` and index ``2d`` is the undisplaced center.
"""

from dataclasses import dataclass, field

import numpy as np

from .units import ANG_TO_BOHR

FIXED_STEP_ANG = 0.005 / ANG_TO_BOHR
"""Fixed central-difference step, 0.005 a₀ in Å (the Cartesian cyclobutene runs)."""


def fixed_step(ang_to_bohr=ANG_TO_BOHR):
    """The fixed step of 0.005 a₀ in Å."""
    return 0.005 / ang_to_bohr


def error_dependent_steps(curvatures_ang, energy_noise=1e-9, s0_bohr=0.1, ang_to_bohr=ANG_TO_BOHR):
    """Mass-free error-dependent steps of Crisci et al., returned in Å.

    ``h_k = (3 δE s₀ / |λ_k|)^(1/3)`` with λ_k converted from Ha/Å² to Ha/a₀²,
    so ``h_k`` comes out in a₀ before the final conversion. A curvature below
    1e-20 Ha/a₀² falls back to 0.1 a₀, as in the reference implementation
    (never reached by the reported runs). Unclamped otherwise.
    """
    lam_bohr = np.abs(np.asarray(curvatures_ang, float)) / ang_to_bohr ** 2
    h_bohr = np.array([(3.0 * energy_noise * s0_bohr / lam) ** (1.0 / 3.0) if lam >= 1e-20 else 0.1
                       for lam in lam_bohr])
    return h_bohr / ang_to_bohr


def stencil_geometries(x, W, steps, with_center=True):
    """Geometries of one central-difference stencil, (n_points, n_atoms, 3) in Å."""
    n_atoms = x.shape[0]
    geoms = []
    for k in range(W.shape[1]):
        w = W[:, k].reshape(n_atoms, 3)
        geoms.append(x + steps[k] * w)
        geoms.append(x - steps[k] * w)
    if with_center:
        geoms.append(x.copy())
    return np.asarray(geoms)


def central_differences(energies, steps):
    """Directional derivatives ``g_k = (E₊ - E₋)/(2h_k)`` in Ha/Å."""
    d = len(steps)
    return np.array([(energies[2 * k] - energies[2 * k + 1]) / (2.0 * steps[k]) for k in range(d)])


@dataclass
class ScreenSettings:
    """Thresholds of the finite-difference consistency screen (ESI values)."""
    enabled: bool = True
    curvature_ratio: float = 150.0   # R_k = |D_k| / (|λ_k| h_k²)
    median_ratio: float = 50.0       # M_k = |D_k| / median_j |D_j|
    warn_fraction: float = 0.10      # warn when more than this fraction is repaired
    plausibility: float = 5.0        # one-sided slope must stay within this multiple of the
                                     # genuine derivative change since the previous gradient


@dataclass
class ScreenResult:
    repairs: dict = field(default_factory=dict)   # {k: (side, R_k, M_k)}; side +1 keeps E₊
    noted: dict = field(default_factory=dict)     # {k: (R_k, M_k)} flagged, central kept
    messages: list = field(default_factory=list)


def screen_triplets(energies, steps, curvatures_ang, g_prev=None, iteration=None,
                    settings=ScreenSettings()):
    """Flag stencil triplets whose three energies do not lie on one smooth surface.

    For a smooth surface ``D_k = E₊ + E₋ - 2E₀ ≈ λ_k h_k²``. A direction is a
    repair candidate only if both ``R_k`` and ``M_k`` exceed their thresholds.
    The surviving half is chosen by two votes that must agree: the smaller
    center-to-displacement energy change, and (from the second gradient on) the
    one-sided slope closer to the previous derivative. The winning slope must
    also stay plausible relative to the derivative changes of the unflagged
    directions. Otherwise the central difference is kept and a message is
    recorded.

    ``energies`` maps stencil index to energy (Ha); index ``2d`` is required.
    ``g_prev`` (Ha/Å) refers to the same fixed directions.
    """
    s = settings
    d = len(steps)
    out = ScreenResult()
    Ec = energies[2 * d]
    D = np.array([energies[2 * k] + energies[2 * k + 1] - 2.0 * Ec for k in range(d)])
    a = np.abs(D)
    med = max(float(np.median(a)), 1e-12)
    R = a / np.maximum(np.abs(curvatures_ang) * steps ** 2, 1e-14)
    M = a / med
    cand = np.where((R > s.curvature_ratio) & (M > s.median_ratio))[0]

    # The median test is blind when most directions are contaminated.
    n_high_R = int((R > s.curvature_ratio).sum())
    if n_high_R > len(cand):
        out.messages.append(
            f"[FD-SCREEN] iter {iteration}: ALARM -- {n_high_R}/{d} directions exceed the "
            f"curvature-ratio threshold but only {len(cand)} pass the median test "
            f"(median|D| = {med:.3e} Ha); this gradient is not trustworthy.")

    plaus = None
    if g_prev is not None and len(cand) < d:
        g_c = central_differences(energies, steps)
        keep = np.setdiff1d(np.arange(d), cand)
        plaus = float(np.max(np.abs(g_c[keep] - g_prev[keep]))) if len(keep) else None

    for k in map(int, cand):
        dEp = energies[2 * k] - Ec
        dEm = energies[2 * k + 1] - Ec
        s_p = dEp / steps[k]
        s_m = -dEm / steps[k]
        vote_a = 1 if abs(dEp) < abs(dEm) else -1
        vote_b = None
        if g_prev is not None:
            vote_b = 1 if abs(s_p - g_prev[k]) < abs(s_m - g_prev[k]) else -1
        if vote_b is not None and vote_a != vote_b:
            out.noted[k] = (float(R[k]), float(M[k]))
            out.messages.append(
                f"[FD-SCREEN] iter {iteration}: direction {k} inconsistent (R={R[k]:.0f}, "
                f"M={M[k]:.0f}) but the surviving half is ambiguous; central difference kept.")
            continue
        s_win = s_p if vote_a > 0 else s_m
        trunc = abs(curvatures_ang[k]) * steps[k] / 2.0
        tol = s.plausibility * max(plaus, trunc) if plaus is not None else None
        if tol is not None and abs(s_win - g_prev[k]) > tol:
            out.noted[k] = (float(R[k]), float(M[k]))
            out.messages.append(
                f"[FD-SCREEN] iter {iteration}: direction {k} inconsistent (R={R[k]:.0f}, "
                f"M={M[k]:.0f}) and neither half is plausible; central difference kept.")
            continue
        out.repairs[k] = (vote_a, float(R[k]), float(M[k]))

    if out.repairs and len(out.repairs) > max(3, s.warn_fraction * d):
        out.messages.append(f"[FD-SCREEN] iter {iteration}: WARNING -- {len(out.repairs)}/{d} "
                            f"directions repaired; inspect this gradient.")
    return out


def assemble_gradient(energies, steps, curvatures_ang=None, g_prev=None, iteration=None,
                      screen=ScreenSettings()):
    """Directional derivatives (Ha/Å) from one stencil, after the screen.

    The screen runs when it is enabled, curvatures are given and the center
    energy is present; repaired directions use the one-sided difference
    against the center. Returns ``(g, E_center, ScreenResult)``.
    """
    d = len(steps)
    g = central_differences(energies, steps)
    Ec = energies.get(2 * d)
    result = ScreenResult()
    if screen.enabled and curvatures_ang is not None and Ec is not None:
        result = screen_triplets(energies, steps, np.asarray(curvatures_ang, float),
                                 g_prev=g_prev, iteration=iteration, settings=screen)
        for k, (side, R_k, M_k) in sorted(result.repairs.items()):
            old = g[k]
            if side > 0:
                g[k] = (energies[2 * k] - Ec) / steps[k]
            else:
                g[k] = (Ec - energies[2 * k + 1]) / steps[k]
            result.messages.append(
                f"[FD-SCREEN] iter {iteration}: direction {k} REPAIRED (R={R_k:.0f}, M={M_k:.0f}); "
                f"kept the {'+' if side > 0 else '-'}h half; g[{k}] {old:+.4e} -> {g[k]:+.4e} Ha/Ang.")
    return g, Ec, result
