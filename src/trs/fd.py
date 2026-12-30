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


def error_dependent_steps(curvatures_ang, energy_noise=1e-9, s0_bohr=0.1, ang_to_bohr=ANG_TO_BOHR,
                          max_step_bohr=0.1):
    """Mass-free error-dependent steps of Crisci et al., returned in Å.

    ``h_k = (3 δE s₀ / |λ_k|)^(1/3)`` with λ_k converted from Ha/Å² to Ha/a₀²,
    so ``h_k`` comes out in a₀ before the final conversion. Steps are limited to
    ``max_step_bohr``, which matters only for very soft directions (|λ| below
    3e-7 Ha/a₀² with the defaults). The largest step of the reported runs is 0.022 a₀.
    """
    lam_bohr = np.abs(np.asarray(curvatures_ang, float)) / ang_to_bohr ** 2
    h_bohr = np.array([min((3.0 * energy_noise * s0_bohr / lam) ** (1.0 / 3.0), max_step_bohr) if lam >= 1e-20
                       else max_step_bohr for lam in lam_bohr])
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
    levels: bool = True              # assign the energies to levels (:func:`remove_level_offsets`)
    offset_derivative: str = "one_sided"  # derivative where one half is offset: "one_sided" (from the
                                     # other half, as in the reported runs) or "subtract" (central
                                     # difference after subtracting the measured offset)
    residual: float = 5.0e-6         # Ha, allowed |D_k - λ_k h_k²| (or half of |λ_k| h_k², if larger)
    level_tolerance: float = 1.0e-5  # Ha, largest distance of a point from its level
    validate: bool = True            # check HF energies and pair counts if the backend reports them
    opposite: float = 3.0e-5         # Ha, unexplained (E₊ - E₋)/2 that triggers the level assignment
                                     # when the pair counts of both halves changed


@dataclass
class ScreenResult:
    repairs: dict = field(default_factory=dict)   # {k: (side, R_k, M_k)}; side +1 keeps E₊
    noted: dict = field(default_factory=dict)     # {k: (R_k, M_k)} flagged, central kept
    messages: list = field(default_factory=list)
    offsets: list = field(default_factory=list)   # level offsets (Ha) measured on two or more points


class UnresolvedJump(RuntimeError):
    """A stencil holds an energy jump that cannot be assigned; its gradient must not be used."""


class _DifferentOffsets(UnresolvedJump):
    """Both halves of a direction are offset, by different amounts: no one-sided difference is valid."""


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


def residual_limits(steps, curvatures_ang, settings=ScreenSettings()):
    """Largest ``|D_k - λ_k h_k²|`` (Ha) still taken as smooth, per direction."""
    return np.maximum(settings.residual, 0.5 * np.abs(curvatures_ang) * steps ** 2)


def _assign_levels(x, limits, tol):
    """Offsets of the levels in ``x`` (d, 2), the displaced-minus-center energies.

    ``x`` has the expected first- and second-order changes removed already, so
    a smooth stencil is zero everywhere. Returns ``(y, jumped, offsets,
    single)``: ``y`` is ``x`` without the offsets, ``offsets`` those seen on two
    or more points and ``single`` that of a level seen once. Raises
    :class:`UnresolvedJump`.
    """
    v = np.sort(x.ravel())
    groups = np.split(v, np.where(np.diff(v) > tol)[0] + 1)
    if any(np.ptp(q) > 2 * tol for q in groups):
        raise UnresolvedJump("the energy levels are not separated")
    center = np.array([np.median(q) for q in groups])
    size = np.array([len(q) for q in groups])
    own = np.abs(center) < tol                     # the level of the stencil center
    if own.sum() > 1:
        raise UnresolvedJump("two levels lie near the center energy")
    level = np.abs(x[:, :, None] - center).argmin(axis=2)
    jumped = ~own[level]
    single = jumped & (size[level] == 1)
    if single.sum() > 1:
        raise UnresolvedJump(f"{single.sum()} points lie on levels seen only once")

    # An offset is measured where the other half of the pair is on the center's
    # level: the first-order terms cancel in the sum of the two halves.
    offset = np.zeros(len(center))
    for i in np.where(~own & (size > 1))[0]:
        sums = [x[k, side] + x[k, 1 - side] for k, side in zip(*np.where(level == i))
                if not jumped[k, 1 - side]]
        offset[i] = np.median(sums) if sums else center[i]
    y = x - offset[level]
    offsets, seen_once = [float(o) for o in offset if o], []
    for k, side in zip(*np.where(single)):         # seen once: fixed by the known curvature
        seen_once.append(float(x[k, side] + y[k, 1 - side]))
        y[k, side] = -y[k, 1 - side]
    if np.abs(y).max() > tol:
        raise UnresolvedJump(f"a point lies {np.abs(y).max():.1e} Ha from its level")
    if np.any(np.abs(y.sum(axis=1)) > limits):
        raise UnresolvedJump(f"second differences remain off by up to {np.abs(y.sum(axis=1)).max():.1e} Ha")
    return y, jumped, offsets, seen_once


def remove_level_offsets(energies, steps, curvatures_ang, g_prev=None, settings=ScreenSettings()):
    """Derivatives of a stencil whose energies lie on different levels.

    A change in the PNO pair classification shifts the correlation energy by a
    nearly constant amount (about 1.6e-4 Ha in the Cope runs). Each displaced
    point is assigned to a level relative to the center, and the offset of every
    other level is measured from the second differences. Unlike the median
    test of :func:`screen_triplets`, this works when most directions jumped.

    With ``settings.offset_derivative = "one_sided"``, a direction with one
    offset half is differentiated from the center and the other half. Where both
    halves have the same offset, it cancels and the central difference is kept;
    two different offsets raise :class:`UnresolvedJump`. With ``"subtract"``, the
    central difference is taken after subtracting the measured offsets, which
    also covers that last case but carries the scatter of the offsets (about
    1e-6 Ha) into the derivative.

    A displaced energy also contains the slope ``±g_k h_k``. The slope is
    first taken as zero, which suffices near a stationary point, and then as
    ``g_prev``. Returns ``(g, info)`` with the stencil indices of the offset
    points (``points``), the number of directions with zero, one and two jumped
    halves (``halves``), the ``offsets`` in Ha and the
    offset of a level seen only once (``single``). Raises
    :class:`UnresolvedJump` if any point cannot be assigned.
    """
    s, h = settings, np.asarray(steps, float)
    if s.offset_derivative not in ("one_sided", "subtract"):
        raise ValueError(f"offset_derivative must be 'one_sided' or 'subtract', not {s.offset_derivative!r}")
    d = len(h)
    curv = np.asarray(curvatures_ang, float) * h ** 2
    x = np.array([[energies[2 * k] - energies[2 * d], energies[2 * k + 1] - energies[2 * d]]
                  for k in range(d)]) - 0.5 * curv[:, None]
    limits = residual_limits(h, curvatures_ang, s)
    failure = None
    for slope in [np.zeros(d)] + ([np.asarray(g_prev, float)] if g_prev is not None else []):
        shift = np.stack([slope * h, -slope * h], axis=1)
        try:
            y, jumped, offsets, single = _assign_levels(x - shift, limits, s.level_tolerance)
            if s.offset_derivative == "one_sided":
                apart = np.abs((x - shift)[:, 0] - (x - shift)[:, 1]) > 2 * s.level_tolerance
                bad = [int(k) for k in np.where(jumped.all(axis=1) & apart)[0]]
                if bad:
                    raise _DifferentOffsets(f"the two halves of directions {bad} have different offsets; "
                                            "offset_derivative='subtract' covers this case")
        except UnresolvedJump as exc:
            if failure is None or isinstance(exc, _DifferentOffsets):
                failure = exc
            continue
        g = central_differences(energies, h)
        moved = jumped.any(axis=1)
        n = jumped.sum(axis=1)
        if s.offset_derivative == "subtract":
            g[moved] = (slope + (y[:, 0] - y[:, 1]) / (2.0 * h))[moved]
        else:
            Ec = energies[2 * d]
            for k in np.where(n == 1)[0]:
                g[k] = (Ec - energies[2 * k + 1]) / h[k] if jumped[k, 0] else (energies[2 * k] - Ec) / h[k]
        points = [int(2 * k + side) for k, side in zip(*np.where(jumped))]
        return g, dict(points=points, halves=[int((n == i).sum()) for i in range(3)], offsets=offsets, single=single,
                       directions=[int(k) for k in np.where(moved)[0]])
    raise failure


def _both_halves_moved(energies, k, d):
    """True if both displaced points of direction ``k`` left the center's level.

    A one-sided difference is then wrong on either side. After a single jump
    the other half stays close to the center energy.
    """
    plus, minus = energies[2 * k] - energies[2 * d], energies[2 * k + 1] - energies[2 * d]
    return plus * minus > 0 and min(abs(plus), abs(minus)) > 0.25 * abs(plus + minus)


def _read_diagnostics(diagnostics, d):
    """Arrays ``(hf, pairs)`` over the stencil, or None if the backend reports nothing."""
    if not diagnostics:
        return None
    rows = [diagnostics.get(i) or {} for i in range(2 * d + 1)]
    missing = [i for i, r in enumerate(rows) if r.get("hf") is None or r.get("pairs") is None]
    if missing:
        raise UnresolvedJump(f"Hartree-Fock energy or pair counts missing for points {missing}.")
    return np.array([r["hf"] for r in rows], float), np.array([r["pairs"] for r in rows], int)


def _check_hartree_fock(hf, steps, curvatures_ang, settings):
    """A level offset is a pure correlation effect, so the HF energy must be smooth."""
    d = len(steps)
    off = np.abs(hf[0:2 * d:2] + hf[1:2 * d:2] - 2.0 * hf[2 * d]
                 - np.asarray(curvatures_ang, float) * np.asarray(steps, float) ** 2)
    bad = np.where(~(off <= residual_limits(steps, curvatures_ang, settings)))[0]
    if len(bad):
        raise UnresolvedJump(f"the Hartree-Fock second differences of directions {[int(k) for k in bad]} are off "
                             f"by up to {off.max():.1e} Ha, which no change of pair classes explains.")


def _check_pairs(pairs, points):
    """Every point taken to be on another level must have other pair counts than the center."""
    same = [i for i in points if (pairs[i] == pairs[-1]).all()]
    if same:
        raise UnresolvedJump(f"points {same} have an energy offset but the pair counts of the center.")


def assemble_gradient(energies, steps, curvatures_ang=None, g_prev=None, iteration=None,
                      screen=ScreenSettings(), diagnostics=None):
    """Directional derivatives (Ha/Å) from one stencil, after the screen.

    The screen runs when it is enabled, curvatures are given and the center
    energy is present. If any second difference is off by more than
    :func:`residual_limits`, the energies are assigned to levels
    (:func:`remove_level_offsets`). Where that is not possible, one-sided
    differences are used if the screen repaired every affected direction and
    none of them has both halves on another level;
    otherwise :class:`UnresolvedJump` is raised, so that no optimizer steps on
    a gradient with a jump known to be unresolved. With energies alone the check
    can fail on steep slopes; see "PNO level offsets" in ``docs/protocol.md``.

    ``diagnostics`` (``{index: {"hf": Ha, "pairs": counts}}``, from
    :meth:`trs.backends.MolproBackend.parse_diagnostics`) adds the two checks of
    the reported runs: the Hartree-Fock second differences must be smooth in
    every direction, and every point found on another level must have other pair
    counts than the center. Either failure raises :class:`UnresolvedJump`, and so
    does a stencil whose levels cannot be assigned: the one-sided fallback above
    applies only to backends without diagnostics.
    Returns ``(g, E_center, ScreenResult)``.
    """
    d = len(steps)
    if not np.all(np.isfinite([energies[i] for i in sorted(energies)])):
        raise UnresolvedJump(f"iteration {iteration}: a single-point energy is not finite.")
    g = central_differences(energies, steps)
    Ec = energies.get(2 * d)
    result = ScreenResult()
    if screen.enabled and curvatures_ang is not None and Ec is not None:
        result = screen_triplets(energies, steps, np.asarray(curvatures_ang, float),
                                 g_prev=g_prev, iteration=iteration, settings=screen)
        if screen.levels:
            try:
                checks = _read_diagnostics(diagnostics, d) if screen.validate else None
                if checks is not None:
                    _check_hartree_fock(checks[0], steps, curvatures_ang, screen)
            except UnresolvedJump as exc:
                raise UnresolvedJump(f"iteration {iteration}: {exc}") from exc
            D = np.array([energies[2 * k] + energies[2 * k + 1] - 2.0 * Ec for k in range(d)])
            curv = np.asarray(curvatures_ang, float) * np.asarray(steps, float) ** 2
            off = np.where(np.abs(D - curv) > residual_limits(steps, curvatures_ang, screen))[0]
            if checks is not None:             # equal and opposite offsets cancel in D
                changed = (checks[1] != checks[1][-1]).any(axis=1)
                slope = 0.0 if g_prev is None else np.asarray(g_prev, float)
                opposite = (changed[0:2 * d:2] & changed[1:2 * d:2]
                            & (np.abs(g - slope) * np.asarray(steps, float) > screen.opposite))
                off = np.union1d(off, np.where(opposite)[0])
            if len(off):
                info = None
                try:
                    g_lev, info = remove_level_offsets(energies, steps, curvatures_ang, g_prev, screen)
                except UnresolvedJump as exc:
                    left = [int(k) for k in off
                            if checks is not None or isinstance(exc, _DifferentOffsets) or k not in result.repairs or _both_halves_moved(energies, k, d)]
                    if left:
                        raise UnresolvedJump(
                            f"iteration {iteration}: energy jump in directions {left} not resolved ({exc}). "
                            "Inspect the single points of this stencil.") from exc
                if checks is not None:
                    try:
                        _check_pairs(checks[1], info["points"])
                    except UnresolvedJump as exc:
                        raise UnresolvedJump(f"iteration {iteration}: {exc}") from exc
                if info is not None and info["points"]:
                    result.repairs, result.noted = {}, {}
                    result.offsets = info["offsets"]
                    result.messages = [
                        f"[FD-SCREEN] iter {iteration}: level offsets "
                        + ", ".join(f"{o:+.3e}" for o in info["offsets"] + info["single"]) + " Ha found; directions with "
                        "0/1/2 jumped halves: " + "/".join(map(str, info["halves"]))
                        + f"; largest change {np.abs(g_lev - g).max():.2e} Ha/Ang."]
                    return g_lev, Ec, result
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
