"""P-RFO transition-state optimization directly in the subspace coordinates.

Trial geometries are ``x(c) = x_s + W c`` with ``x_s`` the aligned surrogate
TS; the complement of ``span(W)`` stays at its surrogate value. The reduced
Hessian starts from ``diag(λ)`` and is Bofill-updated; each step is a
partitioned RFO step in the instantaneous eigenbasis of that Hessian
(maximize along the tracked TS mode, minimize along the others), scaled back to
the trust radius. Steps are accepted or rejected from the ratio ρ of actual to
predicted energy change. Units: Å, Ha, Ha/Å, Ha/Å².

Convergence (ORCA TightOpt equivalents) tests the Cartesian projected gradient
``W g`` (RMS and maximum over the 3N components), the *proposed* Cartesian
step ``W dx`` (RMS and maximum component), the energy change of the last
accepted step and the Hessian index.
"""

from dataclasses import dataclass, field

import numpy as np

from ..units import ANG_TO_BOHR


@dataclass
class CartesianSettings:
    """Thresholds left as ``None`` are the ORCA TightOpt values converted with ``ang_to_bohr``."""
    trust: float = 0.159                       # Å, initial trust radius
    trust_max: float = 0.159                   # Å
    trust_min: float = None                    # Å, stop below this (1e-4 a₀)
    expand: float = 1.5
    shrink: float = 0.5
    rho_min: float = 0.10                      # reject below
    rho_max: float = 0.75                      # expand above
    energy_noise_floor: float = 5e-6           # Ha; below this |ΔE_pred| the ρ test is skipped
    max_consecutive_rejections: int = 6
    max_iter: int = 50
    grad_rms: float = None                     # Ha/Å   (3e-5 Ha/a₀)
    grad_max: float = None                     # Ha/Å   (1e-4 Ha/a₀)
    step_rms: float = None                     # Å      (6e-4 a₀)
    step_max: float = None                     # Å      (1e-3 a₀)
    energy: float = 1.0e-6                     # Ha
    geometry_type: str = "ts"                  # "ts" or "min"
    ang_to_bohr: float = ANG_TO_BOHR           # LEGACY_ANG_TO_BOHR reproduces reported runs

    def __post_init__(self):
        a = self.ang_to_bohr
        for name, value in (("trust_min", 1e-4 / a), ("grad_rms", 3.0e-5 * a), ("grad_max", 1.0e-4 * a),
                            ("step_rms", 6.0e-4 / a), ("step_max", 1.0e-3 / a)):
            if getattr(self, name) is None:
                setattr(self, name, value)


def rfo_step_1d(h, g, maximize):
    """RFO step along one eigenmode (2×2 augmented Hessian)."""
    if abs(g) < 1e-15:
        return 0.0
    root = np.sqrt(h ** 2 + 4.0 * g ** 2)
    lam = (h + root) / 2.0 if maximize else (h - root) / 2.0
    denom = h - lam
    return 0.0 if abs(denom) < 1e-14 else -g / denom


def prfo_step(g, H, trust, geometry_type="ts"):
    """Partitioned RFO step, scaled to the trust radius.

    Each eigenmode of ``H`` gets its own 2×2 RFO shift; for a TS the lowest
    mode (index 0 after :func:`np.linalg.eigh`, or after TS-mode tracking has
    reordered ``H``) is maximized. Returns ``(dx, eigenvalues, n_negative)``.
    """
    eigvals, eigvecs = np.linalg.eigh(H)
    g_eig = eigvecs.T @ g
    alpha = np.array([rfo_step_1d(eigvals[i], g_eig[i], geometry_type == "ts" and i == 0)
                      for i in range(len(g))])
    dx = eigvecs @ alpha
    norm = np.linalg.norm(dx)
    if norm > trust:
        dx = dx * (trust / norm)
    return dx, eigvals, int(np.sum(eigvals < 0.0))


def bofill_update(H, dx, dg):
    """Bofill (1994) mixture of the Murtagh–Sargent (SR1) and PSB updates.

    ``φ = (rᵀs)² / (rᵀr sᵀs)`` weights SR1, with ``s = dx`` and
    ``r = dg - H s``; degenerate steps return ``H`` unchanged.
    """
    s, r = dx, dg - H @ dx
    rts, rtr, sts = float(r @ s), float(r @ r), float(s @ s)
    if sts < 1e-20 or rtr < 1e-20:
        return H
    phi = np.clip(rts ** 2 / (rtr * sts), 0.0, 1.0)
    if abs(rts) > 1e-14:
        H_sr1 = H + np.outer(r, r) / rts
    else:
        H_sr1, phi = H, 0.0
    H_psb = H + (np.outer(r, s) + np.outer(s, r)) / sts - (rts / sts ** 2) * np.outer(s, s)
    return phi * H_sr1 + (1.0 - phi) * H_psb


def repair_index(H_old, H, u_ts, geometry_type, log):
    """Keep the Hessian index after a Bofill update and track the TS mode.

    The eigenvector with the largest overlap with the previous TS mode is
    moved to position 0. If the index changed (or the TS mode moved),
    eigenvalues on the wrong side of zero are reset to the softest legitimate
    eigenvalue of the pre-update Hessian. Returns ``(H, u_ts)``.
    """
    n_target = 1 if geometry_type == "ts" else 0
    vals_pre = np.linalg.eigh(H_old)[0]
    floor = float(np.min(vals_pre[n_target:])) if len(vals_pre) > n_target else 0.0   # d = 1: TS mode only
    ceiling = float(np.max(vals_pre[:n_target])) if n_target else -floor
    vals, vecs = np.linalg.eigh(H)
    n_neg = int(np.sum(vals < 0.0))
    moved = 0
    if geometry_type == "ts" and u_ts is not None:
        overlaps = np.abs(vecs.T @ u_ts)
        i = int(np.argmax(overlaps))
        if overlaps[i] < 0.5:
            log(f"  TS mode tracking: max overlap {overlaps[i]:.3f} < 0.5")
        if i != 0:
            moved = i
            vals[[0, i]] = vals[[i, 0]]
            vecs[:, [0, i]] = vecs[:, [i, 0]]
            log(f"  TS mode tracking: mode {i} moved to position 0")
        u_ts = vecs[:, 0].copy()
    if n_neg != n_target or moved:
        vals[n_target:] = np.maximum(vals[n_target:], floor)
        vals[:n_target] = np.minimum(vals[:n_target], ceiling)
        H = vecs @ np.diag(vals) @ vecs.T
        H = 0.5 * (H + H.T)
        log(f"  Bofill eigenvalue correction: n_neg {n_neg} -> {n_target} (floor {floor:.3e})")
    return H, u_ts


@dataclass
class CartesianResult:
    c: np.ndarray
    geometry: np.ndarray
    H: np.ndarray
    g: np.ndarray
    converged: bool
    stop_reason: str
    history: list = field(default_factory=list)


def optimize(start, W, H_init, gradient, settings=None, log=print):
    """Optimize in the coordinates ``c`` of ``x = start + W c``.

    ``gradient(x)`` returns ``(g_dir (Ha/Å), energy (Ha))`` at geometry ``x``
    (n_atoms, 3). ``history`` records one entry per iteration with the
    geometry, energy, gradient, trust radius, ρ, acceptance, Hessian
    eigenvalues, proposed step and convergence flags.
    """
    s = settings or CartesianSettings()
    n_atoms = start.shape[0]
    x_ref = start.ravel()
    eta = W.shape[1]

    def geom(c):
        return (x_ref + W @ c).reshape(n_atoms, 3)

    c = np.zeros(eta)
    H = H_init.copy()
    trust = s.trust
    u_ts = np.linalg.eigh(H_init)[1][:, 0].copy() if s.geometry_type == "ts" else None
    x = geom(c)
    g = E_current = None
    dx_prev = dE_pred = c_prev = x_prev = g_prev = E_before = None
    consec = 0
    history = []
    converged, stop = False, "max_iter"
    n_target = 1 if s.geometry_type == "ts" else 0

    for it in range(s.max_iter):
        if trust <= s.trust_min or consec >= s.max_consecutive_rejections:
            stop = "trust_collapse"
            break
        g_new, E_new = gradient(x)

        accepted, rho = True, None
        if dx_prev is not None and E_before is not None and E_new is not None:
            rho = (E_new - E_before) / dE_pred if abs(dE_pred) > 1e-14 else 1.0
            if abs(dE_pred) < s.energy_noise_floor:
                log(f"  |dE_pred| = {abs(dE_pred):.2e} Ha below the noise floor: rho test skipped")
                rho = 1.0
            if rho < s.rho_min:
                rejected_norm = np.linalg.norm(dx_prev)
                accepted = False
                consec += 1
                c, x = c_prev.copy(), x_prev.copy()
                trust = max(trust * s.shrink, s.trust_min)
                g_new, E_new = g_prev.copy(), E_before
                dx_prev = None
                if rejected_norm < trust:
                    trust = max(rejected_norm * s.shrink, s.trust_min)
                log(f"  REJECTED rho = {rho:.3f}; trust -> {trust:.5f} A")
            else:
                consec = 0
            if rho > s.rho_max:
                trust = min(trust * s.expand, s.trust_max)

        if accepted and dx_prev is not None and g is not None:
            H_old = H
            H = bofill_update(H, dx_prev, g_new - g)
            H = 0.5 * (H + H.T)
            H, u_ts = repair_index(H_old, H, u_ts, s.geometry_type, log)

        g = g_new
        E_current = E_new if E_new is not None else E_before
        dx, eigvals, n_neg = prfo_step(g, H, trust, s.geometry_type)
        g_cart, dx_cart = W @ g, W @ dx
        dE = (E_current - E_before) if (E_current is not None and E_before is not None
                                         and accepted and dx_prev is not None) else None
        flags = dict(energy=(abs(dE) if dE is not None else np.inf) < s.energy,
                     grad_rms=float(np.sqrt(np.mean(g_cart ** 2))) < s.grad_rms,
                     grad_max=float(np.max(np.abs(g_cart))) < s.grad_max,
                     step_rms=float(np.sqrt(np.mean(dx_cart ** 2))) < s.step_rms,
                     step_max=float(np.max(np.abs(dx_cart))) < s.step_max,
                     index=n_neg == n_target)
        grad_ok = flags["grad_rms"] and flags["grad_max"]
        step_ok = flags["step_rms"] and flags["step_max"]
        energy_ok = flags["energy"] or (dE is None and grad_ok and step_ok and it > 0)
        history.append(dict(iteration=it, x=x.copy(), c=c.copy(), energy=E_current, dE=dE,
                            rho=rho, accepted=accepted, trust=trust, g=g.copy(),
                            eigenvalues=eigvals.copy(), dx=dx.copy(), H=H.copy(), flags=flags))
        log(f"{it:>5}  E = {E_current:.12f}  rho = {rho if rho is None else round(rho, 3)}  "
            f"|g| = {np.linalg.norm(g):.4e}  |dx| = {np.linalg.norm(dx):.4e}  trust = {trust:.4f}  "
            f"n_neg = {n_neg}  {'Y' if accepted else 'N'}")
        if grad_ok and step_ok and energy_ok and flags["index"]:
            converged, stop = True, "converged"
            break
        if trust <= s.trust_min or consec >= s.max_consecutive_rejections:
            stop = "trust_collapse"
            break
        c_prev, x_prev, g_prev, E_before = c.copy(), x.copy(), g.copy(), E_current
        dE_pred = float(g @ dx) + 0.5 * float(dx @ H @ dx)
        dx_prev = dx.copy()
        c = c + dx
        x = geom(c)

    return CartesianResult(c=c, geometry=x, H=H, g=g, converged=converged,
                           stop_reason=stop, history=history)
