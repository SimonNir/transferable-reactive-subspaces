"""Transferable reactive subspaces from a surrogate reaction path.

The construction follows the ESI ("Path-derived finite differences"):

1. The surrogate path frames (plus the surrogate TS, unless it is already a
   frame) are Kabsch-aligned onto the mean of the unaligned frames and centred
   on their mean.
2. Cartesian PCA gives orthonormal directions with RMS amplitudes σ_k.
   ``d`` counts the directions with σ_k/σ_0 ≥ α (zero-based; σ_1 in the main
   text's one-based notation). The ratio uses amplitudes, not variances.
3. The surrogate TS Hessian, rotated into the aligned frame, is projected
   into the span, ``H_d = V_dᵀ H₀ V_d = Q Λ Qᵀ``, and the finite-difference
   directions are ``W = V_d Q`` with curvatures ``λ_k = w_kᵀ H₀ w_k`` (Ha/Å²),
   in ascending order, so the TS mode comes first. Every retained direction is
   differentiated.

The optimization starts from the full aligned surrogate TS; the path mean is
only the PCA origin. Column signs of ``W`` follow scikit-learn and LAPACK and
are arbitrary; nothing downstream depends on them.

``basis="hessian"`` replaces ``W`` by the TS mode and the ``d - 1`` softest
modes of the rigid-body-projected surrogate Hessian (the Hessian-basis control
of the ESI); ``d`` is still set by α so both bases have the same size.
"""

from dataclasses import dataclass

import numpy as np

from .geometry import align_frames, kabsch_rotation
from .hessian import rigid_body_complement, rotate_hessian


@dataclass
class PathPCA:
    """Cartesian PCA of an aligned surrogate path."""
    components: np.ndarray     # (m, 3N) orthonormal rows, aligned frame
    sigma: np.ndarray          # (m,) RMS amplitude of each component, Å
    train_mean: np.ndarray     # (n_atoms, 3) mean of the unaligned frames: alignment target
    n_frames: int

    @property
    def ratios(self):
        """σ_k / σ_0 for every component."""
        return self.sigma / self.sigma[0]

    def dimension(self, alpha):
        """Number of leading components with σ_k/σ_0 ≥ α (at least 1)."""
        above = np.where(self.ratios >= alpha)[0]
        return int(above[-1]) + 1 if len(above) else 1


@dataclass
class Subspace:
    """Finite-difference directions and the frame they live in."""
    W: np.ndarray              # (3N, d) orthonormal directions, aligned frame
    curvatures: np.ndarray     # (d,) λ_k = w_kᵀ H₀ w_k, Ha/Å², ascending
    start: np.ndarray          # (n_atoms, 3) aligned surrogate TS, Å
    hessian: np.ndarray        # (3N, 3N) surrogate Hessian in the aligned frame, Ha/Å²
    rotation: np.ndarray       # (3, 3) U with x_aligned = (x - x̄) @ U + path centroid
    pca: PathPCA = None

    @property
    def d(self):
        return self.W.shape[1]


def training_frames(path_frames, ts):
    """Path frames, with the TS appended unless it already is a frame.

    A frame counts as the TS when its coordinate RMS deviation from it is
    below 1e-4 Å.
    """
    n_atoms = ts.shape[0]
    flat = path_frames.reshape(len(path_frames), -1)
    rms = np.sqrt(np.mean((flat.reshape(-1, n_atoms, 3) - ts[np.newaxis]) ** 2, axis=(1, 2)))
    return flat if rms.min() < 1e-4 else np.vstack([flat, ts.reshape(1, -1)])


def fit_path_pca(path_frames, ts):
    """Fit Cartesian PCA to the aligned path. ``path_frames`` is (n, n_atoms, 3) in Å."""
    from sklearn.decomposition import PCA

    n_atoms = ts.shape[0]
    train = training_frames(np.asarray(path_frames, float), np.asarray(ts, float))
    train_mean = train.reshape(len(train), n_atoms, 3).mean(axis=0)
    aligned = align_frames(train, train_mean)
    centred = aligned - aligned.mean(axis=0)
    pca = PCA(n_components=min(len(centred) - 1, centred.shape[1]))
    pca.fit(centred)
    return PathPCA(components=pca.components_, sigma=np.sqrt(pca.explained_variance_),
                   train_mean=train_mean, n_frames=len(train))


def align_to_path(ts, pca):
    """Rotation ``U`` and the aligned TS for the frame of ``pca``."""
    ts_c = ts - ts.mean(axis=0)
    ref_c = pca.train_mean - pca.train_mean.mean(axis=0)
    U = kabsch_rotation(ts_c, ref_c)
    return U, ts_c @ U + pca.train_mean.mean(axis=0)


def hessian_mode_basis(start, H, d):
    """TS mode plus the ``d - 1`` softest rigid-body-projected Hessian modes.

    Reproduces the construction of the Hessian-basis control runs: the
    Hessian is projected with ``P = I - Q Qᵀ`` (``Q`` spans translations and
    rotations about the centroid of ``start``), the six eigenvectors with the
    largest rigid-body overlap are dropped, and the rest are sorted by
    eigenvalue.
    """
    n_atoms = len(start)
    c = start - start.mean(axis=0)
    rigid = []
    for a in range(3):
        t = np.zeros((n_atoms, 3))
        t[:, a] = 1.0
        rigid.append(t.ravel())
    for a in range(3):
        rigid.append(np.cross(np.eye(3)[a], c).ravel())
    Q = np.linalg.qr(np.array(rigid).T)[0]
    P = np.eye(3 * n_atoms) - Q @ Q.T
    w, U = np.linalg.eigh(P @ H @ P)
    keep = np.argsort(np.abs(Q.T @ U).sum(axis=0))[:3 * n_atoms - 6]
    keep = keep[np.argsort(w[keep])]
    return U[:, keep[:d]], w[keep[:d]]


def build_subspace(path_frames, ts, hessian_ang, alpha, basis="pca"):
    """Build the d(α)-dimensional finite-difference subspace.

    Parameters
    ----------
    path_frames : (n, n_atoms, 3) surrogate IRC or NEB frames, Å
    ts          : (n_atoms, 3) surrogate TS, Å, in the frame of ``hessian_ang``
    hessian_ang : (3N, 3N) surrogate Hessian at ``ts``, Ha/Å²
    alpha       : amplitude-ratio threshold
    basis       : ``"pca"`` (the TRS) or ``"hessian"`` (control, see module doc)
    """
    ts = np.asarray(ts, float)
    pca = fit_path_pca(path_frames, ts)
    d = pca.dimension(alpha)
    U, start = align_to_path(ts, pca)
    H = rotate_hessian(np.asarray(hessian_ang, float), U)
    if basis == "pca":
        Vd = pca.components[:d]
        lam, Q = np.linalg.eigh(Vd @ H @ Vd.T)
        W = Vd.T @ Q
    elif basis == "hessian":
        W, lam = hessian_mode_basis(start, H, d)
    else:
        raise ValueError(f"basis must be 'pca' or 'hessian', not {basis!r}")
    return Subspace(W=W, curvatures=lam, start=start, hessian=H, rotation=U, pca=pca)


def full_space_basis(coords, hessian_ang):
    """Full (3N-6)-dimensional basis for the reference optimizations.

    The rigid-body complement at ``coords`` (no alignment) is rotated into the
    eigenbasis of the projected Hessian, so each direction carries its own
    curvature. Returns ``(W, curvatures)`` with ascending curvatures.
    """
    Q = rigid_body_complement(np.asarray(coords, float))
    lam, vecs = np.linalg.eigh(Q.T @ hessian_ang @ Q)
    return Q @ vecs, lam
