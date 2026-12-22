"""Surrogate Hessians: ORCA ``.hess`` parsing, frame rotation and rigid-body projection."""

import numpy as np

from .units import ANG_TO_BOHR


def read_orca_hessian(path):
    """Return the ``$hessian`` block of an ORCA ``.hess`` file in Ha/a₀².

    ORCA writes the matrix in blocks of (at most) five columns, each block
    preceded by a column-index header line; blank lines between blocks are
    tolerated.
    """
    lines = open(path).read().splitlines()
    try:
        i = next(k for k, line in enumerate(lines) if line.strip() == "$hessian")
    except StopIteration:
        raise ValueError(f"No $hessian block in {path}") from None
    i += 1
    while not lines[i].strip():
        i += 1
    dof = int(lines[i])
    H = np.zeros((dof, dof))
    i += 1
    col = 0
    while col < dof:
        while not lines[i].strip():
            i += 1
        i += 1  # column-index header
        n_cols = None
        for row in range(dof):
            values = [float(v) for v in lines[i].split()[1:]]
            n_cols = n_cols or len(values)
            H[row, col:col + len(values)] = values
            i += 1
        col += n_cols
    return H


def read_orca_hessian_ang(path, ang_to_bohr=ANG_TO_BOHR):
    """Return the ORCA Hessian in Ha/Å²."""
    return read_orca_hessian(path) * ang_to_bohr ** 2


def read_hessian_ang(path, ang_to_bohr=ANG_TO_BOHR):
    """Surrogate Hessian in Ha/Å² from an ORCA ``.hess`` file or a ``.npy``
    array in Ha/a₀² (as written by :mod:`trs.surrogate`)."""
    if str(path).endswith(".npy"):
        return np.load(path) * ang_to_bohr ** 2
    return read_orca_hessian_ang(path, ang_to_bohr)


def rotate_hessian(H, rotation):
    """Express a Cartesian Hessian in a rotated frame.

    ``rotation`` is the 3×3 matrix ``U`` of the row convention used by
    :func:`trs.geometry.kabsch_rotation`: positions transform as ``x @ U``.
    """
    n_atoms = H.shape[0] // 3
    R = np.kron(np.eye(n_atoms), rotation.T)
    return R @ H @ R.T


def rigid_body_complement(coords):
    """Orthonormal basis (3N, 3N-6) of the complement of translations and rotations.

    ``coords`` is (n_atoms, 3) in Å. Rotations are generated about the
    coordinate origin; together with the translations they span the same
    six-dimensional space as rotations about the centroid. Linear molecules
    (five rigid-body modes) are not supported and raise ``ValueError``.
    """
    n_atoms = len(coords)
    dof = 3 * n_atoms
    T = np.zeros((dof, 3))
    for a in range(3):
        v = np.zeros((n_atoms, 3))
        v[:, a] = 1.0
        T[:, a] = v.ravel()
    R = np.zeros((dof, 3))
    for a in range(3):
        R[:, a] = np.cross(np.eye(3)[a], coords).ravel()
    TR = np.hstack([T, R])
    sv = np.linalg.svd(TR, compute_uv=False)
    if sv[-1] < 1e-8 * sv[0]:
        raise ValueError("linear geometry: only five rigid-body modes; 3N-6 complement undefined")
    q_tr, _ = np.linalg.qr(TR, mode="reduced")
    _, _, vt = np.linalg.svd(q_tr.T, full_matrices=True)
    return vt[6:].T
