"""XYZ input/output and rigid-body alignment."""

from pathlib import Path

import numpy as np


def read_xyz(path):
    """Read a single- or multi-frame XYZ file.

    Returns ``(symbols, frames, comments)``: the element symbols of the first
    frame, an array of shape (n_frames, n_atoms, 3) in Å, and the comment lines.
    """
    lines = Path(path).read_text().splitlines()
    frames, comments, symbols, i = [], [], None, 0
    while i < len(lines) and lines[i].strip():
        n = int(lines[i])
        comments.append(lines[i + 1])
        block = [line.split() for line in lines[i + 2:i + 2 + n]]
        if symbols is None:
            symbols = [b[0] for b in block]
        frames.append([[float(v) for v in b[1:4]] for b in block])
        i += n + 2
    return symbols, np.asarray(frames, dtype=float), comments


def write_xyz(path, symbols, frames, comments=None, fmt="%16.10f"):
    """Write one frame (n_atoms, 3) or several (n_frames, n_atoms, 3) in Å."""
    frames = np.asarray(frames, dtype=float)
    if frames.ndim == 2:
        frames = frames[np.newaxis]
    comments = comments or [""] * len(frames)
    out = []
    for frame, comment in zip(frames, comments):
        out.append(str(len(symbols)))
        out.append(comment)
        for s, xyz in zip(symbols, frame):
            out.append(f"  {s:<3}" + "".join(" " + fmt % v for v in xyz))
    Path(path).write_text("\n".join(out) + "\n")


def comment_energy(comment):
    """Parse an energy from an XYZ comment such as ``energy=-155.6; ...``."""
    tokens = comment.replace("=", " ").replace(";", " ").replace(",", " ").split()
    for key, value in zip(tokens, tokens[1:]):
        if key.lower() in ("energy", "e"):
            try:
                return float(value)
            except ValueError:
                pass
    return float("nan")


def kabsch_rotation(moving, target):
    """Rotation ``U`` minimizing ``|moving @ U - target|`` for centred inputs.

    Both arguments are (n_atoms, 3) and must already be centred. Improper
    rotations are excluded by the determinant correction.
    """
    v, _, wt = np.linalg.svd(moving.T @ target)
    d = np.linalg.det(v @ wt)
    return v @ np.diag([1.0, 1.0, d]) @ wt


def align_frames(frames, reference):
    """Kabsch-align every flattened frame (n_frames, 3N) onto ``reference``.

    Each frame is centred, rotated onto the centred reference and translated to
    the reference centroid. The alignment is a single pass against a fixed
    reference (no iterative mean refinement).
    """
    n_frames, n_flat = frames.shape
    n_atoms = n_flat // 3
    ref_c = reference - reference.mean(axis=0)
    aligned = np.empty_like(frames)
    for i, flat in enumerate(frames):
        frame = flat.reshape(n_atoms, 3)
        centred = frame - frame.mean(axis=0)
        aligned[i] = (centred @ kabsch_rotation(centred, ref_c) + reference.mean(axis=0)).ravel()
    return aligned


def kabsch_rmsd(a, b):
    """All-atom RMSD (Å) between two (n_atoms, 3) structures after optimal superposition."""
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum((a @ kabsch_rotation(a, b) - b) ** 2, axis=1))))


def distance_matrix_rmsd(a, b):
    """RMSD (Å) over all interatomic distances; alignment-free."""
    i, j = np.triu_indices(len(a), k=1)
    da = np.linalg.norm(a[i] - a[j], axis=1)
    db = np.linalg.norm(b[i] - b[j], axis=1)
    return float(np.sqrt(np.mean((da - db) ** 2)))
