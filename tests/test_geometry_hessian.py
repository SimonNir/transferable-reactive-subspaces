import numpy as np

from conftest import SURROGATES
from trs.geometry import align_frames, kabsch_rmsd, kabsch_rotation, read_xyz, write_xyz
from trs.hessian import read_orca_hessian, read_orca_hessian_ang, rigid_body_complement, rotate_hessian
from trs.units import ANG_TO_BOHR


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    return q if np.linalg.det(q) > 0 else -q


def test_kabsch_recovers_rotation(rng):
    x = rng.normal(size=(8, 3)); x -= x.mean(0)
    U = random_rotation(rng)
    assert np.allclose((x @ U) @ kabsch_rotation(x @ U, x), x)
    assert kabsch_rmsd(x @ U + 1.0, x) < 1e-12


def test_xyz_round_trip(tmp_path, rng):
    x = rng.normal(size=(2, 4, 3))
    write_xyz(tmp_path / "a.xyz", ["C", "H", "H", "O"], x, comments=["energy=-1.5", "energy=-2.0"])
    sym, frames, comments = read_xyz(tmp_path / "a.xyz")
    assert sym == ["C", "H", "H", "O"]
    assert np.abs(frames.reshape(2, 4, 3) - x).max() < 1e-9


def test_rotated_hessian_is_the_hessian_of_the_rotated_molecule(rng):
    # quadratic pair potential: H transforms as H' = (I ⊗ Uᵀ) H (I ⊗ U) for x' = x U
    x = rng.normal(size=(4, 3))
    A = rng.normal(size=(12, 12)); H = A + A.T
    U = random_rotation(rng)
    H_rot = rotate_hessian(H, U)
    dx = rng.normal(size=(4, 3))
    assert np.isclose(dx.ravel() @ H @ dx.ravel(), (dx @ U).ravel() @ H_rot @ (dx @ U).ravel())


def test_rigid_body_complement_spans_internal_space(rng):
    x = rng.normal(size=(5, 3))
    Q = rigid_body_complement(x)
    assert Q.shape == (15, 9)
    assert np.allclose(Q.T @ Q, np.eye(9), atol=1e-12)
    trans = np.tile(np.eye(3), (5, 1))
    assert np.abs(Q.T @ trans).max() < 1e-12


def test_orca_hessian_units():
    folder, stem = SURROGATES["cope"]
    p = folder / f"{stem}.hess"
    Hb, Ha = read_orca_hessian(p), read_orca_hessian_ang(p)
    assert Hb.shape == (78, 78)
    assert np.allclose(Ha, Hb * ANG_TO_BOHR ** 2)


def test_linear_geometry_is_refused():
    # regression: a linear molecule has five rigid-body modes
    import pytest
    from trs.hessian import rigid_body_complement
    x = np.array([[0.0, 0.0, -1.16], [0.0, 0.0, 0.0], [0.0, 0.0, 1.16]])
    with pytest.raises(ValueError, match="linear"):
        rigid_body_complement(x)
    assert rigid_body_complement(x + np.array([[0.0, 0.1, 0.0], [0, 0, 0], [0, 0, 0]])).shape == (9, 3)
