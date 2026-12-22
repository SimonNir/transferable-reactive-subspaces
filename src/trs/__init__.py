"""Transferable reactive subspaces (TRS).

A surrogate reaction path defines a small set of nuclear directions: the
principal components of the aligned path whose amplitude ratio
``σ_k/σ_0`` is at least ``α``, rotated into the eigenbasis of the surrogate
Hessian restricted to them. Target-level gradients are obtained by central
finite differences along every retained direction, and an ordinary
transition-state optimizer takes steps that are not confined to their span.
"""

__version__ = "1.0.0"

from .subspace import Subspace, build_subspace, full_space_basis  # noqa: F401
