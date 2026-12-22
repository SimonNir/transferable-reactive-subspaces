"""Unit conventions and conversion factors.

Conventions used throughout the package:

* Cartesian coordinates and finite-difference steps are in angstrom (Å).
* Energies are in hartree (Ha).
* Gradients are in Ha/Å inside the finite-difference code, and in Ha/a₀
  wherever geomeTRIC is involved (it works in bohr).
* Hessians are in Ha/Å² unless a name ends in ``_bohr`` (Ha/a₀²).

One Bohr constant is used everywhere: ``ANG_TO_BOHR = 1 / 0.529177210903``,
the value geomeTRIC uses. The reported calculations used the truncated
``LEGACY_ANG_TO_BOHR = 1.88973`` (2 ppm larger) inside the finite-difference
and optimizer code. Pass it explicitly (``ang_to_bohr=``, or the workflow key
of the same name) to reproduce those runs exactly.
"""

ANG_TO_BOHR = 1.0 / 0.529177210903
"""Bohr per ångström (CODATA 2018, as in geomeTRIC)."""

LEGACY_ANG_TO_BOHR = 1.88973
"""The truncated value every reported calculation used."""

BOHR_TO_ANG = 1.0 / ANG_TO_BOHR

HARTREE_TO_KCAL = 627.509474
"""kcal/mol per hartree."""
