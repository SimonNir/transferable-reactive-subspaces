"""Single-point backends.

A backend knows how to write one input file, recognize a finished output and
parse its energy. Execution (local process pool or SLURM job array) is
handled by :mod:`trs.execution`; stored-energy replays by :mod:`trs.replay`.
"""

from .molpro import MolproBackend
from .orca import OrcaBackend
from .pyscf import PySCFBackend

__all__ = ["OrcaBackend", "MolproBackend", "PySCFBackend", "make_backend"]


def make_backend(name, **kwargs):
    """Backend by name: ``"orca"``, ``"molpro"`` or ``"pyscf"``."""
    return {"orca": OrcaBackend, "molpro": MolproBackend, "pyscf": PySCFBackend}[name](**kwargs)
