from pathlib import Path

import numpy as np
import pytest

from trs.geometry import read_xyz
from trs.hessian import read_orca_hessian_ang
from trs.units import LEGACY_ANG_TO_BOHR

DATA = Path(__file__).parent / "data"
EXAMPLES = Path(__file__).parents[1] / "examples"
SURROGATES = {"cyclobutene_b3lyp": (EXAMPLES / "surrogates" / "cyclobutene_b3lyp", "job"),
              "cyclobutene_cas_4_4": (DATA / "surrogates" / "cyclobutene_cas_4_4", "job"),
              "claisen": (EXAMPLES / "surrogates" / "claisen", "optts_irc"),
              "cope": (EXAMPLES / "surrogates" / "cope", "optts_irc")}


def load_surrogate_files(name, ang_to_bohr=LEGACY_ANG_TO_BOHR):
    """``(IRC frames, TS, Hessian in Ha/Å²)`` of a surrogate, as the reported runs read them."""
    folder, stem = SURROGATES[name]
    _, path, _ = read_xyz(folder / f"{stem}_IRC_Full_trj.xyz")
    _, ts, _ = read_xyz(folder / f"{stem}.xyz")
    return path, ts[0], read_orca_hessian_ang(folder / f"{stem}.hess", ang_to_bohr)


class Segment:
    """One stored segment of a geomeTRIC run (``tests/data/geometric``, see PROVENANCE.md)."""

    def __init__(self, name):
        z = np.load(DATA / "geometric" / f"{name}.npz")
        for key in z.files:
            setattr(self, key, z[key])
        if "symbols" in z.files:
            self.symbols = [str(s) for s in self.symbols]
        if "converged" in z.files:
            self.converged = bool(self.converged)

    def steps(self):
        """The log's step records, in the form of :func:`trs.replay.read_geometric_steps`."""
        records = []
        for i in range(len(self.log_step)):
            rec = {"step": int(self.log_step[i])}
            for key in ("drms", "dmax", "trust", "grms", "gmax", "energy", "dE", "quality"):
                value = getattr(self, f"log_{key}")[i]
                if not np.isnan(value):
                    rec[key] = float(value)
            if str(self.log_trust_flag[i]):
                rec["trust_flag"] = str(self.log_trust_flag[i])
            records.append(rec)
        return records


@pytest.fixture
def data():
    return DATA


@pytest.fixture
def rng():
    return np.random.default_rng(0)
