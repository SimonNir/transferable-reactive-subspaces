"""PySCF single points (open source; runs on a laptop or as SLURM array tasks).

``method`` is ``"hf"``, a PySCF exchange-correlation name such as ``"b3lyp"``,
or one of ``"mp2"``, ``"ccsd"``, ``"ccsd(t)"``, ``"casscf"``, ``"nevpt2"``
(the last two need ``ncas`` and ``nelecas``). Each point runs in its own
process (``python -m trs.backends.pyscf sp.inp``) and goes through the same
input → output → parse cycle as the other backends, so resume, the geometry
check, orbital warm starts and SLURM arrays behave the same way.

Finite differences need tightly converged energies; a calculation that does
not converge raises instead of returning a number.
"""

import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass

from .orca import tail

CORRELATED = ("mp2", "ccsd", "ccsd(t)")
MULTIREFERENCE = ("casscf", "nevpt2")
HEADER = "# trs-pyscf "


def mean_field(mol, method, conv_tol=1e-10, density_fit=False, grid_level=4):
    """Unrun PySCF SCF object: Hartree-Fock, or Kohn-Sham if ``method`` is a functional."""
    from pyscf import dft, scf

    closed = mol.spin == 0
    if method.lower() == "hf" or method.lower() in CORRELATED + MULTIREFERENCE:
        if method.lower() in MULTIREFERENCE:
            mf = scf.RHF(mol)                      # restricted (open-shell) reference for CAS
        else:
            mf = scf.RHF(mol) if closed else scf.UHF(mol)
    else:
        mf = dft.RKS(mol) if closed else dft.UKS(mol)
        mf.xc = method
        mf.grids.level = grid_level
    mf.conv_tol = conv_tol
    mf.max_cycle = 200
    return mf.density_fit() if density_fit else mf


@dataclass
class PySCFBackend:
    """PySCF energies; coordinates in Å, energies in Ha."""
    method: str = "hf"
    basis: str = "sto-3g"
    charge: int = 0
    mult: int = 1
    ncas: int = None              # casscf/nevpt2: number of active orbitals
    nelecas: int = None           # casscf/nevpt2: number of active electrons
    frozen_core: bool = True      # mp2/ccsd/ccsd(t): freeze chemical core (ORCA and Molpro default)
    density_fit: bool = False
    grid_level: int = 4           # DFT integration grid
    conv_tol: float = 1e-10
    nthreads: int = 1             # OpenMP threads per single point
    max_memory: int = 4000        # MB per single point
    python: str = ""              # interpreter for SLURM tasks; default: this one

    name = "pyscf"
    guess_extension = "chk"
    dump_name = None              # every run writes sp.chk
    done_marker = "PYSCF TERMINATED NORMALLY"

    def __post_init__(self):
        if self.method.lower() in MULTIREFERENCE and not (self.ncas and self.nelecas):
            raise ValueError(f"method {self.method!r} needs ncas and nelecas")

    def write_input(self, path, symbols, coords, guess_file=None, dump_file=None):
        settings = {k: v for k, v in asdict(self).items() if k != "python"}
        settings["guess"] = os.path.basename(guess_file) if guess_file else None
        atoms = "\n".join(f"  {s:<4s}  {x:>15.10f}  {y:>15.10f}  {z:>15.10f}"
                          for s, (x, y, z) in zip(symbols, coords))
        with open(path, "w") as fh:
            fh.write(f"{HEADER}{json.dumps(settings)}\n* xyz {self.charge} {self.mult}\n{atoms}\n*\n")

    @staticmethod
    def parse_energy(path):
        lines = [s for s in open(path).read().splitlines() if s.startswith("FINAL SINGLE POINT ENERGY")]
        if not lines:
            raise RuntimeError(f"No 'FINAL SINGLE POINT ENERGY' in {path}")
        return float(lines[-1].split()[-1])

    def completed(self, path):
        return self.done_marker in tail(path)

    def array_command(self):
        return (f'if [ -f sp.out ] && tail -c 512 sp.out | grep -q "{self.done_marker}"; then\n'
                '    echo "sp.out already complete -- skipping"\n    exit 0\nfi\n'
                f"{self.python or sys.executable} -m trs.backends.pyscf sp.inp > sp.out\n")

    @staticmethod
    def cleanup(work_dir):
        try:
            os.remove(os.path.join(work_dir, "sp.chk"))
        except OSError:
            pass

    def run(self, work_dir):
        """Run ``work_dir/sp.inp`` in a subprocess, writing ``work_dir/sp.out``."""
        env = dict(os.environ, OMP_NUM_THREADS=str(self.nthreads))
        out = os.path.join(work_dir, "sp.out")
        with open(out, "w") as fh:
            done = subprocess.run([self.python or sys.executable, "-m", "trs.backends.pyscf", "sp.inp"],
                                  cwd=work_dir, env=env, stdout=fh, stderr=subprocess.STDOUT)
        if done.returncode:
            raise RuntimeError(f"PySCF single point failed ({out}):\n{tail(out, 2000)}")


def single_point(symbols, coords, settings, chkfile=None):
    """Energy (Ha) of one geometry (Å) with the fields of :class:`PySCFBackend`."""
    from pyscf import cc, gto, lib, mcscf, mp, mrpt
    from pyscf.data import elements

    s = settings
    method = s["method"].lower()
    mol = gto.M(atom=[(a, tuple(c)) for a, c in zip(symbols, coords)], basis=s["basis"], charge=s["charge"],
                spin=s["mult"] - 1, unit="Angstrom", max_memory=s["max_memory"], verbose=0)
    mf = mean_field(mol, method, s["conv_tol"], s["density_fit"], s["grid_level"])
    if chkfile:
        mf.chkfile = chkfile
    guess = s.get("guess")
    dm0 = mf.from_chk(guess) if guess else None
    energy = mf.kernel(dm0=dm0)
    if not mf.converged:
        raise RuntimeError("SCF did not converge")
    if method in CORRELATED:
        frozen = elements.chemcore(mol) if s["frozen_core"] else 0
        if method == "mp2":
            post = mp.MP2(mf, frozen=frozen or None)
            post.kernel()
            return float(post.e_tot)
        post = cc.CCSD(mf, frozen=frozen or None)
        post.conv_tol, post.conv_tol_normt, post.max_cycle = 1e-9, 1e-7, 200
        post.kernel()
        if not post.converged:
            raise RuntimeError("CCSD did not converge")
        return float(post.e_tot + (post.ccsd_t() if method == "ccsd(t)" else 0.0))
    if method in MULTIREFERENCE:
        mc = mcscf.CASSCF(mf, s["ncas"], s["nelecas"])
        mc.conv_tol = s["conv_tol"]
        mo = None
        if guess:   # start the orbital optimization from the neighboring point's active space
            previous = lib.chkfile.load_mol(guess)
            mo_previous = lib.chkfile.load(guess, "mcscf/mo_coeff")
            if mo_previous is not None:
                mo = mcscf.project_init_guess(mc, mo_previous, previous)
        if chkfile:
            mc.chkfile = chkfile
        mc.kernel(mo)
        if not mc.converged:
            raise RuntimeError("CASSCF did not converge")
        if chkfile:
            lib.chkfile.save(chkfile, "mcscf/mo_coeff", mc.mo_coeff)
        if method == "casscf":
            return float(mc.e_tot)
        return float(mc.e_tot + mrpt.NEVPT(mc).kernel())
    return float(energy)


def main(argv=None):
    """``python -m trs.backends.pyscf sp.inp > sp.out``; writes ``sp.chk`` next to the input."""
    from pyscf import lib

    from ..execution import read_input_geometry

    path = (sys.argv[1:] if argv is None else argv)[0]
    with open(path) as fh:
        settings = json.loads(fh.readline()[len(HEADER):])
        fh.readline()
        symbols = [line.split()[0] for line in fh if line.strip() not in ("", "*")]
    if settings["nthreads"]:
        lib.num_threads(settings["nthreads"])
    energy = single_point(symbols, read_input_geometry(path), settings,
                          chkfile=os.path.splitext(path)[0] + ".chk")
    print(f"{settings['method']}/{settings['basis']}")
    print(f"FINAL SINGLE POINT ENERGY {energy:.12f}")
    print(PySCFBackend.done_marker)


if __name__ == "__main__":
    main()
