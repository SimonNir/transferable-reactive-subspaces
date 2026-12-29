"""Molpro single points (PNO-LCCSD(T) in the reported runs)."""

import glob
import os
import re
import subprocess
from dataclasses import dataclass

from .orca import tail

_ENERGY_LINE = re.compile(r"^\s*!(\S.*?)(-\d+\.\d+)\s*$", re.MULTILINE)
_HF_LINE = re.compile(r"^\s*!\S*HF STATE\s+\S+\s+Energy\s+(-\d+\.\d+)\s*$", re.MULTILINE)
_PAIR_CLASSES = ("strong", "close", "weak", "distant")


@dataclass
class MolproBackend:
    """Molpro energy calculations.

    ``commands`` is everything after the geometry block and must contain a
    literal ``{hf}`` (e.g. ``"basis=VTZ\\n\\n{hf}\\n{pno-lccsd(t)}"``);
    ``preamble`` is placed before it (e.g. ``"memory,600,m"``). The charge and
    spin are always pinned with a ``wf`` card: without it, imported orbitals
    could carry an open-shell occupation into nominal singlet points.

    Orbital warm starts use MATROP plain-text dumps, never Molpro's ``file,2``
    restart mechanism, which reuses cached results and ignores a new geometry.
    MATROP silently truncates file names longer than about 35 characters, so
    only short names in the task's own directory are used.
    """
    binary: str = "molpro"
    commands: str = "basis=VTZ\n\n{hf}\n{pno-lccsd(t)}"
    preamble: str = "memory,600,m"
    nprocs: int = 16
    charge: int = 0
    mult: int = 1

    name = "molpro"
    guess_extension = "orb"
    dump_name = "orbitals_out.orb"
    done_marker = "Molpro calculation terminated"

    def write_input(self, path, symbols, coords, guess_file=None, dump_file=None):
        atoms = "\n".join(f"{s:<4s} {x:>15.10f} {y:>15.10f} {z:>15.10f}"
                          for s, (x, y, z) in zip(symbols, coords))
        wf = f"wf,charge={self.charge},spin={self.mult - 1}"
        body = self.commands.strip()
        if guess_file:
            guess_file = os.path.basename(guess_file)
            body = body.replace("{hf}", (
                "{matrop\n"
                f"read,oldorbitals,file={guess_file}\n"
                "save,oldorbitals,2100.2,orbitals\n"
                "}\n"
                f"{{hf;{wf};start,2100.2}}"))
        dump = ""
        if dump_file:
            dump = ("\n{matrop\nload,oldorbitals,orb,2100.2\n"
                    f"write,oldorbitals,{os.path.basename(dump_file)}\n}}\n")
        content = (f"{self.preamble.strip()}\n\n"
                   f"geometry={{\n{len(symbols)}\nTRS single point\n{atoms}\n}}\n\n"
                   f"{wf}\n{body}\n{dump}")
        with open(path, "w") as fh:
            fh.write(content)

    @staticmethod
    def parse_energy(path):
        """Energy of the last ``!`` result line that reports an energy, in Ha.

        Molpro prints each converged result on a line starting with ``!``; the
        last one is the final method's total energy. Lines that are not
        energies (e.g. ``!RHF STATE 1.1 Dipole moment``) are skipped.
        """
        energies = [float(value) for label, value in _ENERGY_LINE.findall(open(path).read())
                    if "energy" in label.lower()]
        if not energies:
            raise RuntimeError(f"No Molpro '!... energy' line in {path}")
        return energies[-1]

    @staticmethod
    def parse_diagnostics(path):
        """Hartree-Fock energy (Ha) and final pair-class counts of a PNO calculation.

        Returns ``{"hf": E, "pairs": (strong, close, weak, distant)}`` or None
        if the output has no pair counts (not a local-correlation method). An
        item missing from a PNO output is None.
        """
        text = open(path).read()
        counts = [re.findall(rf"^\s*Number of {c} pairs:\s+(\d+)", text, re.MULTILINE) for c in _PAIR_CLASSES]
        if not any(counts):
            return None
        hf = _HF_LINE.findall(text)
        return {"hf": float(hf[-1]) if hf else None,
                "pairs": tuple(int(c[-1]) for c in counts) if all(counts) else None}

    def completed(self, path):
        return self.done_marker in tail(path)

    def array_command(self):
        return (f'if [ -f sp.out ] && tail -c 512 sp.out | grep -q "{self.done_marker}"; then\n'
                '    echo "sp.out already complete -- skipping"\n    exit 0\nfi\n'
                f"{self.binary} -n $SLURM_NTASKS sp.inp\n")

    @staticmethod
    def cleanup(work_dir):
        for pattern in ("*.wfu", "*.tmp"):
            for path in glob.glob(os.path.join(work_dir, pattern)):
                try:
                    os.remove(path)
                except OSError:
                    pass

    def run(self, work_dir):
        """Run ``work_dir/sp.inp``; Molpro writes ``sp.out`` itself."""
        subprocess.run([self.binary, "-n", str(self.nprocs), "sp.inp"], cwd=work_dir,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
