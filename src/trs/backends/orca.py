"""ORCA single points."""

import glob
import os
import re
import shutil
import subprocess
from dataclasses import dataclass


def tail(path, n_bytes=512):
    """Last ``n_bytes`` of a file as text ('' if missing)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - n_bytes))
            return fh.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""


@dataclass
class OrcaBackend:
    """ORCA energy calculations.

    ``keywords`` is the full ``!`` line (method, basis, SCF settings);
    ``extra_input`` holds blocks placed before the geometry (``%maxcore`` ...).
    With a guess file, ``MORead`` and ``%moinp`` are added; the guess only
    seeds the SCF, it never changes the geometry or method.
    """
    binary: str = "orca"
    keywords: str = "! CCSD(T) cc-pVTZ TightSCF"
    extra_input: str = ""
    nprocs: int = 1
    charge: int = 0
    mult: int = 1

    name = "orca"
    guess_extension = "gbw"
    dump_name = None              # ORCA always writes sp.gbw; it is harvested directly
    done_marker = "ORCA TERMINATED NORMALLY"

    def write_input(self, path, symbols, coords, guess_file=None, dump_file=None):
        atoms = "\n".join(f"  {s:<4s}  {x:>15.10f}  {y:>15.10f}  {z:>15.10f}"
                          for s, (x, y, z) in zip(symbols, coords))
        keywords = self.keywords.strip()
        moinp = ""
        if guess_file:
            guess_file = os.path.basename(guess_file)
            if "MOREAD" not in keywords.upper():
                keywords += " MORead"
            moinp = f'%moinp "{guess_file}"\n'
        lines = [keywords, f"%pal nprocs {self.nprocs} end"]
        if moinp:
            lines.append(moinp.rstrip())
        if self.extra_input.strip():
            lines.append(self.extra_input.strip())
        lines += [f"* xyz {self.charge} {self.mult}", atoms, "*"]
        content = "\n".join(lines) + "\n"
        with open(path, "w") as fh:
            fh.write(content)

    @staticmethod
    def parse_energy(path):
        """Last ``FINAL SINGLE POINT ENERGY`` in Ha."""
        matches = re.findall(r"FINAL SINGLE POINT ENERGY\s+([-\d.]+)", open(path).read())
        if not matches:
            raise RuntimeError(f"No 'FINAL SINGLE POINT ENERGY' in {path}")
        return float(matches[-1])

    def completed(self, path):
        return self.done_marker in tail(path)

    def array_command(self):
        return (f'if [ -f sp.out ] && tail -c 512 sp.out | grep -q "{self.done_marker}"; then\n'
                '    echo "sp.out already complete -- skipping"\n    exit 0\nfi\n'
                f"{self.binary} sp.inp > sp.out\n")

    @staticmethod
    def cleanup(work_dir):
        """Delete large scratch files; keep inputs and outputs."""
        for pattern in ("*.gbw", "*.densities", "*.ges", "*.prop", "*.qro", "*.tmp",
                        "*.pcgrad", "*.hess", "*.trj"):
            for path in glob.glob(os.path.join(work_dir, pattern)):
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    try:
                        os.remove(path)
                    except OSError:
                        pass

    def run(self, work_dir):
        """Run ``work_dir/sp.inp``, writing ``work_dir/sp.out``."""
        inp = os.path.abspath(os.path.join(work_dir, "sp.inp"))
        with open(os.path.join(work_dir, "sp.out"), "w") as fh:
            subprocess.run([self.binary, inp], cwd=work_dir, stdout=fh, stderr=subprocess.STDOUT, check=True)
