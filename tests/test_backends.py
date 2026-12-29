import numpy as np
import pytest

from trs.backends import MolproBackend, OrcaBackend, make_backend
from trs.execution import read_input_geometry


def test_molpro_energy_from_stored_output(data):
    d = data / "gradient_check_cope"
    E = np.load(d / "gradient_check.npz")["energies"]
    assert MolproBackend.parse_energy(d / "sp_0001_excerpt.out") == E[1]
    assert MolproBackend().completed(d / "sp_0001_excerpt.out")


def test_molpro_diagnostics_from_stored_output(data, tmp_path):
    d = data / "gradient_check_cope"
    z = np.load(d / "gradient_check.npz")
    found = MolproBackend.parse_diagnostics(d / "sp_0001_excerpt.out")
    # the output prints the counts before and after the classes are assigned; the last ones count
    assert found == {"hf": z["hf"][1], "pairs": (322, 105, 58, 11)} and tuple(z["pairs"][1]) == found["pairs"]
    p = tmp_path / "sp.out"
    p.write_text(" !RHF STATE 1.1 Energy  -1.0\n !CCSD(T) total energy  -1.1\n")
    assert MolproBackend.parse_diagnostics(p) is None               # canonical method: energy-only procedure


def test_molpro_parser_skips_non_energy_result_lines(tmp_path):
    # regression: a trailing '!' line that is not an energy
    p = tmp_path / "sp.out"
    p.write_text(" !PNO-LCCSD(T) total energy          -464.731315023082\n"
                 " !RHF STATE 1.1 Dipole moment          0.1 0.2 -0.31\n")
    assert MolproBackend.parse_energy(p) == -464.731315023082


def test_molpro_input_round_trip_and_layout(data, tmp_path):
    src = data / "gradient_check_cope" / "sp_0001.inp"
    x = read_input_geometry(src)
    symbols = [line.split()[0] for line in src.read_text().split("geometry={")[1].splitlines()[3:3 + len(x)]]
    out = tmp_path / "sp.inp"
    MolproBackend().write_input(out, symbols, x, guess_file="guess.orb")
    assert out.read_text() == src.read_text()
    assert np.array_equal(read_input_geometry(out), x)


def test_orca_input_has_no_indentation_and_reads_back(tmp_path, rng):
    x = rng.normal(size=(3, 3))
    p = tmp_path / "sp.inp"
    OrcaBackend(keywords="! CCSD(T) cc-pVTZ TightSCF", nprocs=4).write_input(p, ["O", "H", "H"], x, guess_file="guess.gbw")
    text = p.read_text()
    assert text.startswith("! CCSD(T) cc-pVTZ TightSCF MORead\n%pal nprocs 4 end\n%moinp \"guess.gbw\"\n* xyz 0 1\n")
    assert np.abs(read_input_geometry(p) - x).max() < 1e-10


def test_orca_energy_parser(tmp_path):
    p = tmp_path / "sp.out"
    p.write_text("FINAL SINGLE POINT ENERGY      -155.000000000001\n...\n"
                 "FINAL SINGLE POINT ENERGY      -155.622036267983\n****ORCA TERMINATED NORMALLY****\n")
    assert OrcaBackend.parse_energy(p) == -155.622036267983 and OrcaBackend().completed(p)
    with pytest.raises(RuntimeError):
        (tmp_path / "bad.out").write_text("nothing")
        OrcaBackend.parse_energy(tmp_path / "bad.out")


def test_make_backend():
    assert isinstance(make_backend("molpro", nprocs=2), MolproBackend)
