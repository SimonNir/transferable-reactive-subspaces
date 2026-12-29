"""Extract the compact test fixtures and example surrogates from the paper's data folder.

    python scripts/make_test_fixtures.py /path/to/trs_data_release

Values are parsed from the deposited files and stored unchanged (nothing is
recomputed). Writes ``tests/data/`` (with ``PROVENANCE.md``, which records the
file and line range of every item) and ``examples/surrogates/``.
"""

import csv
import gzip
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from trs.backends.molpro import MolproBackend  # noqa: E402
from trs.geometry import read_xyz  # noqa: E402
from trs.replay import converged_in_log, read_geometric_steps, read_grad_lines, read_trajectory  # noqa: E402

OUT = HERE / "tests" / "data"
LOG_KEYS = ("step", "drms", "dmax", "trust", "grms", "gmax", "energy", "dE", "quality")
PROVENANCE = []   # (fixture, field, run and job, data-folder file, lines)

# fixture name -> (data folder, job, controller log, geomeTRIC log, frames file, store frames)
TRS = "03_trs_optimizations"
REF = "04_reference_optimizations"
SEGMENTS = {
    "claisen_d14": (f"{TRS}/claisen_d14", "5581185", "geometric_opt.log", True),
    "claisen_d23": (f"{TRS}/claisen_d23", "5581186", "geometric_opt.log", True),
    "claisen_d31": (f"{TRS}/claisen_d31", "5581187", "geometric_opt.log", True),
    "claisen_full": (f"{REF}/claisen_full", "5570440", "geometric_opt.log", True),
    "cope_d3": (f"{TRS}/cope_d3", "10985414", "geometric_opt.log", True),
    "cope_d13": (f"{TRS}/cope_d13", "11376584", "geometric_opt.log", True),
    "cope_d37": (f"{TRS}/cope_d37", "11376587", "geometric_opt.log", True),
    "cope_d3_coupled": (f"{TRS}/cope_d3_coupled", "10985411", "geometric_opt.log", True),
    "cope_d13_coupled": (f"{TRS}/cope_d13_coupled", "6265842", "geometric_opt.log", True),
    "cope_d37_coupled": (f"{TRS}/cope_d37_coupled", "6301835", "geometric_opt.log", True),
    "cope_full": (f"{REF}/cope_full", "6233043", "geometric_opt.log", True),
    "cope_full_uncapped": (f"{REF}/cope_full", "6085740", "geometric_opt_2.log", False),
}
SURROGATES = {"cyclobutene_b3lyp": ("cyclobutene_b3lyp", "job"), "cyclobutene_cas_4_4": ("cyclobutene_casscf44", "job"),
              "claisen": ("claisen_b3lyp", "optts_irc"), "cope": ("cope_1phenyl_b3lyp", "optts_irc")}


def note(fixture, fieldname, run, rel, lines="all"):
    PROVENANCE.append((fixture, fieldname, run, rel, lines))


def line_range(path, predicate):
    hits = [i for i, line in enumerate(open(path, errors="replace"), 1) if predicate(line)]
    return f"{hits[0]}–{hits[-1]}" if hits else "none"


def geometric_fixture(data, name, rel, job, log, frames):
    folder = data / rel
    run = folder / "geometric_run"
    ctrl = folder / f"controller_{job}.out"
    out = {}
    out["gradients_bohr"] = np.array([g for _, g in read_grad_lines(ctrl)])
    note(name, "gradients_bohr", f"{rel}, job {job}", f"{rel}/controller_{job}.out",
         line_range(ctrl, lambda s: s.startswith("[GRAD iter=")))
    # energies geomeTRIC used without the PNO level offset (raw minus adjusted, Ha)
    adjusted = [(float(m[1]), float(m[2])) for m in re.finditer(
        r"raw E (\S+) adjusted E (\S+) .*ENERGY ADJUSTED", ctrl.read_text())]
    if adjusted:
        out["level_offsets"] = np.array([abs(a - b) for a, b in adjusted])
        note(name, "level_offsets", f"{rel}, job {job}", f"{rel}/controller_{job}.out",
             line_range(ctrl, lambda s: "ENERGY ADJUSTED" in s))
    steps = read_geometric_steps(run / log)
    for k in LOG_KEYS:
        out[f"log_{k}"] = np.array([np.nan if s.get(k) is None else s[k] for s in steps], float)
    out["log_trust_flag"] = np.array([s.get("trust_flag", "") for s in steps], "U1")
    out["converged"] = np.array(converged_in_log(run / log))
    note(name, "log_*, converged", f"{rel}, job {job}", f"{rel}/geometric_run/{log}",
         line_range(run / log, lambda s: " : Gradient" in s or " : Displace" in s or "Converged!" in s))
    if frames:
        symbols, x, energies = read_trajectory(run / "trajectory_target_energies.xyz")
        out.update(symbols=np.array(symbols), frames=x, energies=energies)
        note(name, "symbols, frames, energies", f"{rel}, job {job}",
             f"{rel}/geometric_run/trajectory_target_energies.xyz")
        for key, fname in (("H0_bohr", "initial_hessian_cart_bohr.txt"), ("H_final_bohr", "final_bofill_hessian_cart.txt")):
            out[key] = np.loadtxt(run / fname)
            note(name, key, f"{rel}, job {job}", f"{rel}/geometric_run/{fname}")
        if (run / "saddle_aligned.xyz").exists():
            out["start"] = read_xyz(run / "saddle_aligned.xyz")[1][0]
            note(name, "start", rel, f"{rel}/geometric_run/saddle_aligned.xyz")
    np.savez_compressed(OUT / "geometric" / f"{name}.npz", **out)


def cartesian_fixture(data, name, rel):
    run = data / rel
    z = np.load(run / "trs_opt" / "trs_opt_result.npz")
    rows = list(csv.DictReader(open(run / "trs_opt" / "trs_opt_stats.csv")))
    d = len(z["g_final"])
    hz, net = np.load(run / "hessian_dft.npz"), np.load(run / "network_parameters.npz")
    np.savez_compressed(
        OUT / "cartesian" / f"{name}.npz",
        W=net["components"][:d].T @ hz["active_eigvecs"], curvatures=hz["eigvals"], H0_reduced=hz["H_active"],
        start=read_xyz(run / "saddle_dft_aligned.xyz")[1][0],
        c=np.array([[float(r[f"c{i}"]) for i in range(d)] for r in rows]),
        trust=np.array([float(r["trust_Ang"]) for r in rows]),
        energies=np.array([float(r["energy_Ha"]) for r in rows]),
        accepted=np.array([r["accepted"] == "Y" for r in rows]),
        grad_rms_last=float(rows[-1]["rms_grad_Ha_per_Ang"]), grad_max_last=float(rows[-1]["max_grad_Ha_per_Ang"]),
        g_final=z["g_final"], grad_norms=z["grad_norms"], H_final=z["H_final"], eigvals_final=z["eigvals"],
        n_single_points=int(z["n_orca_evals"]))
    note(name, "W, curvatures, H0_reduced", rel, f"{rel}/hessian_dft.npz, network_parameters.npz")
    note(name, "start", rel, f"{rel}/saddle_dft_aligned.xyz")
    note(name, "c, trust, energies, accepted, grad_*_last", rel, f"{rel}/trs_opt/trs_opt_stats.csv")
    note(name, "g_final, grad_norms, H_final, eigvals_final, n_single_points", rel, f"{rel}/trs_opt/trs_opt_result.npz")


def gradient_check(data):
    rel = "05_diagnostics/cope_full_gradient_check/geometric_run"
    run, dst = data / rel, OUT / "gradient_check_cope"
    dst.mkdir(parents=True, exist_ok=True)
    sps = sorted(p for p in (run / "iter_0000").glob("sp_[0-9]*") if p.is_dir())
    z = np.load(run / "gradcheck_result.npz")
    j = json.loads((run / "gradcheck_result.json").read_text())
    found = [MolproBackend.parse_diagnostics(sp / "sp.out") for sp in sps]
    np.savez_compressed(dst / "gradient_check.npz",
                        energies=np.array([MolproBackend.parse_energy(sp / "sp.out") for sp in sps]),
                        hf=np.array([f["hf"] for f in found]), pairs=np.array([f["pairs"] for f in found]),
                        W=z["V_eta"], curvatures=z["eigvals"], g_dir=z["g_modes"],
                        **{k: j[k] for k in ("E_center", "g_rms", "g_max", "deltas_min", "deltas_max")})
    note("gradient_check", "energies, hf, pairs", "Cope full-space gradient check, job 5630620", f"{rel}/iter_0000/sp_*/sp.out")
    note("gradient_check", "W, curvatures, g_dir, E_center, g_rms, g_max, deltas_*", "job 5630620",
         f"{rel}/gradcheck_result.npz, gradcheck_result.json")
    for i in (0, 1, 144):
        text = (sps[i] / "sp.inp").read_text().splitlines(keepends=True)
        title = next(k for k, line in enumerate(text) if "single point" in line)
        text[title] = text[title].replace(text[title].strip().split()[-3], "TRS")
        (dst / f"sp_{i:04d}.inp").write_text("".join(text))
        note("gradient_check", f"sp_{i:04d}.inp (title line renamed)", "job 5630620", f"{rel}/iter_0000/sp_{i:04d}/sp.inp")
    lines = (sps[1] / "sp.out").read_text().splitlines()
    keep = [s for s in lines if s.lstrip().startswith(("!", "Number of ")) or "Molpro calculation terminated" in s]
    (dst / "sp_0001_excerpt.out").write_text("\n".join(keep) + "\n")
    note("gradient_check", "sp_0001_excerpt.out", "job 5630620", f"{rel}/iter_0000/sp_0001/sp.out",
         "result lines ('!'), pair counts, and termination line")


def offset_stencils(data):
    """Displaced energies of the reported Cope d = 13 run, which has PNO offsets at steps 3, 5 and 6."""
    rel = "05_diagnostics/finite_difference_energies/cope_energies.jsonl.gz"
    with gzip.open(data / rel, "rt") as fh:
        rows = [r for r in map(json.loads, fh) if r["run"] == "cope_d13"]
    n, m = 1 + max(r["iteration"] for r in rows), 1 + max(r["point"] for r in rows)
    out = dict(energies=np.full((n, m), np.nan), hf=np.full((n, m), np.nan), pairs=np.zeros((n, m, 4), int))
    for r in rows:
        at = r["iteration"], r["point"]
        out["energies"][at], out["hf"][at], out["pairs"][at] = r["energy"], r["hf"], r["pairs"]
    np.savez_compressed(OUT / "cope_d13_stencils.npz", **out)
    note("cope_d13_stencils", "energies, hf, pairs", "03_trs_optimizations/cope_d13, job 11376584", rel)


def surrogates(data):
    for key, (src, stem) in SURROGATES.items():
        dst = (OUT / "surrogates" if key == "cyclobutene_cas_4_4" else HERE / "examples" / "surrogates") / key
        dst.mkdir(parents=True, exist_ok=True)
        for f in (f"{stem}.xyz", f"{stem}.hess", f"{stem}_IRC_Full_trj.xyz"):
            shutil.copyfile(data / "02_surrogate_pathways" / src / f, dst / f)
        note(f"surrogates/{key}", "TS, Hessian, IRC", "surrogate calculation", f"02_surrogate_pathways/{src}/")


def main(data):
    data = Path(data)
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "geometric").mkdir(parents=True)
    (OUT / "cartesian").mkdir()
    for name, (rel, job, log, frames) in SEGMENTS.items():
        geometric_fixture(data, name, rel, job, log, frames)
    arch = f"{REF}/cope_full/geometric_run/archive_prescreen_20260908_164449/trajectory_target_energies.xyz"
    np.savez_compressed(OUT / "geometric" / "cope_full_first_segment.npz", frames=read_trajectory(data / arch)[1])
    note("cope_full_first_segment", "frames", "Cope reference, job 5991003", arch)
    for method, folder in (("b3lyp", "b3lyp"), ("casscf", "casscf")):
        for d in ((5, 9, 15) if method == "b3lyp" else (6, 11, 17)):
            cartesian_fixture(data, f"cyclobutene_{method}_d{d}", f"{TRS}/cyclobutene_{folder}_d{d}")
    gradient_check(data)
    offset_stencils(data)
    surrogates(data)

    with open(OUT / "PROVENANCE.md", "w") as fh:
        fh.write("# Origin of the test fixtures\n\nExtracted by `scripts/make_test_fixtures.py` from the data "
                 "archive of the paper; paths are relative to that archive. Arrays are stored unchanged.\n\n"
                 "Units: geometries Å, energies Ha, `gradients_bohr` Ha/a0, `*_bohr` Hessians Ha/a0², reduced "
                 "Hessians and curvatures Ha/Å². `log_*` are the per-step columns of the geomeTRIC log "
                 "(NaN where the step has no such value).\n\n"
                 "| Fixture | Fields | Run | File | Lines |\n|---|---|---|---|---|\n")
        for row in PROVENANCE:
            fh.write("| " + " | ".join(row) + " |\n")


if __name__ == "__main__":
    main(sys.argv[1])
