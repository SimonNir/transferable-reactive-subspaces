"""Recompute the ESI table of TS energies, internal-distance metrics and costs.

    python analysis/table_internal_metrics.py /path/to/trs_data_release [out.csv]

Reads only the data folder. For every system the reference is the
full-dimensional target-level saddle: the highest-energy frame of the CCSD(T)
IRC for cyclobutene (the ORCA OptTS saddles lie within 0.09 mÅ of it), and the
last geometry of the full-space geomeTRIC run for Claisen and Cope.

Metrics (mÅ): d_DM, RMS error over all interatomic distances; contact, the same
over pairs closer than 1.45 x the sum of covalent radii in the reference;
Cart., Kabsch-aligned all-atom RMSD. Cost: executed target-level single points,
(2d + 1) per gradient for geomeTRIC runs (d = 3N - 6 for full space), the stored count for the Cartesian
runs.
"""

import csv
import sys
from pathlib import Path

import numpy as np

from trs.geometry import distance_matrix_rmsd, kabsch_rmsd, read_xyz
from trs.replay import read_trajectory
from trs.units import HARTREE_TO_KCAL

COVALENT_RADII = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57}


def contact_rmse(symbols, x, ref):
    i, j = np.triu_indices(len(ref), k=1)
    r_ref = np.linalg.norm(ref[i] - ref[j], axis=1)
    cut = 1.45 * np.array([COVALENT_RADII[symbols[a]] + COVALENT_RADII[symbols[b]] for a, b in zip(i, j)])
    err = np.linalg.norm(x[i] - x[j], axis=1) - r_ref
    return float(np.sqrt(np.mean(err[r_ref <= cut] ** 2)))


def row(system, label, d, energy, e_ref, symbols, x, ref, cost):
    return {"system": system, "label": label, "d": d,
            "abs_dE_kcal_mol": abs(energy - e_ref) * HARTREE_TO_KCAL,
            "d_DM_mA": 1e3 * distance_matrix_rmsd(x, ref),
            "contact_mA": 1e3 * contact_rmse(symbols, x, ref),
            "cart_mA": 1e3 * kabsch_rmsd(x, ref), "SPs": cost}


def cyclobutene(data, method, runs):
    sym, frames, comments = read_xyz(data / "02_surrogate_pathways/cyclobutene_ccsdt_reference_irc/job_IRC_Full_trj.xyz")
    energies = np.array([float(c.split("E")[-1]) for c in comments])
    ref, e_ref = frames[np.argmax(energies)], energies.max()
    surr = {"B3LYP": "cyclobutene_b3lyp", "CASSCF": "cyclobutene_casscf44"}[method]
    _, sframes, scomments = read_xyz(data / "02_surrogate_pathways" / surr / "job_IRC_Full_trj.xyz")
    start = sframes[np.argmax([float(c.split("E")[-1]) for c in scomments])]
    rows = []
    for k, (name, d) in enumerate(runs):
        z = np.load(data / "03_trs_optimizations" / name / "trs_opt/trs_opt_result.npz")
        if k == 0:
            rows.append(row("cyclobutene", f"{method} geometry", "", float(z["energies"][0]), e_ref, sym, start, ref, 1))
        rows.append(row("cyclobutene", f"{method}, {name}", d, float(z["energies"][-1]), e_ref, sym,
                        np.asarray(z["geom_final"]).reshape(-1, 3), ref, int(z["n_orca_evals"])))
    return rows


def geometric(data, system, runs, full):
    def final(folder):
        run = folder / "geometric_run"
        sym, frames, energies = read_trajectory(run / "trajectory_target_energies.xyz")
        optim = read_xyz(run / "geometric_opt_optim.xyz")[1]
        return sym, frames, energies, optim[-1]

    sym, frames, energies, ref = final(data / "04_reference_optimizations" / full)
    e_ref = energies[-1]
    rows = []
    for k, (name, d) in enumerate(runs):
        _, f, e, x = final(data / "03_trs_optimizations" / name)
        if k == 0:
            # Metrics at the surrogate saddle as stored; its energy was computed at f[0], the
            # same geometry after geomeTRIC's Bohr round trip (2 ppm smaller, see BUGS B9).
            start = read_xyz(data / "03_trs_optimizations" / name / "geometric_run/saddle_aligned.xyz")[1][0]
            rows.append(row(system, "B3LYP geometry", "", e[0], e_ref, sym, start, ref, 1))
        rows.append(row(system, name, d, e[-1], e_ref, sym, x, ref, len(e) * (2 * d + 1)))
    n_int = 3 * len(sym) - 6   # the full-space basis excludes rigid-body motion
    rows.append(row(system, full, n_int, e_ref, e_ref, sym, ref, ref, len(energies) * (2 * n_int + 1)))
    return rows


def main(data, out=None):
    data = Path(data)
    rows = (cyclobutene(data, "B3LYP", [("cyclobutene_b3lyp_d5", 5), ("cyclobutene_b3lyp_d9", 9), ("cyclobutene_b3lyp_d15", 15)])
            + cyclobutene(data, "CASSCF", [("cyclobutene_casscf_d6", 6), ("cyclobutene_casscf_d11", 11), ("cyclobutene_casscf_d17", 17)])
            + geometric(data, "claisen", [("claisen_d14", 14), ("claisen_d23", 23), ("claisen_d31", 31)], "claisen_full")
            + geometric(data, "cope", [("cope_d3", 3), ("cope_d13", 13), ("cope_d37", 37)], "cope_full"))
    out = Path(out) if out else data / "08_figure_and_table_data" / "esi_internal_metrics_recomputed.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['system']:12s} {r['label']:28s} {str(r['d']):>3s} {r['abs_dE_kcal_mol']:9.4f} "
              f"{r['d_DM_mA']:8.3f} {r['contact_mA']:8.3f} {r['cart_mA']:8.3f} {r['SPs']:6d}")


if __name__ == "__main__":
    main(*sys.argv[1:])
