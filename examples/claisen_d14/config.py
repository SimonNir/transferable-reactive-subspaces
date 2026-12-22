"""Claisen rearrangement, alpha = 1e-3 (d = 14), geomeTRIC (TRIC).

Restates the protocol of the reported run (data archive:
03_trs_optimizations/claisen_d14), legacy settings included.
Target level: CCSD(T)/cc-pVTZ with ORCA, single points submitted to SLURM.

    python -m trs.workflow examples/claisen_d14/config.py
"""

CONFIG = {
    "name": "claisen_d14",
    "surrogate": {"path": "../surrogates/claisen/optts_irc_IRC_Full_trj.xyz",
                  "ts": "../surrogates/claisen/optts_irc.xyz",
                  "hessian": "../surrogates/claisen/optts_irc.hess"},
    "alpha": 0.001,
    "ang_to_bohr": 1.88973,        # legacy constant of the reported runs
    "steps": "error_dependent",
    "backend": {"name": "orca", "keywords": "! CCSD(T) cc-pVTZ TightSCF", "extra_input": "%maxcore 4000",
                "nprocs": 16},
    "execution": {"mode": "slurm", "warm_start": True, "resume_check": "warn",
                  "slurm": {"walltime": "08:00:00", "mem_per_cpu_gb": 8, "n_tasks": 16,
                            "modules": ["orca"],   # adapt to your site
                            "extra_sbatch": ["--nodes=1"]}},
    "optimizer": "tric",
    "settings": {"trust": 0.159, "trust_max": 0.159, "trust_min": 1e-4 / 1.88973,
                 # ORCA TightOpt thresholds
                 "grad_rms": 3e-05, "grad_max": 0.0001, "disp_rms": 6.0e-4 / 1.88973, "disp_max": 1.0e-3 / 1.88973,
                 "energy": 1e-06, "max_iter": 50,
                 "trust_cap": "none",             # stock geomeTRIC trust radius
                 "omitted_hessian": "confined"},  # optimizer Hessian confines steps to the subspace
    "output_dir": "run",
}
