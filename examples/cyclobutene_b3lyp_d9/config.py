"""Cyclobutene ring opening, B3LYP surrogate, alpha = 1e-3 (d = 9), Cartesian P-RFO/Bofill.

Restates the protocol of the reported run (data archive:
03_trs_optimizations/cyclobutene_b3lyp_d9), legacy settings included.
Target level: CCSD(T)/cc-pVTZ with ORCA, single points submitted to SLURM.

    python -m trs.workflow examples/cyclobutene_b3lyp_d9/config.py
"""

CONFIG = {
    "name": "cyclobutene_b3lyp_d9",
    "surrogate": {"path": "../surrogates/cyclobutene_b3lyp/job_IRC_Full_trj.xyz",
                  "ts": "../surrogates/cyclobutene_b3lyp/job.xyz",
                  "hessian": "../surrogates/cyclobutene_b3lyp/job.hess"},
    "alpha": 0.001,
    "ang_to_bohr": 1.88973,        # legacy constant of the reported runs
    "steps": "fixed",
    "backend": {"name": "orca", "keywords": "! CCSD(T) cc-pVTZ TightSCF", "extra_input": "%maxcore 4000",
                "nprocs": 16},
    "execution": {"mode": "slurm", "warm_start": True, "resume_check": "warn",
                  "slurm": {"walltime": "08:00:00", "mem_per_cpu_gb": 8, "n_tasks": 16,
                            "modules": ["orca"],   # adapt to your site
                            "extra_sbatch": ["--nodes=1"]}},
    "optimizer": "cartesian",
    "settings": {"trust": 0.159, "trust_max": 0.159},
    "output_dir": "run",
}
