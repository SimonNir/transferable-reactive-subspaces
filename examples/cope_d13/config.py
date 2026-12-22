"""Cope rearrangement of 1-phenyl-1,5-hexadiene, alpha = 1e-3 (d = 13), geomeTRIC (TRIC).

Restates the protocol of the reported run (data archive:
03_trs_optimizations/cope_d13), legacy settings included.
Target level: PNO-LCCSD(T)/VTZ with Molpro, single points submitted to SLURM.

    python -m trs.workflow examples/cope_d13/config.py
"""

CONFIG = {
    "name": "cope_d13",
    "surrogate": {"path": "../surrogates/cope/optts_irc_IRC_Full_trj.xyz",
                  "ts": "../surrogates/cope/optts_irc.xyz",
                  "hessian": "../surrogates/cope/optts_irc.hess"},
    "alpha": 0.001,
    "ang_to_bohr": 1.88973,        # legacy constant of the reported runs
    "steps": "error_dependent",
    "backend": {"name": "molpro", "commands": "basis=VTZ\n\n{hf}\n{pno-lccsd(t)}", "preamble": "memory,600,m",
                "nprocs": 16},
    "execution": {"mode": "slurm", "warm_start": True, "resume_check": "warn",
                  "slurm": {"walltime": "06:00:00", "mem_per_cpu_gb": 16, "n_tasks": 16,
                            "modules": ["molpro"],   # adapt to your site
                            "extra_sbatch": ["--nodes=1"], "timeout_hours": 10}},
    "optimizer": "tric",
    "settings": {"trust": 0.01, "trust_max": 0.03, "trust_min": 1e-4 / 1.88973, "max_iter": 300,
                 "trust_cap": "gradient_converged",   # legacy geomeTRIC patch of the reported run
                 "omitted_hessian": "surrogate"},     # optimizer Hessian of the reported run
    "output_dir": "run",
}
