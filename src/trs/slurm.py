"""SLURM job-array submission and polling.

One finite-difference stencil is one job array: task ``i`` runs in
``<base_dir>/sp_<i:04d>``, whose input was written beforehand. Tasks whose
output already shows normal termination exit immediately (resume support).
"""

import os
import re
import subprocess
import time
from dataclasses import dataclass, field

ACTIVE_STATES = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING",
                 "RESIZING", "SUSPENDED", "REQUEUED", "SPECIAL_EXIT"}
FAILURE_STATES = {"FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL",
                  "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL", "DEADLINE"}


@dataclass
class SlurmSettings:
    """Resources of one single-point task."""
    partition: str = ""                    # "": the cluster default
    account: str = ""
    walltime: str = "04:00:00"
    mem_gb: float = 0            # total memory; used when mem_per_cpu_gb is 0
    mem_per_cpu_gb: float = 4
    n_tasks: int = 16
    cpus_per_task: int = 1
    modules: list = field(default_factory=list)
    extra_sbatch: list = field(default_factory=list)
    extra_setup: str = ""
    scratch_base: str = ""       # run each task in <scratch_base>/<job>_<task> and copy back
    poll_seconds: float = 60
    timeout_hours: float = 24
    max_concurrent: int = None   # --array=...%K throttle
    exclude_nodes: list = field(default_factory=list)


def classify_state(state):
    """Map a squeue/sacct state string to 'active', 'failed' or 'done'.

    sacct reports cancellations as ``CANCELLED by <uid>`` (``CANCELLED+`` when
    the column is truncated); only the first word, without a trailing ``+``,
    is the state.
    """
    word = state.split()[0].upper().rstrip("+") if state.strip() else "UNKNOWN"
    if word in ACTIVE_STATES or word == "UNKNOWN":
        return "active"
    if word in FAILURE_STATES:
        return "failed"
    return "done"


def array_spec(n_jobs, task_ids=None, max_concurrent=None):
    if task_ids is None:
        spec = f"0-{n_jobs - 1}"
    else:
        task_ids = sorted(set(int(t) for t in task_ids))
        if not task_ids:
            raise ValueError("task_ids must not be empty")
        spec = ",".join(str(t) for t in task_ids)
    return spec + (f"%{max_concurrent}" if max_concurrent else "")


def write_array_script(script_path, base_dir, n_jobs, commands, settings, job_name="trs_sp",
                       task_ids=None, copy_back=("sp.out", "sp.property.txt")):
    """Write the batch script for one job array over ``base_dir/sp_NNNN``."""
    s = settings
    base_dir = os.path.abspath(base_dir)
    log_dir = os.path.join(base_dir, "array_logs")
    os.makedirs(log_dir, exist_ok=True)
    lines = ["#!/bin/bash",
             f"#SBATCH --job-name={job_name}",
             f"#SBATCH --output={os.path.join(log_dir, 'slurm_%a.out')}",
             f"#SBATCH --error={os.path.join(log_dir, 'slurm_%a.err')}",
             f"#SBATCH --array={array_spec(n_jobs, task_ids, s.max_concurrent)}",
             f"#SBATCH --ntasks={s.n_tasks}",
             f"#SBATCH --cpus-per-task={s.cpus_per_task}"]
    if s.mem_per_cpu_gb and s.mem_per_cpu_gb > 0:
        lines.append(f"#SBATCH --mem-per-cpu={s.mem_per_cpu_gb}G")
    elif s.mem_gb and s.mem_gb > 0:
        lines.append(f"#SBATCH --mem={s.mem_gb}G")
    lines.append(f"#SBATCH --time={s.walltime}")
    if s.partition:
        lines.append(f"#SBATCH --partition={s.partition}")
    if s.account:
        lines.append(f"#SBATCH --account={s.account}")
    extra = list(s.extra_sbatch)
    if s.exclude_nodes:
        extra.append(f"--exclude={','.join(s.exclude_nodes)}")
    lines += [e if e.startswith("#SBATCH") else f"#SBATCH {e}" for e in extra]
    lines.append("")
    if s.modules:
        lines.append("module purge")
        lines += [f"module load {m}" for m in s.modules]
        lines.append("")
    if s.extra_setup.strip():
        lines += [s.extra_setup.strip(), ""]
    lines += ["TASK_ID=$SLURM_ARRAY_TASK_ID",
              f'WORK_DIR="{base_dir}/sp_$(printf %04d $TASK_ID)"',
              'cd "$WORK_DIR"', ""]
    if s.scratch_base:
        lines.append(
            f'JOB_SCRATCH="{s.scratch_base}/${{SLURM_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}"\n'
            'mkdir -p "$JOB_SCRATCH"\ncp -a . "$JOB_SCRATCH/"\ncd "$JOB_SCRATCH"\n\n'
            + commands.strip() + "\n\nEXIT_CODE=$?\n"
            f'for _f in {" ".join(copy_back)}; do\n    [ -f "$_f" ] && cp "$_f" "$WORK_DIR/"\ndone\n'
            "exit $EXIT_CODE")
    else:
        lines.append(commands.strip())
    lines.append("")
    with open(script_path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    os.chmod(script_path, 0o755)


def submit(script_path, work_dir=None):
    """``sbatch`` a script and return the job id."""
    result = subprocess.run(["sbatch", os.path.abspath(script_path)], cwd=work_dir,
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"sbatch failed ({result.returncode}) for {script_path}: "
                           f"{result.stderr.strip()!r}")
    match = re.search(r"Submitted batch job (\d+)", result.stdout)
    if not match:
        raise RuntimeError(f"Could not parse a job id from sbatch output {result.stdout!r}")
    return match.group(1)


def array_task_states(job_id):
    """``{task_id: state}`` from squeue (queued/running) and sacct (finished)."""
    jid = str(job_id)
    states = {}
    r = subprocess.run(["squeue", "-j", jid, "--format=%K|%T", "--noheader"],
                       capture_output=True, text=True)
    for line in r.stdout.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 2 and parts[0].isdigit():
            states[int(parts[0])] = parts[1]
    r = subprocess.run(["sacct", "-j", jid, "--format=JobID,State", "--noheader",
                        "--parsable2", "--allocations"], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        parts = line.split("|")
        if len(parts) >= 2:
            match = re.match(rf"^{re.escape(jid)}_(\d+)$", parts[0].strip())
            if match:
                states[int(match.group(1))] = parts[1].strip().upper()
    return states


def wait_for_array(job_id, task_ids, settings, log=print, query=array_task_states, sleep=time.sleep):
    """Block until every task in ``task_ids`` has finished; raise if any failed.

    A task absent from both squeue and sacct (scheduler lag) counts as active.
    """
    pending = set(int(t) for t in task_ids)
    n_total = len(pending)
    failed = {}
    start = time.monotonic()
    log(f"Waiting for SLURM array {job_id}: {n_total} tasks {sorted(pending)}")
    while pending:
        if (time.monotonic() - start) > settings.timeout_hours * 3600:
            raise RuntimeError(f"Timed out waiting for SLURM array {job_id}; "
                               f"pending tasks {sorted(pending)}")
        sleep(settings.poll_seconds)
        states = query(job_id)
        still = set()
        for t in pending:
            kind = classify_state(states.get(t, "UNKNOWN"))
            if kind == "active":
                still.add(t)
            elif kind == "failed":
                failed[t] = states[t]
        pending = still
        if pending:
            log(f"  SLURM array {job_id}: {n_total - len(pending) - len(failed)}/{n_total} "
                f"completed, {len(pending)} active, {len(failed)} failed "
                f"[{time.monotonic() - start:.0f}s]")
    if failed:
        raise RuntimeError(f"SLURM array {job_id} had failed tasks: {failed}")
    log(f"All {n_total} tasks of SLURM array {job_id} completed.")
