import pytest

from trs.slurm import SlurmSettings, array_spec, classify_state, wait_for_array, write_array_script


@pytest.mark.parametrize("state, kind", [
    ("CANCELLED by 12345", "failed"),     # regression: sacct appends 'by <uid>'
    ("CANCELLED+", "failed"), ("FAILED", "failed"), ("TIMEOUT", "failed"), ("OUT_OF_MEMORY", "failed"),
    ("RUNNING", "active"), ("PENDING", "active"), ("", "active"), ("COMPLETED", "done")])
def test_classify_state(state, kind):
    assert classify_state(state) == kind


def test_array_spec():
    assert array_spec(5) == "0-4"
    assert array_spec(5, [3, 1, 3], max_concurrent=2) == "1,3%2"


def test_wait_for_array_reports_failures():
    seq = iter([{0: "RUNNING", 1: "PENDING"}, {0: "COMPLETED", 1: "CANCELLED by 7"}])
    s = SlurmSettings(poll_seconds=0)
    with pytest.raises(RuntimeError, match="failed tasks"):
        wait_for_array(1, [0, 1], s, log=lambda *a: None, query=lambda j: next(seq), sleep=lambda t: None)


def test_wait_for_array_treats_missing_tasks_as_active():
    seq = iter([{}, {0: "COMPLETED"}])
    wait_for_array(1, [0], SlurmSettings(poll_seconds=0), log=lambda *a: None,
                   query=lambda j: next(seq), sleep=lambda t: None)


def test_array_script(tmp_path):
    s = SlurmSettings(account="acct", modules=["molpro"], exclude_nodes=["n1"], max_concurrent=4)
    p = tmp_path / "a.sh"
    write_array_script(p, tmp_path, 7, "molpro sp.inp\n", s, task_ids=[0, 6])
    text = p.read_text()
    assert "#SBATCH --array=0,6%4" in text and "module load molpro" in text and "sp_$(printf" in text
