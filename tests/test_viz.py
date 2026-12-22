"""Each viewer and plot renders to a temporary file."""
import json

import numpy as np
import pytest

from conftest import DATA, EXAMPLES, Segment
from trs.viz import convergence, modes
from trs.workflow import load_config

CLAISEN = EXAMPLES / "claisen_d14" / "config.py"


@pytest.mark.parametrize("kind, n", [("pc", 14), ("trs", 14), ("hessian", 36)])
def test_mode_viewer(tmp_path, kind, n):
    out = tmp_path / "m.html"
    modes.main([str(CLAISEN), "--kind", kind, "-o", str(out)])
    page = out.read_text(encoding="utf-8")
    data = json.loads(page.split("const DATA = ", 1)[1].split(";\n", 1)[0])
    assert len(data["modes"]) == n and len(data["atoms"]) == 14 and data["bonds"]
    assert np.linalg.norm(data["modes"][0]["vectors"]) == pytest.approx(1.0)


def test_viewer_escapes_its_title(tmp_path):
    modes.write_viewer(tmp_path / "m.html", ["H"], [[0, 0, 0]], np.ones((1, 1, 3)), ["a"], ["b"],
                       title="<script>")
    assert "<title>&lt;script&gt;</title>" in (tmp_path / "m.html").read_text()


@pytest.mark.parametrize("flags", [[], ["--stiffness"]])
def test_subspace_map(tmp_path, flags):
    pytest.importorskip("matplotlib")
    from trs.viz import subspace_map
    out = tmp_path / "map.png"
    subspace_map.main([str(CLAISEN), "-o", str(out)] + flags)
    assert out.stat().st_size > 10_000


def test_convergence_plot_of_a_geometric_run(tmp_path):
    pytest.importorskip("matplotlib")
    seg = Segment("claisen_d14")
    lines = []
    for r in seg.steps():
        if r["step"]:
            lines.append(f"Step {r['step']} : Displace = {r['drms']:.3e}/{r['dmax']:.3e} (rms/max) Trust = "
                         f"{r['trust']:.3e} (=) Grad = {r['grms']:.3e}/{r['gmax']:.3e} (rms/max) E (change) = "
                         f"{r['energy']:.10f} (+0.0e+00) Quality = 1.000")
        else:
            lines.append(f"Step 0 : Gradient = {r['grms']:.3e}/{r['gmax']:.3e} (rms/max) Energy = "
                         f"{r['energy']:.10f}")
    (tmp_path / "geometric_opt.log").write_text("\n".join(lines) + "\n")
    kind, data, thresholds = convergence.read_history(str(tmp_path))
    assert kind == "tric" and len(data["energy"]) == len(seg.log_step) and thresholds["grms"] > 0
    convergence.main([str(tmp_path)])
    assert (tmp_path / "convergence.png").stat().st_size > 10_000


def test_convergence_plot_of_a_cartesian_run(tmp_path):
    pytest.importorskip("matplotlib")
    from trs.workflow import write_history
    history = [dict(iteration=i, energy=-1.0 - i * 1e-3, g=np.ones(3) / 10 ** i, dx=np.ones(3) / 10 ** i,
                    trust=0.1, accepted=True) for i in range(3)]
    write_history(tmp_path / "history.csv", history)
    out = convergence.plot_convergence(str(tmp_path), str(tmp_path / "c.png"))
    assert (tmp_path / "c.png").stat().st_size > 10_000 and out.endswith("c.png")


def test_load_config_makes_paths_absolute():
    cfg = load_config(CLAISEN)
    assert all(str(EXAMPLES) in cfg["surrogate"][k] for k in ("path", "ts", "hessian"))
    assert DATA.exists()
