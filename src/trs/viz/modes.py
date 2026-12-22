"""Interactive HTML viewer of displacement modes (3Dmol.js, loaded from a CDN when the page opens)."""

import argparse
import html
import json

import numpy as np

from ..geometry import read_xyz
from ..hessian import read_hessian_ang, rigid_body_complement
from ..subspace import align_to_path, build_subspace, fit_path_pca
from ..units import ANG_TO_BOHR
from ..workflow import load_config

CDN = "https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.4.2/3Dmol-min.js"
COLORS = {"H": "#d8d8d8", "C": "#808080", "N": "#3060f8", "O": "#ff2020", "S": "#e8e800",
          "F": "#80e050", "Cl": "#20e020", "P": "#ff8000", "Br": "#a02020"}

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<script src="__CDN__"></script>
<style>
body { margin: 0; overflow: hidden; font-family: sans-serif; }
#view { width: 100vw; height: 100vh; position: relative; }
#panel { position: fixed; top: 16px; right: 16px; z-index: 10; background: #18181be0; color: #eee;
         padding: 14px 18px; border-radius: 10px; min-width: 250px; }
#label { font-size: 22px; font-weight: bold; }
#meta { font-size: 12px; color: #bbb; margin: 6px 0 10px; }
button { font-size: 15px; padding: 4px 14px; }
</style></head><body>
<div id="view"></div>
<div id="panel"><div>__TITLE__</div><div id="label"></div><div id="meta"></div>
<button id="prev">&#9664;</button> <span id="count"></span> <button id="next">&#9654;</button></div>
<script>
const DATA = __DATA__;
const viewer = $3Dmol.createViewer(document.getElementById("view"), {backgroundColor: "white"});
const xyz = p => ({x: p[0], y: p[1], z: p[2]});
DATA.atoms.forEach(a => viewer.addSphere({center: xyz(a.pos), radius: a.radius, color: a.color}));
DATA.bonds.forEach(([i, j]) => viewer.addCylinder({start: xyz(DATA.atoms[i].pos), end: xyz(DATA.atoms[j].pos),
                                                   radius: 0.05, color: "#888", fromCap: 1, toCap: 1}));
let arrows = [], current = 0;
function show(k) {
  current = (k + DATA.modes.length) % DATA.modes.length;
  arrows.forEach(s => viewer.removeShape(s));
  arrows = [];
  const mode = DATA.modes[current];
  mode.vectors.forEach((v, i) => {
    if (Math.hypot(...v) * DATA.scale < 0.02) return;
    const p = DATA.atoms[i].pos;
    arrows.push(viewer.addArrow({start: xyz(p), end: xyz(p.map((c, a) => c + DATA.scale * v[a])),
                                 radius: 0.05, color: mode.color}));
  });
  document.getElementById("label").textContent = mode.label;
  document.getElementById("meta").textContent = mode.meta;
  document.getElementById("count").textContent = (current + 1) + " / " + DATA.modes.length;
  viewer.render();
}
document.getElementById("prev").onclick = () => show(current - 1);
document.getElementById("next").onclick = () => show(current + 1);
document.addEventListener("keydown", e => {
  if (e.key === "ArrowLeft") show(current - 1);
  if (e.key === "ArrowRight") show(current + 1);
});
viewer.zoomTo();
show(0);
</script></body></html>
"""


def write_viewer(path, symbols, positions, modes, labels, details, colors=None, title="Modes",
                 scale=2.0, bond_distance=1.7):
    """Write a self-contained page stepping through ``modes`` (n_modes, n_atoms, 3) on one structure (Å).

    Arrow length is ``scale`` times the displacement vector. Use the arrow keys or buttons to
    step; the camera stays put.
    """
    x = np.asarray(positions, float)
    modes = np.asarray(modes, float).reshape(len(labels), len(symbols), 3)
    colors = colors or ["#d1495b" if k == 0 else "#2a7ab0" for k in range(len(labels))]
    data = dict(
        scale=scale,
        atoms=[dict(pos=p.tolist(), color=COLORS.get(s, "#33cc33"), radius=0.15 if s == "H" else 0.22)
               for s, p in zip(symbols, x)],
        bonds=[[i, j] for i in range(len(x)) for j in range(i + 1, len(x))
               if np.linalg.norm(x[i] - x[j]) < bond_distance],
        modes=[dict(label=l, meta=m, color=c, vectors=v.tolist())
               for l, m, c, v in zip(labels, details, colors, modes)])
    page = PAGE.replace("__TITLE__", html.escape(title)).replace("__CDN__", CDN).replace(
        "__DATA__", json.dumps(data).replace("<", "\\u003c"))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(page)


def surrogate_modes(cfg, kind="pc", max_modes=None):
    """``(symbols, positions, modes, labels, details)`` for a configuration's surrogate.

    ``kind``: ``"pc"`` (path principal components, in order of amplitude), ``"trs"`` (the
    finite-difference directions W, rotated within the retained span) or ``"hessian"``
    (rigid-body-free normal modes of the surrogate Hessian, without mass weighting).
    """
    s = cfg["surrogate"]
    symbols, ts, _ = read_xyz(s["ts"])
    ts = ts[0]
    H = read_hessian_ang(s["hessian"], cfg.get("ang_to_bohr", ANG_TO_BOHR))
    alpha = cfg.get("alpha")
    if kind == "hessian":
        Q = rigid_body_complement(ts)
        lam, vecs = np.linalg.eigh(Q.T @ H @ Q)
        modes, x = (Q @ vecs).T, ts
        labels = [f"Hessian mode {k + 1}" for k in range(len(lam))]
        details = [f"curvature {v:+.4f} Ha/Å²" for v in lam]
    else:
        if alpha is None:
            raise ValueError("path modes need alpha in the configuration")
        _, path, _ = read_xyz(s["path"])
        if kind == "pc":
            pca = fit_path_pca(path, ts)
            d = pca.dimension(alpha)
            x = align_to_path(ts, pca)[1]
            modes = pca.components[:d]
            total = float(np.sum(pca.sigma ** 2))
            labels = [f"PC {k + 1}" for k in range(d)]
            details = [f"amplitude {pca.sigma[k]:.4f} Å (ratio {pca.ratios[k]:.2e}), "
                       f"{100 * pca.sigma[k] ** 2 / total:.2f}% of the variance" for k in range(d)]
        elif kind == "trs":
            sub = build_subspace(path, ts, H, alpha)
            x, modes = sub.start, sub.W.T
            labels = [f"TRS direction {k + 1}" for k in range(sub.d)]
            details = [f"surrogate curvature {v:+.4f} Ha/Å²" for v in sub.curvatures]
        else:
            raise ValueError(f"kind must be 'pc', 'trs' or 'hessian', not {kind!r}")
    n = len(labels) if max_modes is None else min(max_modes, len(labels))
    return symbols, x, np.asarray(modes)[:n], labels[:n], details[:n]


def main(argv=None):
    p = argparse.ArgumentParser(description="3D viewer of the modes of a configuration's surrogate")
    p.add_argument("config", help="configuration file (config.py)")
    p.add_argument("--kind", choices=("pc", "trs", "hessian"), default="pc")
    p.add_argument("--max-modes", type=int)
    p.add_argument("--scale", type=float, default=2.0, help="arrow length per unit displacement")
    p.add_argument("-o", "--out", default=None)
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    symbols, x, modes, labels, details = surrogate_modes(cfg, a.kind, a.max_modes)
    out = a.out or f"{a.kind}_modes.html"
    write_viewer(out, symbols, x, modes, labels, details, scale=a.scale,
                 title=f"{cfg.get('name', 'surrogate')}: {a.kind} modes")
    print(f"wrote {out} ({len(labels)} modes)")


if __name__ == "__main__":
    main()
