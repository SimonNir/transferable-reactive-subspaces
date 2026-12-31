# Settings used in the paper

The package defaults are what we recommend for new calculations. Some of the
calculations in the paper used different settings, which are listed here. They are
also set explicitly in the example configurations and in the replay tests
(`tests/test_tric_replay.py`).

| Item | Option | Default | Reported runs |
|---|---|---|---|
| Optimizer Hessian in the omitted space | `TricSettings.omitted_hessian` | `"confined"` | `"confined"`: Claisen d = 14, 23, 31, Cope d = 3, 13, 37 and the Cope Hessian-mode control. `"surrogate"`: both full-dimensional references and the Cope runs the ESI compares with (`*_coupled` in the data archive) |
| Trust-radius cap after gradient convergence | `TricSettings.trust_cap` | `"none"` (stock geomeTRIC) | `"gradient_converged"`: Cope d = 13, 37 and the Cope reference (it acts from steps 5, 4 and 8). `"none"`: Cope d = 3, the Cope Hessian-mode control and Claisen |
| Bohr per angstrom | `ang_to_bohr` | 1/0.529177210903 | 1.88973 (all) |
| Geometry check of resumed single points | `StencilEvaluator.resume_check` | `"strict"` | `"off"` |
| Treatment of PNO level offsets | `ScreenSettings.levels` (workflow `"screen": {"levels": ...}`) | `True` | on in Cope d = 13 (offsets at steps 3, 5 and 6, see below), d = 37 (none within a gradient) and the Hessian-mode control (steps 3, 4 and 5). The other runs had the one-sided repair only (`False`) |
| Hartree-Fock and pair-count checks (Molpro PNO) | `ScreenSettings.validate` | `True` | on in the runs of the previous row, off in the others |
| Finite-difference steps | workflow `steps` | `"error_dependent"` | `"fixed"` ($0.005\ a_0$): cyclobutene. `"error_dependent"`: Claisen, Cope |

## Omitted-space Hessian

`"confined"`: the optimizer Hessian holds the omitted directions at one fixed
stiffness and drops all couplings to them, independent of the surrogate. `"surrogate"`: the
optimizer Hessian is the full surrogate Hessian, so steps also follow the
surrogate's couplings into the omitted space, where the target gradient is not
measured.

With `"confined"` the initial Cartesian Hessian is $W \Lambda W^T + \epsilon (I - W W^T)$
with $\epsilon = 0.2\ \mathrm{Ha/angstrom^2}$, and before every step and after every Bofill update it
is reset to $P H P + \epsilon (I - P)$, $P = W W^T$. With `"surrogate"` geomeTRIC
updates the Hessian unmodified. In both cases steps are taken in internal
coordinates and are not exactly confined to the span.

## PNO level offsets

PNO pair classifications change discretely with geometry and shift the
correlation energy, by about $1.6 \times 10^{-4}$ Ha in the Cope runs. With
displacements of $0.3 \times 10^{-3}$ to $1.8 \times 10^{-3}$ angstrom, one such shift changes a derivative by
0.05 to 0.24 Ha/angstrom.

The screen of `trs.fd.screen_triplets` compares each second difference with the
median over all directions, so it misses the shifts once most directions have
one. `trs.fd.remove_level_offsets` therefore groups the displaced energies into
levels. Where one of the two displaced points is offset, the derivative is the
one-sided difference from the other; where both are offset equally, the offset
cancels and the central difference is kept. It runs whenever a second difference is off
by more than $5 \times 10^{-6}$ Ha (or half the expected value, if that is larger).

With Molpro PNO methods, the offsets are also validated with the two checks used
in the production runs (`ScreenSettings.validate`, on by default):

- The Hartree-Fock second differences must agree with the surrogate curvatures in
  every direction, to the same tolerance, because an offset is a pure correlation
  effect.
- Every point found on another level must have pair-class counts (strong, close,
  weak, distant) that differ from those of the center.

The counts also reveal equal and opposite offsets in one direction, which cancel
in the second difference. Other backends report no such data and use the energies
only. There, if the levels cannot be assigned, the one-sided screen of
`screen_triplets` is accepted when it resolved every affected direction. Equal and
opposite offsets are not detected, and a steep slope can occasionally be mistaken
for an offset, so inspect any gradient for which the log reports one.

**If a stencil cannot be resolved**, a check fails, or a result is incomplete,
the run stops with `UnresolvedJump` before the optimizer receives the gradient.
Neither a step nor a Hessian update uses it. The message names the affected points
or directions and the folder with the finished single points. If a
point is faulty, delete its folder and run again with the same settings and output
folder: finished points are reused and the optimizer returns to the same geometry.
If the points are sound, start a new run from a different geometry. The step is not
rejected automatically because the offset depends on the geometry, and a shorter
step need not remove it.

The center energy can change level as well. With geomeTRIC, a change that
misses the predicted one by a measured offset (within 20 %) is corrected before
the step is judged. The Cartesian optimizer uses the energies as calculated.

With `ScreenSettings(offset_derivative="subtract")`, the measured offset is
subtracted and the central difference is taken instead. This also covers two
halves with different offsets, which stop the run by default, but it carries the
scatter of the offsets (about $10^{-6}$ Ha) into the derivative.

The default is the procedure of the reported runs and reproduces their gradients
(`tests/test_fd.py` checks Cope d = 13). The one exception is the first gradient of
the full-dimensional correction, for which the production code subtracted the
offset.

Cope d = 3, the full-dimensional reference, and the `*_coupled` runs used the
earlier one-sided screen alone (`trs.fd.screen_triplets`), without the
Hartree-Fock and pair-count checks.

## Trust cap

geomeTRIC grows the trust radius by $\sqrt{2}$ after a good step (quality > 0.75). With
the cap (`"gradient_converged"`), once both gradient criteria hold, a good step
sets the trust radius to at most the RMS-displacement threshold. A step that
lands on the trust boundary then has an RMS displacement close to the threshold
and a maximum displacement about 1.6 to 1.8 times larger (Cope), above the
maximum-displacement threshold (1.5 times the RMS threshold). Such a step cannot
satisfy both displacement criteria; convergence then needs a step shorter than
the trust radius or a poor step that halves it. `"half_drms"` caps at half the
RMS threshold instead, so that boundary steps satisfy both criteria. No reported
run used it.

The cap keeps a run with a converged gradient from continuing with ever longer
steps along soft coordinates. If the starting geometry already meets both gradient
criteria, a converged gradient does not indicate progress, and the cap would hold
every step at the threshold. `"auto"` applies the rule of the reported Cope runs:
it checks the gradient once, at the starting geometry, and uses no cap if both
criteria are met there and `"gradient_converged"` otherwise. A run restarted from
a later geometry repeats the check there, so set the rule explicitly when
continuing a run. The program output states the choice and the step at which the
cap first acts.

We recommend `"auto"` for flexible molecules with very soft coordinates, such as
the Cope system, where the 37-dimensional run needs 1050 evaluations without the
cap and 450 with it. The default is `"none"` because the cap also shortens the last
steps of well-behaved optimizations. In the laptop example it raises the number of
gradients from 6 to 7 for the d = 5 run and stops the full-space reference about
0.006 kcal/mol from its uncapped endpoint. Because the cap limits the
displacements that the convergence criteria test, the gradient criteria are the
more stringent evidence of convergence in a capped run.

## Convergence measures

* Cartesian optimizer: RMS and maximum over the 3N Cartesian components of
  $W g$ and of the *proposed* next step $W \Delta c$.
* geomeTRIC: RMS and maximum of per-atom gradient norms, and of per-atom
  norms of the *actual* last displacement after alignment.

## Units

Coordinates are in angstrom, gradients in Ha/angstrom inside `trs` and $\mathrm{Ha}/a_0$ at the
geomeTRIC interface. The default constant is 1/0.529177210903 $a_0$ per angstrom, which is
geomeTRIC's. The reported runs used 1.88973 in their own code while geomeTRIC
used the former, so geometries passing through geomeTRIC were scaled by
2.05 ppm (a few $10^{-6}$ angstrom). Set `ang_to_bohr = 1.88973` to reproduce them.
