# Settings used in the paper

The package defaults are what we recommend for new calculations. Some of the
calculations in the paper used different settings, which are listed here. They are
also set explicitly in the example configurations and in the replay tests
(`tests/test_tric_replay.py`).

| Item | Option | Default | Reported runs |
|---|---|---|---|
| Optimizer Hessian in the omitted space | `TricSettings.omitted_hessian` | `"confined"` | `"confined"`: Claisen d = 14, 23, 31, Cope d = 3, 13, 37 and the Cope Hessian-mode control. `"surrogate"`: both full-dimensional references and the Cope runs the ESI compares with (`*_coupled` in the data archive) |
| Trust-radius cap after gradient convergence | `TricSettings.trust_cap` | `"none"` (stock geomeTRIC) | `"gradient_converged"`: Cope d = 13, 37 and the Cope reference (it acts from steps 5, 4 and 8). `"none"`: Cope d = 3, the Cope Hessian-mode control and Claisen |
| Bohr per Å | `ang_to_bohr` | 1/0.529177210903 | 1.88973 (all) |
| Geometry check of resumed single points | `StencilEvaluator.resume_check` | `"strict"` | `"off"` |
| Removal of PNO level offsets | `ScreenSettings.levels` (workflow `"screen": {"levels": ...}`) | `True` | on in Cope d = 13 (offsets at steps 3, 5 and 6, see below), d = 37 (none within a gradient) and the Hessian-mode control (steps 3, 4 and 5). The other runs had the one-sided repair only (`False`) |
| Finite-difference steps | workflow `steps` | `"error_dependent"` | `"fixed"` (0.005 a₀): cyclobutene. `"error_dependent"`: Claisen, Cope |

## Omitted-space Hessian

`"confined"`: the optimizer Hessian holds the omitted directions at one fixed
stiffness and drops all couplings to them, independent of the surrogate. `"surrogate"`: the
optimizer Hessian is the full surrogate Hessian, so steps also follow the
surrogate's couplings into the omitted space, where the target gradient is not
measured.

With `"confined"` the initial Cartesian Hessian is `W Λ Wᵀ + ε (I − W Wᵀ)`
with `ε = 0.2 Ha/Å²`, and before every step and after every Bofill update it
is reset to `P H P + ε (I − P)`, `P = W Wᵀ`. With `"surrogate"` geomeTRIC
updates the Hessian unmodified. In both cases steps are taken in internal
coordinates and are not exactly confined to the span.

## PNO level offsets

PNO pair classifications change discretely with geometry and shift the
correlation energy, by about 1.6 × 10⁻⁴ Ha in the Cope runs. With
displacements of 0.3 to 1.8 × 10⁻³ Å, one such shift changes a derivative by
0.05 to 0.24 Ha/Å.

The screen of `trs.fd.screen_triplets` compares each second difference with the
median over all directions, so it misses the shifts once most directions have
one. `trs.fd.remove_level_offsets` therefore groups the displaced energies into
levels, measures the offset of each level from the second differences and takes
the central difference without it. It runs whenever a second difference is off
by more than 5 × 10⁻⁶ Ha (or half the expected value, if that is larger). If a
jump cannot be assigned, the run stops with `UnresolvedJump` and the finished
single points are kept. This check uses only the energies, so it is not
infallible: a steep slope can occasionally be mistaken for a jump, and equal and
opposite jumps in one direction are not detected. We recommend inspecting any
gradient for which the log reports a jump. For the calculations in the paper,
offsets were removed only where Molpro's pair counts confirmed the jump.

The center energy can change level as well. With geomeTRIC, a change that
misses the predicted one by a measured offset (within 20 %) is corrected before
the step is judged. The Cartesian optimizer uses the energies as calculated.

The code we used for the paper differed from this version in two ways. First, it
also checked the Hartree–Fock second differences and the pair counts printed by
Molpro. This version uses only the energies, so that it works with every backend.

Second, when one-sided differences had already resolved every jump, the earlier
code kept them. This was the case at steps 3, 5, and 6 of Cope d = 13, at steps
3, 4, and 5 of the Hessian-mode control, and in the final gradient of the full-
dimensional correction. It removed the measured offsets only in the first
gradient of the correction, where the one-sided differences were not sufficient.
This version removes the offsets in both cases. For Cope d = 13, this changes
the gradient on any atom by at most 3 × 10⁻⁴ Ha/a₀.

## Trust cap

geomeTRIC grows the trust radius by √2 after a good step (quality > 0.75). With
the cap (`"gradient_converged"`), once both gradient criteria hold, a good step
sets the trust radius to at most the RMS-displacement threshold. A step that
lands on the trust boundary then has an RMS displacement close to the threshold
and a maximum displacement about 1.6–1.8 times larger (Cope), above the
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
  `W g` and of the *proposed* next step `W Δc`.
* geomeTRIC: RMS and maximum of per-atom gradient norms, and of per-atom
  norms of the *actual* last displacement after alignment.

## Units

Coordinates are in Å, gradients in Ha/Å inside `trs` and Ha/a₀ at the
geomeTRIC interface. The default constant is 1/0.529177210903 a₀/Å, which is
geomeTRIC's. The reported runs used 1.88973 in their own code while geomeTRIC
used the former, so geometries passing through geomeTRIC were scaled by
2.05 ppm (a few µÅ). Set `ang_to_bohr = 1.88973` to reproduce them.
