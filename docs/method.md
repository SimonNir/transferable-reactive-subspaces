# Method overview

![Workflow](method_overview.png)

**1. Surrogate pathway.** A cheap method (B3LYP, CASSCF) supplies an IRC or
NEB path, its transition state (TS) and a Hessian at that TS. The path frames
are Kabsch-aligned to the mean geometry of the unaligned frames, and the TS itself is included once.

**2. Transferable reactive subspace (TRS).** Principal component analysis of
the aligned Cartesian frames gives directions $v_k$ with amplitudes $\sigma_k$
(singular values, not variances). The retained dimension is

$$d(\alpha) = \text{number of } k \text{ with } \sigma_k/\sigma_1 \ge \alpha$$

(the figure numbers the components from 1). The $d$ components are rotated
into the eigenbasis of the surrogate Hessian restricted to them,
$W = V_d Q$ with $Q^T (V_d^T H V_d) Q = \mathrm{diag}(\lambda)$, so each retained direction
carries its own surrogate curvature $\lambda_k$ ($\mathrm{Ha/angstrom^2}$, ascending; $\lambda_0 < 0$ is the
reaction mode). $d$ is set by $\alpha$ alone (`alpha` in the code); no curvature cutoff removes
directions.

**3. Target-level gradient.** Every retained direction is differentiated by
central finite differences, $g_k \approx (E_+ - E_-)/(2h_k)$, which costs $2d + 1$
single points per gradient (the center energy is needed by the optimizer and
by the consistency screen). Steps are either fixed ($0.005\ a_0$) or
error-dependent, $h_k = (3\ \delta E\ s_0 / \lvert\lambda_k\rvert)^{1/3}$ with $\delta E = 10^{-9}\ \mathrm{Ha}$ and
$s_0 = 0.1\ a_0$ ($\lambda_k$ in $\mathrm{Ha}/a_0^2$), limited to $0.1\ a_0$ for very soft directions.
The stencil never changes during a run.
A screen compares each triplet's second difference with the surrogate
curvature. Where one of the two points crossed onto another local-correlation (PNO)
level, the one-sided difference from the other is used; a stencil that cannot be
resolved stops the run (`docs/protocol.md`).

**4. Optimization.** The Cartesian projected gradient $W g$ drives an ordinary
TS optimizer:

* `trs.optimizers.cartesian`: P-RFO in the coordinates $c$ of
  $x = x_s + W c$, with a Bofill-updated $d \times d$ Hessian started from
  $\mathrm{diag}(\lambda)$ (the cyclobutene runs);
* `trs.optimizers.tric`: geomeTRIC in TRIC internal coordinates with a full
  Cartesian Hessian (the Claisen and Cope runs). Its steps are **not**
  exactly confined to $x_s + \mathrm{span}(W)$, also with the `"confined"` Hessian.

Convergence is tested on the target-level energy and projected gradient and on
the step, with ORCA TightOpt thresholds (cyclobutene, Claisen) or the
PNO-LCCSD(T) thresholds of Crisci et al. plus $\lvert\Delta E\rvert < 10^{-5}\ \mathrm{Ha}$ (Cope).
