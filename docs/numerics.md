# Numerical accuracy

How close each solver is to the exact solution of its own equations. For the comparison of
the optical model with Finesse 3 see [accuracy.md](accuracy.md).

## Exactness

The yardstick is the **refined reference**: differometor's own pipeline with 3 float64
iterative-refinement steps on every dense solve. Metrics are relative: |Δloss|/|loss| and
‖Δgrad‖/‖grad‖ (gradient in bounded x). Points: `random` = z ~ N(0, 2²) in dfbench's
sigmoid space; `saturated` = half of the coordinates at |z| ∈ [15, 27] (near bounds and
near resonances). All numbers come from CPU runs (Apple M4 Max).

Default engine vs refined reference (35 topologies, 76 points):

| points | loss max | grad max | feasibility |
|---|---:|---:|---|
| random | ≤ 2.3e-16 | ≤ 2.2e-14 | identical |
| saturated | ≤ 5e-15 | ≤ 4.5e-11 | identical |

Earlier validation of the same schedule without core refinement covered 75 topologies and
196 points. Every random and saturated point matched to ≤ 2.3e-13 (loss) and ≤ 1.1e-11
(grad). At the deepest real optimised designs the agreement is limited by the conditioning
of the problem rather than by the solver: a 1-ulp change of the *inputs* moves the loss by
up to 2.3e-6 relative. There the default engine stays within 10× that conditioning floor,
and with core refinement it agrees with a double-double truth to the same level as the
refined reference (~1e-11 loss, ~1e-8 grad). Feasibility never flipped in any
comparison (fast vs refined, fast vs differometor, and every truth check).

On GPU, a parity run of the full protocol (`scripts/gpu_parity.py` on an A100, 6 shards:
55 topologies plus 209 real deep designs, per-point and batched default engine, dense
fallback) completed 371 checks with 0 failures. The dense fallback was within 6e-9 of the
refined reference in loss.

**Objective swap.** A dfbench `Objective` from `make_fast_objective` and an original one
were driven through the same mixed call sequence. That sequence covered `set_space_mode`,
warmups, `vmap_value_and_grad_aux`, `vmap_value_aux`, `value`, `value_and_grad`, `grad`,
`vmap_value`, `value_and_grad_aux` and `__call__`. The two gave identical eval counts, log
counts, eval types, improvement counts, best indices, feasibility, params, penalties,
violations and powers. Losses agreed to 1.5e-10 and gradients to 7.8e-9; both gaps are
differometor's own error. An unmodified optimizer package also ran on the fast Objective for
300 s. Its logged batches, replayed through differometor, showed 0 feasibility mismatches.

## A finding about differometor's dense solve

**Plain differometor is not the yardstick at hard points.** At saturated or near-resonant
points it loses up to **1.5e-3 relative loss and 6.9e-2 (7 %) relative gradient** against
the refined reference (topology 1428616627, point `edge0`). It loses up to 7.5e-6 loss and
2.1e-4 gradient at real deep designs. The cause is the carrier solve. At those points the
loss depends on dark-port carrier amplitudes about **1e-18 of the largest one**. After a
plain LU solve their componentwise error is O(1) (146 % at that point), even though cond(A)
is only about 90 and the normwise error is 1e-16.

A **double-double truth check** settles which side is right. `scripts/truth.py` redoes
every dense solve by iterative refinement with Ogita–Rump–Oishi Dot2 residuals and
differentiates through an adjoint solve done the same way. It reproduces
`jnp.linalg.solve` gradients to 1.6e-15 and an exact rational Hilbert solve (cond 1.6e13) to
1.8e-21. At 1428616627 `edge0` the truth agrees with the refined reference to 0.0. Three
refinement steps on the carrier, differentiated through `custom_linear_solve`, are enough
to fix the error. That is the `carrier_refine=3` default; it costs about 5 % on CPU.

Errors vs truth (loss / grad) at selected points:

| point | differometor | refined reference | difo |
|---|---|---|---|
| 1428616627 edge0 (saturated)¹ | 1.5e-3 / 6.9e-2 | 0 / 5.1e-18 | 0 / 1.9e-16 |
| deep design A | 7.3e-8 / 1.5e-4 | 1.7e-11 / 8.2e-8 | 9.8e-12 / 8.3e-8 |
| deep design B | 7.2e-7 / 2.3e-5 | 1.9e-11 / 2.3e-9 | 2.1e-11 / 1.6e-9 |
| deep design C | 5.7e-8 / 8.8e-6 | 7.3e-12 / 2.1e-7 | 7.2e-12 / 2.1e-7 |

¹ Reproduced with this package: `python scripts/truth.py 1428616627 edge0` (CPU, about 3 min).

## Limitations

* Verified scope only: see [dfbench.md](dfbench.md#verified-configurations). Below ~10 Hz the static-pivot growth at
  deep designs exceeds what core refinement can correct, and the build-time health
  screen does not detect it. Those bands are verified for `kind="dense"` only.
* The host route (concrete `simulate` calls, `difo.host`) uses the same
  static-pivot sparse LU and shares the limit above. It covers one carrier row and
  first-order reverse mode; other calls run the JAX engine.
* In a process that never imports JAX, `run_build_step`, `simulate` and `run` return NumPy
  arrays. They return JAX arrays as soon as JAX is imported.
* The grid registry applies to the dfbench integration only; `simulate` accepts any setup and
  sweep the builder builds.
* Results differ from differometor's: the model is Finesse's ([accuracy.md](accuracy.md)), and
  the solves are refined. On GPU, scatter-add ordering can add run-to-run noise at ~1e-16.
* The carrier's reflection in a displacement-to-field coupling uses the incidence angle and
  the refractive index the setup is built with; if an optimizer moves them, that matrix entry
  is off by `2·tuning·f/f0` times the change of `n·cos(angle)` (below 6e-11).
* The fast engines need concrete (non-traced) build arrays. `optimized_parameters` may be
  traced, batched and differentiated. `simulate` falls back to the dense solver for traced
  arrays; `fast_simulate` raises.
* `run_simulation_step(..., jit_simulation=True)` compiles once per built setup, because the
  arrays are closed over (differometor reuses one compilation across setups of equal shapes).
* The ampl/freq sharing guard compares structure and values at 3 random points; it is not
  a symbolic proof. If it fails, both setups are factorised separately, which is still exact.
* The health screen samples a topology; it cannot follow an optimizer everywhere. Core
  refinement covers that case at every evaluated point.
