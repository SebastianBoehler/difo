# Refined Metal gradients on Apple Silicon

For general optical simulations with difo 0.4.0 or later, see [the Metal backend](metal-backend.md).

Use `Precise` for batches of 3×3 dfbench UIFO designs on the default broadband grid.
It runs sparse forward and adjoint solves on Metal. It needs the local CPU for high-precision
residuals, component derivatives, the carrier solve and JAX readout. The package defaults
stay unchanged. See the [final results](metal-results.md). Use the [FP32 screen](metal.md) only to rank initial guesses.

**Precision.** The current solver preserves the native readout shape on batches
with severe detector cancellation. This resolves the four gradient misses in the
[earlier stress audit](#fourth-pass-precision-audit). The tables below describe
earlier builds. See [current checks and limitations](metal-results.md) for the
latest measurements. The solver raises if the Metal corrections fail to converge.

## Install

Use `python -m pip install "difo[metal]"` with arm64 Python on macOS 15 or newer.
The Apple Silicon wheel includes the bridge. Call
`difo.configure(profile="cold-fused", device="cpu")` before importing JAX or
`difo.metal`. The bridge submits GPU work directly.

## Reproduce from source

Use an Apple Silicon Mac with a recent macOS SDK, the project's JAX and dfbench environment,
and Optax for the short trajectory. From the repository root run

```bash
python scripts/build_native.py
bash scripts/metal/build.sh
export PYTHONHASHSEED=0 JAX_PLATFORMS=cpu DIFO_PROFILE=cold-fused
python -m pytest -q scripts/metal/test_screen.py
python -m scripts.metal.trajectory --out build/trajectory.json
python -m scripts.metal.bench_steps --out build/steps.json
python -m scripts.metal.bench_precise --out build/precise.json
```

The benchmark accepts `--designs path.jsonl` for additional previously optimized designs.
Each row must contain `topology_seed` and `best_bounded`. The six private examples used
below are excluded from the repository. The public stress and trajectory inputs are seeded.

```python
import difo
import jax
import numpy as np
from difo.utils import sigmoid_bounding
from difo.metal import Precise

p = difo.make_fast_problem(1491006541)
solver = Precise(p)
z = np.random.default_rng(32).normal(0, 2, (32, p.n_params))
x = jax.vmap(lambda row: sigmoid_bounding(row, p.bounds))(z)
(values, diagnostics), dx = solver.value_and_grad_aux(x)
```

The solver accepts a real, finite, two-dimensional batch of **bounded** parameters.
It returns host arrays. Use `solver(x)` for just values and diagnostics or
`solver.value_and_grad(x)` for values and derivatives with respect to x. Apply the chain
rule if optimizing logits, as in [trajectory.py](../scripts/metal/trajectory.py).
Reuse one solver per fixed problem and penalty. It processes up to 32 rows at a time.
The group count is the chunk size divided by five, rounded to the nearest
integer and clamped to the range 1–5. For example, 16 rows split into 5, 5 and 6.
The solver balances the rows across up to five groups and creates each group's three
Metal queues on first use. Groups [share immutable plans and pipelines](profile/metal-share-m4-max-2026-12-20.json)
but own separate solve buffers. CPU assembly and adjoints can overlap other groups' solves.
For consecutive full chunks, each sweep can start the next forward pass after
its own adjoint finishes. The sweep records the current counters before reusing
its buffers. The caller still waits for the entire batch. Detector cancellation
preserves the original full-batch readout and factor replay order.
The outer Python call is synchronous and cannot be traced through JAX.

## What ran on the M4 Max

[Raw timings and accuracy](profile/metal-pass3-m4-max-2026-12-20.json) from 20 December 2026.
The table shows warm median wall time in ms for one objective and gradient per design,
including the penalty, power diagnostics and feasibility flags. There were 21 alternating
native CPU and hybrid Metal measurements per batch, excluding compilation and warmup.
The host waits for completion. The benchmark checks repeatability on every Metal call.

| Topology | Batch | Native CPU | CPU + Metal | Archived A100 |
|---|---:|---:|---:|---:|
| 1491006541 | 1 | 11.23 | 8.16 | 11.28 |
| 1491006541 | 8 | 41.99 | 17.62 | 30.43 |
| 1491006541 | 32 | 154.12 | 43.35 | 76.29 |
| 42 | 32 | 169.08 | 43.01 | — |
| 2140138500 | 32 | 150.49 | 43.40 | — |
| 2140138500, optimized | 6 | 39.56 | 24.07 | — |

The [A100 PCIe 40 GB run](profile-2026-10-24.md) used JAX CUDA on an older checkout.
The table takes the faster recorded variant per batch from the
[raw GPU results](profile/bench_lean_gpu_scatter.json). Both benchmarks use the same
logit distribution, seed equal to batch size, sigmoid transform, 50 frequencies and
full gradient outputs. The Mac measurements include host result handling.
The batch-32 Metal interquartile range was 41.16–46.01 ms. Forward-only batch 32 took
20.79 ms on Metal with diagnostics. The A100 returned only the objective in 35.41 ms.
A current CUDA comparison and energy measurements remain open. Each batch repeats the
same input, so the CPU can reuse work, particularly for single designs.

### Adjoint and scheduling changes in the third pass

On topology 1491006541, a separate experiment rotated the
[second pass](profile/metal-pass2-m4-max-2026-12-20.json), an intermediate build
and the current solver for 31 warm trials. At batch 32 the median gradient call
fell from 50.45 to 44.91 ms after reordering component values and writing adjoint
products directly to their destinations. Increasing the group count from two
to five brought it to 40.60 ms. The median paired time reduction was 19.93%.
It was 17.56% on topology 42 and 19.66% on 2140138500 in 21 trials each.

Timing the two phases separately on 1491006541 gave 22.83 to 19.28 ms for the
forward sweeps and 26.33 to 19.95 ms for reverse. These wall times include input
synchronization and joining the results. At batch 32, the solver submitted 81
commands instead of 33. The sum of overlapping GPU command intervals increased
from 35.73 to 37.19 ms. Process CPU time fell from 549 to 474 ms. Peak process
memory rose from 1,634 to 1,657 MiB in separate runs after five forward and
five gradient calls. No power measurements were made.

With fresh random inputs each trial, median batch-32 gradients took 156.66 ms
on native CPU, 53.75 ms in the second pass and 42.61 ms now. All Metal outputs
matched byte for byte on the 861 timed designs across batches of 1, 8 and 32.
A further 416 designs tested group boundaries and reuse through batch 65.
The largest relative gradient errors against native were 5.37e-14 and 9.52e-15
respectively. Feasibility always agreed.

### Changing inputs and GPU activity in the second pass

On 1491006541, a separate test used 21 fresh batches per size and rotated the native
CPU, [first pass](profile/metal-pass1-m4-max-2026-12-20.json) and second pass solver.
At 32 designs their median gradient times were 148.13, 59.65 and 52.59 ms.
Both Metal versions returned identical bytes on all 861 timed designs across batches
of 1, 8 and 32. Native feasibility agreed throughout. The largest relative gradient
error was 5.37e-14.

In 31 rotating trials with repeated inputs, median batch-32 gradient time fell from
60.83 to 56.96 ms with sparse initial solves and scratch reuse. Splitting large batches
brought it to 53.97 ms. Summed process CPU time rose from 549 to 585 ms. Peak process
memory after five batch-32 gradient calls fell from 1,682 to 1,634 MiB in separate
runs with five forward calls first. Batches of one and eight showed no consistent
improvement over the first pass.

The initial solve now skips unreachable rows. Counting scheduled complex loads and
stores over the active systems gives 9.53 to 8.47 GB per batch of 32 gradients,
excluding plan reads, flags and cache effects. The fraction of scheduled SIMD lanes
doing useful updates decreased from 34.1% to 31.6% as the solver removed work.
Merging overlapping Metal command intervals gave 23.82 to 20.66 ms per batch in
25 alternating measurements. A separate Instruments trace recorded active compute
for this process during 37.2% of each cycle before and 38.7% after the changes
(median across 42 and 47 full cycles, respectively). Hardware occupancy and
physical DRAM traffic were unavailable.

### Changes measured in the first overnight pass

A separate experiment rotated the [previous solver](profile/metal-precise-m4-max-2026-12-20.json),
an intermediate version and the first pass solver for 31 rounds on 1491006541.
Median gradient times dropped from 8.98 to 7.99 ms for one design, 26.01 to 16.57 ms for
eight and 76.47 to 58.11 ms for 32. The forward and gradient results, including all
diagnostics, matched the previous Metal build byte for byte on all 687 cases.

In separate instrumented batch-32 trials, the quantum sweep spent 29.83 ms submitting
and waiting for triangular solves before the changes and 14.56 ms afterwards.
Its final CPU adjoint work went from 11.91 to 7.68 ms. These intervals overlap work on
two other queues. They cannot be added to estimate GPU utilization or whole-call savings.

The changes trade memory and CPU work for lower latency. Peak process memory in separate
batch-32 runs increased from 1,421 to 1,682 MiB with gradients. Forward-only peaks were
1,391 and 1,393 MiB. In the rotating trial, summed CPU time per gradient batch increased
from 527 to 551 ms. Wall time alone cannot establish energy savings.

## Earlier accuracy and scope

Each comparison uses the native fused objective in bounded coordinates with diagnostics.
The gradient metric divides the norm of the error by the reference gradient norm per design.
A zero norm uses absolute error. All 687 evaluations were finite and agreed on feasibility.

| Inputs | Rows | Maximum absolute objective error | Maximum relative gradient error |
|---|---:|---:|---:|
| Random starts | 105 | 1.78e-15 | 3.23e-15 |
| Half of logits pushed to magnitudes 15–27 | 576 | 1.78e-15 | 3.40e-9 |
| Previously optimized | 6 | 1.11e-16 | 2.91e-13 |

One row exceeded the strict 1e-9 gradient tolerance. On topology 2140138500, edge row 72
(zero-based), the full objective agreed exactly. Perturbing the native input by one
machine epsilon times each component with random signs moved its gradient by 9.90e-6
relative. Replaying the same detector derivatives through native and Metal solves gave
bounded gradients agreeing within 7e-59 relative error on that row. This points to sensitivity to rounding in the
readout. It does not certify every possible design. Recheck final candidates on the native
solver and test perturbations before drawing scientific conclusions.

A separate check covered 96 designs across 12 additional topologies (seeds 310–321).
Each had four random starts and four designs with alternating logits near the bounds.
The full gradient outputs matched the previous Metal solver byte for byte. All native
feasibility decisions agreed. Maximum relative gradient error was 2.48e-15.

### Fourth pass precision audit

The [stress report](profile/metal-pass4-m4-max-2026-12-20.json) compares against
the native CPU on the M4 Max. It keeps both strict tolerances, 1e-12 relative
objective error and 1e-9 relative gradient error. Reproduce the seeded sweep with
the same environment as above. The command saves the report and exits unsuccessfully
when it finds a rejected batch, tolerance miss or feasibility mismatch.

```bash
python -m scripts.metal.stress --out build/edgecheck.json
python -m scripts.metal.stress --library /path/to/endpoint_library.json --out build/library.json
```

The optional private library contains an `entries` list with `topology` and `kv`
fields. Each key joins the Python representations of the first two optimization
pair elements with `|`. Several layouts share a seed. The audit requires exact
layout and key matches and rejects out-of-bounds inputs. The report excludes parameters.

| Inputs | Tested | Rejected | Gradient misses | Max relative gradient error on returned rows |
|---|---:|---:|---:|---:|
| Optimized library, 237 layouts | 800 | 0 | 0 | 2.18e-10 |
| Near bounds, 16 layouts | 24,576 | 0 | 4 | 3.67e-8 |
| Separate slow-solve neighborhood | 576 | 35 | 0 | 2.97e-11 |

No returned objective exceeded tolerance and all returned feasibility flags agreed.
The near-boundary run includes the original 576 stress rows. The four misses
occurred on seeds 2140138500, 311, 316 and 320. In all four, the quantities
entering the detector calculation were identical between solvers. Replaying the
native detector derivatives through Metal reduced the largest discrepancy to
3.79e-20. The native objective itself changed by up to 5.63e-9 in absolute value
when evaluated with and without gradients. The results implicate rounding in the
JAX readout. A separate detector derivative calculation helped these batches of
32 but failed on smaller batches, so it was discarded.

To test sensitivity, perturb each of the four failing designs by random relative
signs at 1 to 1,024 times double precision machine epsilon. Of 768 targeted probes,
637 exceeded the gradient tolerance, with a maximum relative error of 1.24e-7.
Objectives matched exactly and feasibility flags agreed. These probes are clustered
around known failures and are excluded from the table above.

The neighborhood centers on seed 2140138500, block 4, row 111. Add normal noise
to its logits using NumPy default_rng seeds 48 through 53 and standard deviations
0.1, 0.25 and 0.5. Generate 32 rows per combination, apply sigmoid bounding and
test individually. The previous solver completed 154. The new one completed 541
including every previous success. These deliberately difficult inputs do not
estimate the failure rate on a typical dataset.

At the center, ordinary refinement with a longer limit took 38.19 ms per gradient
and the accelerated version took 19.88 ms. In its original batch of 32 the times
were 79.10 and 61.49 ms respectively (21 alternating warm trials). The ten-step
solver rejected that batch. On ordinary repeated inputs at batch 32 the previous
and new builds took 46.37 and 46.42 ms. All original 687 outputs matched byte
for byte. A paired 128-step Adam run also matched at every step.

## Local optimization

The [short trajectory](profile/metal-pass3-m4-max-2026-12-20.json) used 32 random starts
on 1491006541 and 128 Adam steps at 0.02 in logit space. The timed loop included bounding,
gradient evaluation and optimizer updates. It excluded setup, warmup and independent CPU
rescoring. Two runs took 5.30 and 5.39 s for 4,096 evaluations, about 773 and 759 per second.
Alternating the second and third pass solvers at each step took 7.25 and 5.81 s
respectively. Every loss, gradient, logit and Adam state matched byte for byte. Native CPU
rescoring showed all 32 objectives improved. The median fell from 7.93 to 5.00.
Feasible designs increased from 3 to 26. The largest relative gradient error at the endpoints
was 7.02e-16. These endpoints still need convergence, robustness and diversity checks before
counting them as distinct library entries.

The [paired step benchmark](../scripts/metal/bench_steps.py) alternates which
solver goes first at each step. Both compute the same bounded inputs, gradients,
diagnostics and Adam updates. Only the Metal update feeds the next step. This
tests accuracy over the Metal trajectory. Independent optimizers could diverge.

| Topology | Native CPU, 128 steps | CPU + Metal, 128 steps | Speedup |
|---|---:|---:|---:|
| 1491006541 | 18.70 s | 5.58 s | 3.35× |
| 42 | 21.53 s | 5.89 s | 3.66× |
| 2140138500 | 19.52 s | 5.69 s | 3.43× |

All 12,288 comparisons met the strict tolerances and agreed on feasibility.
Maximum relative gradient error was 7.62e-15. Times exclude warmup and accuracy
checks. A prior paired run measured 3.33–3.60× on the same inputs.

On 1491006541, a longer run continued the same 32 starts for 1,024 steps.
It processed 32,768 evaluations in 46.78 s of optimizer time, about 700 per second.
Native CPU checks every 128 steps agreed on feasibility and met the accuracy
tolerances across all 256 checkpoint comparisons. The median objective fell to 4.48.
Feasibility fluctuated from 22 to 29 designs and ended at 24. For library
generation, save each start's best feasible result and verify it independently.
Throughput measures evaluations. The number of distinct validated designs remains unknown.

## Numerical method

The CPU builds coefficients in double precision. For Metal sweeps, the host stores
the same instruction's values for independent components in adjacent memory.
This lets it multiply contiguous arrays during forward and reverse evaluation.
It precomputes where output derivatives accumulate, preserving the addition order.
Once the Metal adjoint solves finish, the host writes signal and noise contributions
directly into the signal entries without an intermediate sparse matrix.

Metal represents each complex component
as a sum of two floats, including low bits lost when a reflectivity rounds to one.
The kernel uses safe math, compensated products and a static sparse elimination plan.
One SIMD group works on a system. Independent operations share a level. The triangular
solves update each vector in device memory, eliminating a per-group copy and its storage.
The reverse pass reuses the forward factors. For gradient calls, the host saves only the
frequency-dependent component values needed to compute derivatives. Workers claim designs
as they finish. For a single design, up to three workers per sweep assemble the frequency rows.

The initial plan includes every possible signal source, readout port and noise source.
It propagates reachability in substitution order. All residual corrections use the
full plan. The first correction uses worker-local scratch until another correction
needs the low part of that solution.

The host computes compensated residuals against the original coefficients, rescales each
right-hand side by a power of two and sends corrections back to Metal. Settled systems skip
later solves. After the first correction, the host schedules only pending systems.
After six ordinary corrections, the host estimates a complex geometric sum
multiplier from successive corrections. This can suppress oscillating and growing
errors. It requires the projection to explain at least 90% of the squared norm
of the first correction and bounds the multiplier magnitude to [2⁻¹⁰, 2¹⁰].
Only a fresh ordinary correction at or below unit roundoff can confirm
convergence in this phase. Nonfinite results or nonconvergence after 63
corrections raise errors. Static pivots and the float exponent range still
limit the GPU. There is no automatic CPU retry.

The native CPU reference now checks slow systems as well. See the
[refinement checks](metal-results.md#slow-convergence) for the numerical
bug, the independent verification and commands to repeat the comparisons.
