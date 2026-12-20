# Apple Silicon Metal results, 20 December 2026

**All 68 previously rejected designs now pass the original accuracy checks.**
The M4 Max completed 384 Adam steps at batch 32 in 17.07 s, versus 62.61 s
on the native CPU. The 1,276 difficult designs that both Metal builds could solve took
9.6% less time. Ordinary step throughput was effectively unchanged. The solver still raises on nonconvergence.

[Current paired results](profile/metal-refinement-m4-max-2026-12-20.json)
· [Previous results and rejected inputs](profile/metal-readout-m4-max-2026-12-20.json)
· [Overnight measurements](profile/metal-final-m4-max-2026-12-20.json)
· [API](metal-precision.md) · [FP32 screen](metal.md)

## Scope and reproduction

This is an opt-in backend for the 3×3 dfbench UIFO problem on the default
50-frequency broadband grid. Use a recent macOS SDK and a checkout with the native
build dependencies, JAX, dfbench, Optax and pytest installed in `.venv`. The bridge
uses Metal directly. JAX stays on CPU. The package's default device is unchanged.

```bash
source .venv/bin/activate
python scripts/build_native.py
bash scripts/metal/build.sh
export PYTHONHASHSEED=0 JAX_PLATFORMS=cpu DIFO_PROFILE=cold-fused
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q scripts/metal/test_screen.py
python -m scripts.metal.bench_steps --out build/steps.json
```

Each accuracy command writes its report before returning a nonzero exit code
on a tolerance miss or feasibility mismatch. The stress audit also reports
rejected batches. Check the exit code and report for each command.

```bash
python -m scripts.metal.bench_precise --reps 21 --out build/precise.json
python -m scripts.metal.stress --out build/stress.json
python -m scripts.metal.check_refinement --out build/refinement.json
```

Reuse one [Precise](../src/difo/metal/precise.py) instance per fixed problem. Call
`solver.value_and_grad_aux(x)` on a matrix of bounded parameters. The synchronous
call returns host arrays with derivatives in those coordinates. The Python entry
point cannot run inside a JAX trace.

## Complete optimizer steps

Each solver received the same logits and Adam state. Each timed step included
bounding, the objective, diagnostics, derivatives, the Adam update and synchronization.
After one warmup each, the two solvers alternated going first. Only the revised
Metal update drove the next step. Accuracy checks ran outside the timer.

| Layout seed | Steps × batch | CPU seconds | Metal seconds | CPU time / Metal time |
|---|---:|---:|---:|---:|
| 1491006541 | 128 × 32 | 20.490 | 5.785 | 3.54× |
| 42 | 128 × 32 | 22.000 | 5.717 | 3.85× |
| 2140138500 | 128 × 32 | 20.124 | 5.568 | 3.61× |
| Combined | 384 × 32 | 62.613 | 17.070 | 3.67× |

This works out to 720 design updates/s on Metal and 196 on CPU. All 12,288
comparisons passed. The largest relative gradient error was 7.62e-15.

In a separate paired run, the previous Metal build took 17.206 s and the
revised build took 17.244 s (0.22% longer). All outputs and Adam states
matched byte for byte. Machine load varied between runs. Compare times
within each pair of builds.

## Objective timings

Warm wall-clock medians in milliseconds for layout 1491006541, including
diagnostics. Each row uses 21 alternating pairs. Changing inputs use a new
batch on each iteration. Fixed inputs allow the CPU to reuse state.

| Input | Batch | CPU value | Metal value | CPU value + gradient | Metal value + gradient |
|---|---:|---:|---:|---:|---:|
| Changing | 1 | 10.72 | 4.69 | 21.59 | 11.07 |
| Changing | 8 | 13.70 | 8.55 | 40.79 | 15.97 |
| Changing | 32 | 46.52 | 19.12 | 151.11 | 41.93 |
| Fixed | 1 | 0.39 | 2.65 | 11.28 | 7.16 |
| Fixed | 8 | 13.92 | 9.50 | 41.07 | 16.55 |
| Fixed | 32 | 45.99 | 19.02 | 149.50 | 42.02 |

Against the previous Metal build, median time per changing gradient pair at
batch 32 fell 1.12% on layout 1491006541 and rose 0.19% on 42 and 0.18%
on 2140138500. Each case used four warmups and 40 timed pairs.
Every output matched byte for byte on these ordinary batches.

## Accuracy checks

| Test | Size | Overnight gradient misses | Current misses | Current rejections |
|---|---:|---:|---:|---:|
| Near bounds | 24,576 designs | 4 | 0 | 0 |
| Perturbations around the four failures | 768 designs | 637 | 0 | 0 |
| Difficult rows in larger batches | 20 batches | — | 0 | 0 |

The worst relative gradient error near bounds fell from 3.67e-8 to 4.32e-10.
The maximum relative loss error was 6.50e-14. All feasibility decisions agreed.
The larger batches had relative gradient error below 1e-15.

## Slow convergence

[The refinement audit](../scripts/metal/check_refinement.py) evaluates each
design separately. The first 1,344 include all 68 previous rejections.
The extra sample exposed another failure during development. It helped tune
the correction bounds, so it is no longer an independent holdout.

| Perturbation seeds | Designs | Previous rejections | Current rejections | Current accuracy misses |
|---|---:|---:|---:|---:|
| 48–53 | 576 | 29 | 0 | 0 |
| 54–61 | 768 | 39 | 0 | 0 |
| 62–69 | 768 | Unmeasured | 0 | 0 |

The 68 recovered designs had maximum relative loss error 4.15e-16 and
relative gradient error 2.20e-11 against the updated CPU. Over all 2,112
designs the largest relative gradient error was 5.67e-11. All feasibility
decisions matched. Each sample targets one unusually slow
design, so these results cannot estimate typical rejection rates.

### Performance on difficult designs

On the 1,276 previously successful designs, total time fell from 37.269 s to
33.691 s (9.60% less). The median time saving per pair was 8.23%. The median
number of Metal command buffers per call fell from 43 to 39. Each call evaluated
one design with gradients and diagnostics. Both builds warmed up twice and
alternated going first. Both passed the updated native checks outside the timer.
The 68 newly recovered designs have no successful timing baseline.

The host now schedules only pending systems after the first correction. Against
the same numerical fix without that change, median savings per pair were 2.37%
for the 68 individual solves and 0.78% for 18 overlapping batches of 32 drawn
from those cases. The device still checks its per-system completion mask.

### Why the CPU reference changed

An early experiment returned all 68 results but missed the old CPU comparison
on 15. The native sparse solver could stop on a slowing correction or return
an unfinished result after ten steps. At seed 49, scale 0.25, row 4, a
75-decimal-digit solve of the first quantum frequency showed an 11.1% relative
L2 error in the original CPU forward solution. A separate two-equation example
showed that a near-zero component could inflate the predicted convergence rate.
The [native tests](../src/difo/_native_src/tests/test_native.cpp) now include
exact solutions for both slow and misleading initial corrections.

[Native refinement](../src/difo/_native_src/sparse.cpp) now requires a correction
below unit roundoff relative to the whole solution before the stall rule can
stop a solve. It caps the previous change used to predict convergence at one.
Metal keeps its componentwise criterion and also checks the whole solution when
an inflated previous change would allow a correction larger than the square
root of unit roundoff. Both reject unfinished solves after 63 corrections.
The CPU remains the default. Previously stalled CPU results can change.

### Independent accuracy check

A local test build replaced slow or stalled native solves with 160-bit complex
LU, along with a sample of faster solves. It reused the sparse ordering and
checked every high-precision residual directly against the original matrix
entries and right-hand side before rounding. For each row the denominator was
the sum of the magnitudes of the right-hand side and individual products,
using absolute real plus absolute imaginary parts. See `oracle` in the raw
results. On the 68 previously rejected designs, this covered 2,272 slow or
stalled solves and 1,616 other solves. The largest scaled residual was
2.40e-34. All 68 comparisons passed. The largest relative gradient error
against this reference was 1.87e-11.

The check covers the linear solves. It shares component assembly,
readout and differentiation with the main reference. Boost.Multiprecision
was used only in the local test build.

## Numerical behavior

The reference is the native CPU objective in bounded coordinates, with the
same batch shape and differentiation mode. We require relative loss error
≤ 1e-12, relative gradient L2 error ≤ 1e-9 and identical feasibility. A zero
reference gradient uses absolute error. Rejected designs count separately.

The upper and lower optical sidebands nearly cancel on the four known failures.
The ratio of their combined magnitudes to the resulting signal exceeded 100
million. Returning just the detector ports changed how JAX rounded complex
products in the compiled derivative. Replaying the same Metal fields in the
native detector layout removed the discrepancy. A standalone value can itself
differ from the value returned with its gradient, even on the CPU.

[The detector check](../src/difo/metal/detector.py) estimates cancellation before
differentiation. It compares eight times machine epsilon times the sum of
sideband magnitudes with 1e-9 times the effective signal. For amplitude and
frequency noise it accounts for quantum noise in the same units. This is a
routing heuristic. Only comparison against the native result measures parity.

Ordinary batches use compact detector arrays. Sensitive batches retain the
native readout shape, including for a short last chunk. Metal still computes
the forward and adjoint solves. The host retains compact fields for all rows
and the GPU holds factors for at most 32 designs. Earlier chunks can require
another Metal forward pass for reverse mode. Full-size JAX readout buffers
and first-use compilation can increase peak memory and latency.

### Stress inputs

* The seeded edge audit uses 16 layouts and 24,576 rows. Half the logits on
  average have magnitudes between 15 and 27. The four previous failures are
  listed in the [overnight JSON](profile/metal-final-m4-max-2026-12-20.json).
  [Regression tests](../scripts/metal/test_screen.py) check each at multiple sizes.
* The perturbation audit starts from those four designs. For each seed use
  NumPy `default_rng(seed)` and multiply the bounded row by one plus random
  signs times double precision epsilon at scales 1, 4, 16, 64, 256 and 1024.
  Clip to bounds and compare 32 rows per scale. These inputs are correlated.
* For the larger batch probe, repeat the original failing 32-row block to fill
  33, 48, 64, 65 and 96 rows. Put the difficult design first and last. Compare
  gradients and loss to one full native call at each size.
* The slow systems are separate. Start from seed 2140138500, block 4, row 111
  of `edge_logits`. Add normal noise to its logits using NumPy seeds 48–53
  and standard deviations 0.1, 0.25 and 0.5. The second sample uses seeds 54–61
  and deviations 0.15, 0.35 and 0.6. Restart the generator for each combination,
  draw 32 rows, apply sigmoid bounding and test each design separately.

  The additional sample uses seeds 62–69 and deviations 0.1, 0.3 and 0.55.

After six ordinary Metal corrections or ten native corrections, the solver
estimates the sum of the remaining corrections from successive pairs.
The [projection](../src/difo/_native_src/refinement.h) must account for at
least 90% of the squared norm of the first correction. Its multiplier must
have magnitude between 2⁻¹⁰ and 2¹⁰. Metal accepts only a fresh, unweighted
correction at or below unit roundoff during this phase. Static pivots and cancellation
can still defeat refinement. Metal reports the solve direction, frequency
index and local batch row. There is no automatic CPU retry.

## Verification and limits

Nine Metal integration tests passed with `MTL_DEBUG_LAYER=1`. The targeted
native and accuracy suite passed 101 tests, with one inapplicable NumPy case skipped. Native C++ tests passed normally and
with address and undefined behavior sanitizers.

Metal runs sparse factorization and triangular solves in both directions. Each
complex number occupies 16 bytes as four floats, retaining the float exponent
range. Static pivots can make difficult systems unstable. Dependencies between
updates limit parallelism. Small batches pay command and synchronization costs
for few systems.

The CPU still computes carrier fields, component values and derivatives,
compensated double-precision residuals and JAX readout. Unified memory still
requires packing and synchronization. Overlapping GPU intervals cannot measure
occupancy. We did not measure physical bandwidth, occupancy or power.
Sampling still identified host residual calculation and correction as major
costs.

## Short final chunks in 0.3.1

If the last chunk contains 1–11 rows, the gradient solver processes it first.
This leaves a full chunk available for reverse mode if severe detector
cancellation requires the native readout shape. Results stay in input order.
Processing every partial chunk first slowed the 63-row case with a difficult
first row by 19% in a pilot, so larger chunks keep their original order.

[Paired M4 Max samples](profile/metal-chunks-m4-max-2026-12-20.json) cover
33, 37, 43 and 65 rows on layout 2140138500. Each size used two warmups
and 12 changing inputs per condition. We rotated the order of three builds
and compared values, diagnostics and gradients byte for byte against 0.3.0.
All 6,408 timed design comparisons matched. The first input in each condition
also passed the native accuracy gates. Other CPU workloads were active.

| Difficult row | Command buffers in 0.3.0 | Command buffers in 0.3.1 | Median paired time saved |
|---|---:|---:|---:|
| Last | 10,370 | 7,114 | 28.2% |
| First | 8,854 | 7,187 | 10.1% |
| None | 5,241 | 5,241 | 2.0% |

Counts sum 48 gradient calls per condition. Ordinary batches showed mixed
timings by size. Keeping additional CPU allocations produced inconsistent
gains, so the solver still releases unused row storage.

## Historical A100 context

The [October JAX/CUDA study](profile-2026-10-24.md) used an A100 PCIe 40 GB.
Its [recorded gradient median](profile/bench_lean_gpu_scatter.json) for 1491006541
at batch 32 was 76.29 ms (419 designs/s). The M4 Max hybrid measured 42.02 ms
(762 designs/s) using the same fixed-input recipe with diagnostics. CUDA
synchronized on device. Metal returned host arrays. The implementations,
software versions and loads differ. No new CUDA test ran. These figures cannot
establish hardware parity or energy efficiency.
