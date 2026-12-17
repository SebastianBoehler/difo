# Measuring a change to difo

Use the same machine, interpreter, compiler flags and evaluator for both builds.
Install the development and quantum extras. The commands below run from the evaluator
checkout. Set BASE to a separate source tree containing the baseline.

```bash
python -m pip install -e '.[jax,dev,quantum]'
python "$BASE/scripts/build_native.py"
python scripts/build_native.py
python -m tools.harness tier0
python -m tools.harness tier1 --baseline "$BASE" --blocks 24 \
    --only sim_default sim_1t batch128_10t --record .collab/forward.json
python -m tools.harness tier2
```

For confirmation, run the same evaluator from an independently pinned checkout
and pass `--candidate /path/to/other/build` to tier1. Keep its fixtures and tolerances fixed.
Omit `--only` to run the entire catalog. Use `--only _vg_` for sensitivity gradients
and `--only spatial fock open_system` for the experimental modules.

## What the gates check

* **Tier 0** checks the native ABI, the digest of the C++ sources and headers,
  the engine that actually ran, finite values, positive noise, scalar/batch agreement,
  recorded accuracy, and real and imaginary directional derivatives. Taylor remainders
  should shrink by a factor of 3.8 to 4.2 on halving the step. A null ratio means the
  remainder stayed below numerical resolution. The live accuracy check uses an independent
  SciPy solve of the assembled system. Finesse comparisons separately check assembly.
* **Tier 1** starts one process per build and workload. Each uses two warm-ups and
  a seeded sequence of distinct inputs. Each block randomly orders the two builds
  ABBA or BAAB. Each pair sees the same inputs. The timer excludes hashing and validation.
  All samples must be finite. Output digest differences trigger comparison of every array
  with matching dtype and shape, relative tolerance 2e-11 and an absolute floor of
  2e-14 times the peak of that baseline array. A mismatch stops the run.
* **Tier 2** runs C++ tests with address, undefined-behavior and thread sanitizers,
  checks the native library and runs pytest with four workers. CI runs the slow suite
  on a schedule, manual dispatch and release. Optional tests need their dependencies.
  The timing gate is local. Shared CI runners do not enforce timing thresholds.

Use `python -m tools.harness profile` for phase counters. It rebuilds the local kernel
with instrumentation, then rebuilds normally on exit. Run it separately from timing.
Phase counters accumulate worker time and can overlap during streamed reverse passes.

## Decision rule

Average the two samples for each build in each block. Compute the median log of
candidate time divided by baseline time, then exponentiate. Resample entire blocks
4,000 times to estimate a 95% interval. The CLI displays the reciprocal as speedup.
The two separately reported medians need not divide to the paired result.

| Time ratio interval | Decision |
| --- | --- |
| Upper endpoint below 0.98 | ACCEPT |
| Lower endpoint above 1.02 | REGRESS |
| Other intervals with upper endpoint at most 1.02 | NO_REGRESSION |
| Anything wider that crosses the regression threshold | INCONCLUSIVE |

Require at least 12 blocks. A suite exits 0 with at least one accepted improvement
and no regression or inconclusive result. It exits 2 for insufficient evidence and
1 for a regression or verification failure. Repeat selected winners on a fresh run.
CPU time and process peak resident memory are diagnostics. The worker startup number
includes import, setup, input generation and warm-up. It is a single observation.

## M4 Max measurements from 17 December 2026

The [paired data](profile/paired-2026-12-17.json) include all 22 measured workloads,
24 block means per side, binary and Python digests, and resource observations.
Pairs are ordered baseline then candidate. Native workloads cover 100 frequencies
from 20 to 5,000 Hz. Every timed native output digest matched its reference.

| Workload | Reference | Paired speedup | 95% interval |
| --- | --- | ---: | ---: |
| aLIGO forward, auto | c01ee17 | 1.112× | 1.065–1.131 |
| Voyager forward, auto | c01ee17 | 1.064× | 1.055–1.080 |
| aLIGO forward, 128 designs, 10 threads | c01ee17 | 1.027× | 1.017–1.045 |
| Voyager forward, 128 designs, 10 threads | c01ee17 | 1.058× | 1.049–1.065 |
| aLIGO loss and gradient, 128 designs, 10 threads | Wave 1 | 1.083× | 1.043–1.118 |
| Voyager loss and gradient, 128 designs, 10 threads | Wave 1 | 1.067× | 1.057–1.082 |
| Spatial screen projection, order 8 | c01ee17 | 1.435× | 1.420–1.471 |
| Fock squeezing matrix, dimension 126 | c01ee17 | 3.243× | 3.157–3.295 |
| Lindblad preparation, dimension 24 | c01ee17 | 48.303× | 46.068–50.378 |
| Lindblad propagation, dimension 24 | c01ee17 | 1.252× | 1.239–1.305 |

Wave 1 is an uncommitted snapshot with the compensated optical readout, captured before
the CPU optimizations. The original readout exceeded the gradient comparison tolerance
on Voyager. Reproducing those exact gradient comparisons requires that snapshot.
The measurements predate the source ID export and a masked divide in NumPy refinement.
A separate trial sharing more grid calculations and carrier work missed the promotion
threshold and was removed. The 128-design aLIGO forward case and order-4 coupling
also missed the threshold. These are workload-specific measurements on a shared Mac.

The default JAX fixture changed when shared signal solves began refining each
right-hand side against the full system. One of six loss values and five gradient
vectors changed. The largest component change divided by that vector's peak was
1.38e-15. Feasibility and violations were unchanged. Keep the fixture fixed during
performance work and review numerical changes independently.

A [second 24-block run](profile/confirmation-2026-12-17.json) measured the
build with source verification enabled. The six native comparisons matched all
288 paired output digests. The aLIGO forward batch again missed the 2% gate.

| Workload | aLIGO speedup (95% interval) | Voyager speedup (95% interval) |
| --- | ---: | ---: |
| Forward, auto vs c01ee17 | 1.093× (1.084–1.110) | 1.101× (1.077–1.159) |
| Forward, 128 designs vs c01ee17 | 1.018× (1.009–1.028) | 1.052× (1.044–1.066) |
| Loss and gradient, 128 designs vs Wave 1 | 1.062× (1.044–1.081) | 1.053× (1.034–1.064) |

Both batches used 10 threads. On aLIGO, the new shared-factor regression test
also compared amplitude and frequency modulation at 19, 100 and 3,500 Hz.
All 486 complex signal entries matched independently factored solves exactly on CPU.
