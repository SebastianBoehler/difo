# CPU cold-start profile

The `cold` profile prioritizes the first result on CPU. It runs sparse LU levels in
NumPy through a JAX host callback and uses an algebraic incidence-angle projection for
three optical component functions. The engine still computes forward and reverse-mode
derivatives through the same implicit linear solves.

## Enable the profile

```python
import differometor_fast as df

df.configure(profile="cold")
# Build the setup and call df.simulate as usual.
```

Call `configure` before the first JAX device query or computation. To select the profile
at import time, set `DIFFEROMETOR_FAST_PROFILE=cold`. For a CPU-only process on a machine
with accelerator plugins, also set `JAX_PLATFORMS=cpu` before importing JAX.

- The profile adds `--xla_backend_optimization_level=0` to `XLA_FLAGS`. JAXlib 0.9 and
  0.10 also get `--xla_cpu_use_fusion_emitters=false`. A process that can run on at most
  two CPUs also gets `--xla_cpu_parallel_codegen_split_count=1`, because splitting each
  program into 32 LLVM modules only adds compile time without parallel workers. Explicit
  flags take precedence.
  XLA settings apply across the process. A mixed or accelerator platform selection
  leaves these compiler settings alone.
- The profile enables synchronous CPU dispatch before backend initialization. It avoids
  a one-core deadlock when Python compiles a new program while a host callback runs.
  The callbacks also support nested `vmap`. If callback batching or synchronous CPU
  dispatch is unavailable, the profile uses the JAX sparse LU level loop on CPU.
  GPU and TPU use their existing level modes. An explicit `set_level_mode` takes
  precedence over the profile.
- If JAX has already initialized a backend, `configure` warns and skips the flags. The
  callback-free loop is used unless the package had already configured synchronous
  CPU dispatch. `configure(profile="default")` selects the default solver for future
  traces. Previously traced functions and process-wide XLA and dispatch settings retain
  their configuration. Use a fresh process to compare profiles.

The cold profile also evaluates each component function once on whole input columns
instead of under `vmap(vmap(...))`. Only functions whose scalar program contains
elementwise operations, small array literals and indexing qualify. They run with a
private copy of their module's functions, in which `standardize_output` stacks arrays.
Differometor's modules are not changed. A function that fails on columns uses `vmap`. On
the public UIFO fixture this shortens forward tracing by about 0.07 s and forward
compilation by about 0.1 s, and the outputs are identical bit for bit.

Under the cold profile, the public `run_build_step` runs Differometor's builder and
component functions with NumPy in place of `jax.numpy`. Eager JAX compiled 64 one-operation
programs for the public UIFO build (0.37–0.45 s); the NumPy build takes about 0.05 s. The
result still holds JAX arrays. The public UIFO fixture builds bit for bit. On Voyager, NumPy
rounds a few matrix entries one ulp differently, and `simulate` recomputes those entries,
so the outputs are identical. The swap of the two modules' `jnp` is process-wide while it
lasts, so other threads must not call Differometor's component functions during a cold
build. If the NumPy build raises, the JAX build runs instead. Differometor imports Plotly in
its package initializer. A lazy Plotly import (about 0.03 s) needs a change in Differometor and
remains in the standalone challenge patch. [`scripts/challenge_patch.py`](../scripts/challenge_patch.py)

The cold programs contain no LAPACK call. The sparse LU's factor callback also inverts the
dense root block with NumPy, and each sparse solve is one callback: the levels, the product
with the root inverse and the diagonal scaling. The carrier callback eliminates disjoint
unit-pivot rows and inverts the remaining block with NumPy. The carrier solves multiply
by the reconstructed inverse. Lowering the first LAPACK call
makes jaxlib import SciPy for the LAPACK symbols, and the forward trace and lowering took
0.19 s longer with it. Multiplying by an inverse rounds differently from triangular solves.
Every carrier and core solve is refined, so the outputs change only at round-off level.
`pivot_stats` factors the root block again with a NumPy partially pivoted LU.
`kind="dense"` still uses LAPACK.

## Official START Hack benchmark

Medians of three fresh processes per variant, interleaved on logical CPU 2. The runner
used Linux arm64 in Docker on an Apple M4 Max, JAX 0.9.0.1, float64, one numerical
thread, `--xla_cpu_multi_thread_eigen=false`, and the persistent compilation cache off.
The public 3×3 UIFO fixture evaluates 101 frequencies and differentiates 193 parameters.

| Phase | `c44f739` | Default | Cold |
|---|---:|---:|---:|
| Setup (s) | 0.955 | 0.909 | 0.862 |
| Trace, lower and compile (s) | 17.858 | 17.820 | 2.335 |
| Forward (s) | 0.0574 | 0.0635 | 0.1451 |
| Sensitivity (s) | 0.00058 | 0.00062 | 0.00047 |
| Gradient (s) | 0.0326 | 0.0329 | 0.1553 |
| **First-run total (s)** | **18.938** | **18.826** | **3.491** |
| Warm evaluation (ms) | 69.6 | 69.7 | 281.3 |

Setup includes imports, backend initialization, input parsing and building the setup.
First-run total includes host transfer. The report takes each phase median independently.
Cold was 5.39× faster on the first evaluation and took 4.04× as long per warm evaluation.
The forward, sensitivity and gradient programs had the same StableHLO hashes under
default and `c44f739`. All saved default arrays matched that baseline bit for bit.

The official sensitivity and finite-difference gradient checks passed in all nine
processes. Maximum absolute log-sensitivity error against the public reference was
`5.374238e-6` for default and `5.374242e-6` for cold. The official limit is `1e-5`.
Between cold and default, maximum pointwise relative sensitivity error was `5.34e-10`
and relative gradient L2 error was `5.71e-10`. The incidence-angle component values
and projection derivatives were also checked separately at `1e-12` relative tolerance.
When only the projection changed within the cold profile, the official fixture's
carrier, signal, noise, sensitivity and powers matched bit for bit. The gradient
difference had relative L2 error `2.86e-24` and maximum absolute error `1.76e-19`.

The earlier stock solver, measured before the forward refinement loop and 32-row dense
root, took 27.75 s for its first run and 68.0 ms warm. These are the maximum differences
from its saved outputs across the three current processes for each profile.

| Output and relative error metric | Default vs stock | Cold vs stock |
|---|---:|---:|
| Carrier (L2) | 0 | `2.04e-16` |
| Signal (L2) | `3.08e-10` | `2.53e-10` |
| Noise (L2) | `1.61e-10` | `2.28e-10` |
| Power (L2) | 0 | `2.33e-16` |
| Sensitivity (maximum pointwise) | `6.13e-10` | `4.34e-10` |
| Gradient (L2) | `1.02e-9` | `1.59e-9` |

The adapter closes over the setup arrays so the fast engine can read its concrete index
arrays. It calls the public drop-in API and retains the official timers and validator.
Use an unmodified challenge checkout. [`scripts/benchmark_challenge.py`](../scripts/benchmark_challenge.py)

```bash
for profile in default cold; do
  for repeat in 1 2 3; do
    taskset -c 2 env DIFFEROMETOR_FAST_PROFILE="$profile" PYTHONHASHSEED=0 \
      XLA_FLAGS=--xla_cpu_multi_thread_eigen=false PYTHONPATH=src \
      python scripts/benchmark_challenge.py /path/to/start-hack-munich-2026 \
      --cpus 1 --repeats 3 --output "results_${profile}_${repeat}.json" \
      --save-arrays "results_${profile}_${repeat}.npz"
  done
done
```

## Host linear algebra without LAPACK

These runs compared the cold profile at `1bab8c0`, whose programs called LAPACK, with the
LAPACK-free programs. They used the official runner in fresh containers pinned to logical CPU 3,
with the setup described above. The host was shared and busy, with a load average of 20 to 29,
so the table reports medians of 11 interleaved processes per variant. Python imports do not
change between the variants, so the last row also leaves them out.

| Phase | `1bab8c0` cold | Cold |
|---|---:|---:|
| Imports (s) | 0.637 | 0.689 |
| Forward trace and lower (s) | 0.632 | 0.442 |
| Forward compile (s) | 0.550 | 0.489 |
| Forward (s) | 0.103 | 0.100 |
| Gradient trace and lower (s) | 0.139 | 0.108 |
| Gradient compile (s) | 0.491 | 0.475 |
| Gradient (s) | 0.096 | 0.087 |
| **First-run total (s)** | **2.811** | **2.548** |
| First-run total without imports (s) | 2.159 | 1.828 |
| Warm evaluation (ms) | 185.1 | 173.4 |

All 22 processes passed the official checks. Maximum absolute log-sensitivity error was
`5.374242e-6` at `1bab8c0` and `5.374238e-6` without LAPACK. Against the saved `1bab8c0`
cold outputs, the largest relative differences were `7.8e-13` (carrier, L2), `2.8e-10` (signal,
L2), `1.7e-10` (noise, L2), `5.9e-10` (sensitivity, pointwise) and `1.8e-9` (gradient, L2).
These are the same size as the differences between the cold and default profiles. Against
Differometor, the sensitivity differed by at most `9.16e-8` and the gradient by
`7.54e-8` (L2), as before. Repeated processes produced bit-identical outputs. The default
profile's three StableHLO programs are unchanged.

In steady state, one forward pass spent 36–38 ms in host callbacks, up from 26–28 ms. That
included 13 ms to factor and invert the 101 sparse systems and 6 ms to invert the carrier
matrix. The gradient program spent 17–18 ms in six solve callbacks, as before in twelve.

### SciPy SuperLU and host-resident factors

A prototype replaced the host sparse LU with `scipy.sparse.linalg.splu`: one SuperLU
factorization per frequency, then `solve` with `trans` set to `N`, `T` or `H`. The factor
callback kept the 101 SuperLU objects in a host registry and returned integer tokens, which
the solve callbacks looked up. A second prototype used the same registry for this package's
NumPy factors. Both prototypes ran with the carrier inverse above, in five interleaved rounds.

| Variant (5 processes) | First run (s) | Forward (s) | Warm (ms) | Factor (ms) | Solves per program (ms) |
|---|---:|---:|---:|---:|---:|
| `1bab8c0` cold | 2.817 | 0.106 | 187.4 | — | — |
| Cold | 2.594 | 0.103 | 173.4 | 13 | 17–18 |
| SuperLU, host registry | 2.683 | 0.267 | 158.9 | 20–26 | 13–15 |
| NumPy factors, host registry | 2.599 | 0.088 | 154.0 | 13–15 | 14–15 |

SuperLU's first factorization took 0.20 s, mostly to import `scipy.sparse.linalg`, and each
later one took 20–26 ms for 101 systems. The NumPy level loop factors them in 13 ms. The
registry, not SuperLU, made warm evaluations faster: the solve callbacks received only the
tokens and right-hand sides instead of about 10 MB of coefficients per call, which they had
also transposed (0.8 ms per call). The tokens point to state outside JAX, so
a pullback kept past the registry's capacity can no longer find its factors. The package
keeps the factors in JAX arrays.

## `cold-host` profile (experimental)

`configure(profile="cold-host")` (or `DIFFEROMETOR_FAST_PROFILE=cold-host`) is `cold` plus
NumPy evaluation of the optical matrix entries on the host with a hand-written reverse pass.
The forward and gradient XLA programs shrink (optimized entry HLO 894 -> 346 forward, 1083 -> 532
backward), which removes about 0.9 s of trace, lowering and compile time.

Limits: first-order reverse mode only. `jax.jvp` and Hessian-vector products are rejected, so use
`cold` or `default` if you need them. CPU only; GPU-default processes use the existing JAX path.
Nested CPU `vmap` works through sequential callbacks. Results differ from `cold` at round-off
level (gradient relative L2 about 4e-10).

At `8c6532f`, three interleaved fresh processes per profile ran on one pinned core
with the cache off (Docker arm64 on an M4 Max). Median first runs took 2.23 s for
`cold` and 1.51 s for `cold-host`. Warm evaluation took 163 ms for both.
The validator passed in all six processes.

### Complete first run after the host runtime changes

Eleven interleaved fresh Python processes per variant ran inside one Linux arm64
Docker container pinned to logical CPU 3 on an Apple M4 Max. The runs used JAX
0.9.0.1, float64, one numerical thread, and the persistent compilation cache off.
The official workload had 101 frequencies and 193 parameters.

| Phase | `cold-host` at `8c6532f` | `cold-host` optimized | `cold` at `8c6532f` | `cold` optimized |
|---|---:|---:|---:|---:|
| Imports, initialization and setup (ms) | 460.5 | 411.8 | 404.4 | 438.4 |
| Forward trace / lower (ms) | 233.8 | 230.6 | 420.9 | 417.8 |
| Forward compile (ms) | 161.5 | 155.2 | 481.6 | 454.5 |
| Forward execution (ms) | 95.9 | 77.2 | 95.8 | 77.5 |
| Readout trace / lower (ms) | 32.5 | 30.8 | 18.1 | 17.8 |
| Readout compile (ms) | 14.5 | 14.7 | 15.3 | 14.9 |
| Readout execution (ms) | 0.57 | 0.59 | 0.53 | 0.51 |
| Pullback trace / lower (ms) | 52.3 | 53.6 | 101.3 | 97.5 |
| Pullback compile (ms) | 216.1 | 207.8 | 424.0 | 431.2 |
| Pullback execution (ms) | 94.9 | 78.0 | 86.6 | 77.7 |
| Host transfer (ms) | 0.26 | 0.20 | 0.31 | 0.30 |
| First execution including readout and transfer (ms) | 193.8 | 154.4 | 186.1 | 156.6 |
| **Complete first run (s)** | **1.419** | **1.251** | **2.066** | **2.046** |
| Warm evaluation (ms) | 174.4 | 150.7 | 165.5 | 148.2 |

Each row reports its own median. First execution was faster in all 11 pairs for
both profiles. The median paired reduction was 34.7 ms for `cold-host` and 25.1 ms
for `cold`. Complete first-run paired reductions were 123.8 ms and 12.5 ms,
respectively. Imports and compilation varied with host load. A separate seven-pair
run using a fresh container per process measured complete first-run medians of
1.688 → 1.596 s for `cold-host` and 2.568 → 2.494 s for `cold`.

All 72 uninstrumented cold-profile processes passed the official sensitivity and
finite-difference checks. The maximum optimized absolute log-sensitivity error was
`5.374237e-6` against the `1e-5` limit. Against `8c6532f`, the maximum pointwise
relative sensitivity difference was `8.36e-10`. The maximum relative gradient L2
difference was `5.30e-10` for `cold-host` and `8.61e-10` for `cold`.

Three fresh processes per default variant produced bit-identical saved arrays.
The three default programs (forward, readout and pullback) also had identical
StableHLO hashes. Warm medians were 72.40 → 71.55 ms. Complete first-run medians
were 20.747 → 23.340 s on the shared host, with most of the difference in compilation.

### Host runtime

The sparse factor callback normalizes each multiplier once, then reuses it in the
trailing updates. The solve callbacks receive packed coefficients and reduce only the
contributions to each destination. The forward pass saves the factors as JAX arrays.
The carrier inverse eliminates 127 disjoint unit pivots on the public UIFO before
inverting the remaining 159 × 159 block. Under `cold-host`, the optical pullback also
groups duplicate entries and parameter indices before accumulating cotangents. These
reductions operate on contiguous frequency vectors.

Each timed evaluation runs a forward pass with saved pullback inputs, the readout, and
one pullback. Benchmark validation runs the loss-only program four more times at
perturbed parameters. Those runs are outside the official first-run timer. The forward
pass calls the carrier inverse and sparse factorization once and the sparse solve six
times. The pullback calls the sparse solve six times and reuses the forward factors.
`cold-host` adds three entry callbacks in each pass. Between callbacks, XLA builds the
Schur values, evaluates the refinement residuals, and expands the solutions and
contracts the detector weights.

Separate in-process timers measured the following callback totals on three fresh
processes per variant under `cold-host`. Warm numbers average the three repeats within
each process before taking the median across processes.

| Callback, summed per program (ms) | First at `8c6532f` | First optimized | Warm at `8c6532f` | Warm optimized |
|---|---:|---:|---:|---:|
| Carrier inverse | 7.58 | 4.60 | 6.33 | 3.36 |
| Core factor, root inverse, and coefficients | 14.74 | 9.95 | 14.27 | 9.24 |
| Forward sparse solves | 23.10 | 17.25 | 25.32 | 16.76 |
| Pullback sparse solves | 24.93 | 15.78 | 22.66 | 15.50 |
| Optical entry evaluation | 4.84 | 5.93 | 3.75 | 3.55 |
| Optical entry pullback | 10.48 | 7.45 | 10.58 | 7.31 |

The first forward pass spent about 0.25 ms constructing private optical functions and
about 1 ms more than warm in each of the carrier inverse and sparse factor callbacks.
Coefficient packing reduced each forward and pullback solve program's six callback
inputs from 77.31 MB to 46.45 MB and the factor callback's outputs from 28.29 MB to
18.00 MB. These figures count array payloads at the CPU callback boundary. The solves
make three writable NumPy staging copies per call for the coefficients, diagonal, and
right-hand side.

The pullback already did zero factorizations, so a registry to reuse the forward
factorization would remove zero calls. With packed coefficients, a batch-first solve
layout took 4.69 ms versus 2.62 ms for batch-last on a captured forward solve.
Reciprocal multiplication took 1.04 ms versus 1.50 ms for coefficient construction.
Direct division preserves behavior for very small pivots. Removing padding from the
factor updates saved 0.49 ms on the captured kernel and added 0.19 ms of planning work.

Official UIFO benchmark, one pinned core, cache off, three interleaved fresh processes each
(Docker arm64 on an M4 Max, shared host): first run median `cold` 2.23 s, `cold-host` 1.51 s;
warm evaluation 163 ms for both. The validator passed in all six processes. With the startup and
compile changes below, the first run takes 1.92 s (`cold`) and 1.22 s (`cold-host`).

## Startup, trace and compile work (cold and cold-host)

The cold profiles compile without XLA's CPU fusion emitters, and then every scatter becomes a
serial `while` loop: one condition and one body computation for LLVM, and a loop over the
indices at run time. 34 of the cold-host gradient program's 35 loops were scatter-adds that
transpose static-index gathers, and the forward program had five more from static `add_at`.
Both cold profiles now use two linear primitives (`_static_index`): a static take whose
transpose is a segment sum, and a segment sum built from one gather per term, added in source
order, whose transpose is a take. The segment sum adds the same terms in the same order as the
scatter-add, so it gives the same bits; the programs around it still fuse and round differently
in places (output differences below). Both primitives have `jvp`, `vmap` and transpose rules,
so the `cold` profile keeps forward mode and Hessian-vector products. Targets with more than 16
terms keep a scatter-add. The lowering emits the gather, pad and add ops directly; `lower_fun`
traced a small jaxpr for each of about 100 call sites per program.

Trace-time NumPy planning now gives the same plans faster: minimum-degree ordering and the
symbolic fill use integer bitsets, and the sparse LU's rank-1 update terms and the Schur
products come from one vectorised cross product instead of per-pivot loops. On one core the
planning took 50 ms and now takes 15 ms. Under `cold-host`, the inputs each component function
reads come from one NumPy evaluation on taped columns instead of 15 `make_jaxpr` traces (23 ms
to 0.4 ms). The package import no longer loads the `jax.extend` package initializer (21 to 13 ms).

Official runner, unmodified challenge checkout, Docker arm64 on an Apple M4 Max pinned to
logical CPU 1, JAX 0.9.0.1, float64, one numerical thread, compilation cache off; five
interleaved fresh processes per variant, medians per phase. All 20 processes passed the
official checks (maximum absolute log-sensitivity error `5.374238e-6`).

| Phase (s) | `8c6532f` cold | Cold | `8c6532f` cold-host | Cold-host |
|---|---:|---:|---:|---:|
| Imports | 0.588 | 0.590 | 0.593 | 0.584 |
| Build | 0.050 | 0.049 | 0.049 | 0.047 |
| Forward trace and lower | 0.421 | 0.358 | 0.233 | 0.156 |
| Forward compile | 0.444 | 0.379 | 0.163 | 0.117 |
| Forward | 0.093 | 0.084 | 0.100 | 0.084 |
| Sensitivity (trace, lower, compile, run) | 0.031 | 0.030 | 0.031 | 0.031 |
| Gradient trace and lower | 0.101 | 0.103 | 0.064 | 0.040 |
| Gradient compile | 0.415 | 0.257 | 0.202 | 0.077 |
| Gradient | 0.084 | 0.077 | 0.087 | 0.072 |
| **First-run total** | **2.216** | **1.924** | **1.562** | **1.217** |
| First-run total without imports | 1.631 | 1.332 | 0.958 | 0.633 |
| Warm evaluation (ms) | 161.0 | 157.4 | 161.7 | 141.5 |

The cold-host gradient program shrank from 4687 to 2178 compiled HLO lines and from 35
`while` loops to none. The default profile is unchanged: its saved arrays matched `8c6532f`
bit for bit, and its first run took 16.44 s against 16.61 s (three processes each). Against
`8c6532f`, the cold-host outputs differ by at most `1.8e-10` (signal, relative L2), `6.8e-10`
(gradient, relative L2) and `4.4e-10` (sensitivity, pointwise); cold by up to `9.7e-10`
(gradient). These are the same size as the differences between the cold and default profiles.
Repeated processes gave bit-identical outputs.

Rejected, with the measurement (Docker arm64, one pinned core, medians of 3–6 processes):

- One gather of a padded (n, K) table plus a reduction for the segment sum compiled slightly
  faster but ran 4× slower at `-O0` (5.8 against 1.3 ms for the largest Schur segment sum,
  through its K times larger intermediate). First runs were equal; warm evaluations took 25 ms longer.
- Calling each core solve once for all sweep rows, so JAX does not batch the four
  `custom_linear_solve` jaxprs twice under `vmap`: forward trace −10 ms, lowering +5 ms.
- Unrolled refinement instead of `fori_loop`: forward compile −13 ms, gradient lowering +8 ms,
  execution within noise.
- Refinement steps inside the host callbacks: an upper bound with no refinement at all saved
  only 10 ms of forward and 20 ms of gradient compilation.
- Trace sharing off: forward trace +9 ms.
- XLA flags `--xla_cpu_use_fusion_emitters=true` (forward compile 0.13 → 0.45 s),
  `--xla_llvm_disable_expensive_passes`, `--xla_cpu_emitter_verification_level=0`,
  `--xla_cpu_enable_concurrency_optimized_scheduler=false` and
  `--xla_cpu_copy_insertion_use_region_analysis=false` (all within noise).
- The 1.3 MB static carrier matrix and the index constants cost about 6 ms of compilation in all.
- Python imports are 0.5–0.65 s, almost all JAX's own import before the benchmark imports this
  package. The benchmark's three `jnp.asarray` conversions compile three small programs during
  setup, and the first lowering in a process builds the MLIR context.

## `cold-fused` profile (experimental)

`configure(profile="cold-fused")` (or `DIFFEROMETOR_FAST_PROFILE=cold-fused`) runs the whole
simulation as one NumPy host callback and its reverse pass as a second one
([`_fused.py`](../src/differometor_fast/_fused.py)). JAX traces only the parameter insertion,
the linking functions and the two callbacks, so trace, lowering and compilation nearly vanish.
The host side reuses the cold pieces: the NumPy component functions and their tape
(`_host_entries`), and the static-pattern sparse LU (`_sparselu`, NumPy form) for the signal
system, with one refinement step per solve. The carrier is a dense solve with three
refinement steps. The reverse pass is the hand-written adjoint of each step. The last
forward state is kept on the host, so the reverse pass does not solve the forward again.

Limits: first-order reverse mode only (no `jax.jvp`, no Hessian-vector products), CPU only,
and one carrier row. A carrier sweep (`carrier_changing_values` with several columns) falls
back to the `cold-host` engine. `vmap` runs the callbacks sequentially. Outputs match the
default engine to about 1e-10 (relative L2) and noise and power gradients to about 1e-11 on
Voyager and aLIGO (`tests/test_fused.py`). On the public UIFO grid, sensitivity is within
4e-10 and the gradient within 1.1e-8 of the default engine, the same as `cold-host`.

### Official START Hack benchmarks

Linux arm64 in Docker on an Apple M4 Max, the challenge's pinned packages (JAX 0.9.0,
NumPy 2.5.5), one CPU (`--cpus 1`, `taskset`), `--xla_cpu_multi_thread_eigen=false`,
interleaved fresh processes, medians. Differometor is the unmodified challenge checkout. Run with
`scripts/benchmark_challenge.py ... --setup aligo` for `benchmark_aligo.py`.

| aLIGO (101 frequencies, 29 gradients), 3 processes | Differometor | `cold-host` | `cold-fused` |
|---|---:|---:|---:|
| Imports (s) | 0.187 | 0.217 | 0.214 |
| Trace, lower and compile (s) | 13.204 | 0.330 | 0.091 |
| Forward (s) | 0.0491 | 0.0128 | 0.0051 |
| Gradient (s) | 0.0243 | 0.0076 | 0.0054 |
| **First-run total (s)** | **13.855** | **0.590** | **0.341** |
| Warm evaluation (ms) | 46.9 | 13.7 | 5.0 |

| UIFO 3×3 grid (101 frequencies, 193 gradients) | Differometor (1) | `cold-host` (3) | `cold-fused` (3) |
|---|---:|---:|---:|
| Trace, lower and compile (s) | 11.68 | 0.394 | 0.118 |
| Forward (s) | 27.21 | 0.073 | 0.048 |
| Gradient (s) | 2.59 | 0.058 | 0.039 |
| **First-run total (s)** | **42.11** | **0.754** | **0.454** |
| Warm evaluation (ms) | 13815 | 110.2 | 37.5 |

All runs passed the official sensitivity and finite-difference checks. About 0.13–0.19 s of
every first run is `import jax` itself, which the harness times.

## Native fused CPU kernel

Source installs and wheel builds compile the kernel when a C++17 compiler is available.
For an editable install, build it in your checkout:

```bash
python scripts/build_native.py
PYTHONPATH=src python my_simulation.py
```

The script builds for the current machine. It uses `c++` by default and accepts
`CXX` to select another compiler. Build separately on Linux x86_64, Linux aarch64
and macOS arm64 or x86_64. The shared library sits alongside the package in `src/` and an
editable install picks it up there. There are no extra Python or BLAS dependencies.

The kernel builds one sparse elimination plan for each optical topology. It evaluates
the component formulas, factors and refines the carrier and signal solves, and computes
the noise and its reverse pass without leaving native code. A native context supports a
frequency sweep or a carrier sweep and any number of detector rows. JAX `vmap` sends
the entire batch to one callback per forward or backward pass. A shared worker pool
evaluates independent designs in parallel. Set `DIFFEROMETOR_FAST_NATIVE_THREADS`
before the first batch to cap the worker count, including the calling thread. The
default uses the available logical CPUs and respects Linux CPU affinity. The kernel
uses one worker when `XLA_FLAGS` sets `--xla_cpu_multi_thread_eigen=false` and no native
cap is supplied.

The kernel retains forward factors and intermediate solutions for the most recent
differentiated batch, up to 128 MiB of saved state. The backward pass checks the complete
parameter row before reuse and recomputes any missing design. Single-design calls
reuse the context's latest single-design factors.
Batch scratch buffers belong to the most recent context and are reclaimed when a
different context runs a parallel batch.

The default profile uses the kernel for supported CPU shapes. It uses the JAX engine
when the kernel cannot load, on an accelerator, or for other shapes. Select
`profile="jax"` to use the JAX engine explicitly. The `cold-fused` profile can use the
NumPy callbacks when the shared library is absent and supports first-order reverse mode.

With `cold-fused` and the default root solver options, `patch_uifo_problem` uses the
same native kernel for the three modulation setups in the objective.
