# Footprint and speed (branch `perf-footprint`)

> **Update 2026-10-24.** The profile in [profile-2026-10-24.md](profile-2026-10-24.md) changed
> the core: a static share-core proof, one carrier solve for all three setups, exact sweep
> dependence of component entries, and on CPU the in-place "scatter" level form and native
> complex indexing. The CPU per-call numbers below are the earlier default; the superseded code
> paths were removed (git history before the 2026-10-24 cleanup commit).

For first evaluation of the public START Hack UIFO workload with the persistent cache
disabled, see the separate [CPU cold-start profile](cold-start.md).

Goal: make difo pleasant on a laptop (startup, memory) and cheaper per call on a
GPU, without moving a single bit of the default results. Everything below either is
**bitwise identical** to the previous default (and then on by default) or is **opt-in**.

| option | default? | numerics | what it does |
|---|---|---|---|
| trace sharing (`set_shared_traces`, `shared_traces=`) | **on** | bitwise identical | each sparse factor / triangular solve signature is traced once (cached nested `jit`) |
| canonical noise plan | **on** | bitwise identical | the lowered program no longer depends on `PYTHONHASHSEED` |
| share-core decision memo (in process) | **on** | same decision | the ampl/freq sharing guard runs once per build-array content |
| `enable_startup_caches(path)` | opt-in | bitwise identical | persistent XLA compilation cache + dfbench reference memo + on-disk guard memo |
| `enable_compilation_cache(path)` | opt-in | bitwise identical | the persistent XLA cache alone |
| `make_uifo_problem(..., reference_cache=)` | opt-in | bitwise identical | memoise dfbench's grid-only Voyager reference simulation |
| `joint_entries=True` / `set_joint_entries` | opt-in | bitwise identical on CPU; GPU parity pending | one call per component function across the q/ampl/freq setups |
| `clear_caches()` | call | – | frees the package's in-process caches during long sweeps |

```python
import difo
difo.enable_startup_caches()            # ~/.cache/difo, or $DIFO_CACHE_DIR
obj = difo.make_fast_objective(seed, jit_vmaps=True)
```

## Where a laptop's time went

Per topology on CPU, nothing is cached across processes. Startup was ~43 s for
`value_and_grad`. Only 8.5 s of that was XLA compilation; the rest was Python. The
measurements are from `scripts/bench_startup.py`: fresh process per row, topology 1491006541,
dfbench broadband grid, `jit(vmap(value_and_grad))` in z space, Apple M4 Max, jax 0.9.0.1.
They were taken at load average 9–30 on a shared machine. Raw rows:
[perf_footprint_cpu.json](perf_footprint_cpu.json).

`value_and_grad`, batch 1, wall seconds:

| phase | before (6025ae7) | default now | default + warm `enable_startup_caches` |
|---|---:|---:|---:|
| import | 0.8 | 0.8 | 0.8 |
| problem build (dfbench `UIFOProblem`) | 9.7 | 9.5 | **3.7** (Voyager reference from the memo) |
| patch (fast core + share-core guard) | 8.1 | 7.8 | **0.0** (guard decision from the memo) |
| trace | 13.5 | **5.8** | 5.8 |
| lower | 2.2 | 1.1 | 0.9 |
| compile | 8.5 | 7.6 | **1.2** (executable from the XLA cache) |
| **startup total** | **42.8** (rerun 42.9) | **32.8** | **12.5** |
| startup, process CPU s | 72.3 | 61.4 | 13.0 |

Startup totals for every mode (wall s; the warm-cache column is the second process on the same
cache directory):

| mode, batch | before | default now | + `joint_entries` | warm cache |
|---|---:|---:|---:|---:|
| value_and_grad, 1 | 42.8 | 32.8 | 30.6 | **12.5** |
| value_and_grad, 8 | 43.2 | 33.6 | 31.6 | **13.2** |
| value, 1 | 31.6 | 27.0 | 26.6 | **9.8** |
| value, 8 | 32.5 | 27.2 | 26.5 | **10.3** |

All rows of a mode have the same output hash (`out_sha`): before, after, joint, cache cold, cache
warm and single-threaded XLA give the same bits.

### What each change does

* **Trace sharing (default).** One `value_and_grad` runs the level-scheduled sparse triangular
  solve 18 times (signal, adjoint and shared ampl/freq solves, 2 refinement steps each, and
  their implicit-diff transposes). JAX re-traced, re-batched and re-differentiated each
  unrolled call. `_shared.shared` wraps the factor and each solve signature in a cached nested
  `jit`. Its batching and JVP rules are memoised, so the outer trace sees one equation per call.
  XLA inlines nested calls before optimisation, so the compiled program is the same: identical
  kernel census (4,009 entry kernels), identical bits on the baseline test.
  Trace: 13.5 → 5.8 s; lower: 2.2 → 1.1 s.
* **Persistent compilation cache (opt-in).** Executables are stored by HLO fingerprint (about
  3.5 MB per program; ~10 MB per topology including ~1,000 small eager-op entries). The cache
  also covers the eager ops that dfbench's problem construction and the share-core guard
  compile one by one. Compile: 7.6 → 1.2 s. On a GPU, where one compile took 90–140 s per
  shape (round 3), this matters most.
* **Canonical noise plan (default).** differometor's `run_build_step` orders some duplicate
  noise entries (and the unused initial `optimized_parameters`) by Python's string hash. The
  lowered program therefore changed from process to process, and the persistent cache never
  hit for `value` (it did for `value_and_grad` only by luck). The noise entry plan now takes
  each entry from the first of identical evaluations and sorts by position. That is only done
  when no row receives more than two entries, where any order gives the same bits
  ((0 + a) + b = (0 + b) + a). `test_lowering_independent_of_hash_seed` locks it.
* **Reference memo (opt-in).** `UIFOProblem.__init__` simulates three Voyager setups eagerly
  for the target sensitivities on every construction. They depend only on the frequency
  grid. `reusing_reference()` memoises that `run_setups` call (in process, and on disk with
  `enable_startup_caches`). The key covers the setups, the frequencies and the package
  versions, and a hit returns the stored output of the original call. Build: 9.7 → 3.7 s.
* **Share-core guard memo.** The guard evaluates the ampl and freq Schur systems eagerly at 3
  points (~8 s, mostly hundreds of one-op compiles). Its decision is memoised by the content
  of the arrays it reads, in process always and on disk with the startup caches.
* **Joint component evaluation (opt-in).** `eval_entries_many` evaluates each component
  function once for the carrier, signal and noise entries of all three setups. Every
  element sees the inputs and arithmetic of the separate evaluation. CPU census: **4,009 →
  3,309 entry kernels** and 135k → 93k HLO lines; compile 7.6 → 6.2 s; bitwise identical
  (tests on 4 topologies, v1 and r3-root96). It is a GPU latency bet; see below.

### Per-call latency and memory (CPU)

| mode, batch | before | default now | + joint | single-thread XLA |
|---|---:|---:|---:|---:|
| value_and_grad, 1 (ms) | 48.5 / 45.9 | 40.5 | 41.9 | 44.7 |
| value_and_grad, 8 (ms) | 452 | 441 | 455 | 446 |
| value, 1 (ms) | 25.2 | 25.9 | 32.7 | – |
| value, 8 (ms) | 305 | 308 | 324 | – |

Per-call times are medians of 30 calls, but they move by 10–30 % from process to process on
this shared machine. The same compiled program measured 25.9 and 32.9 ms for value at batch 1
in two processes. **The CPU per-call cost is unchanged within that noise**, as expected: the
default compiled program is the same, and CPU launch cost is ~0.5 ms of 4,000 kernels
(round 3).

Memory (unchanged by every option):

| | value_and_grad b1 | value_and_grad b8 | value b1 | value b8 |
|---|---:|---:|---:|---:|
| XLA temp (memory_analysis) | 0.170 GB | 1.357 GB | 0.036 GB | 0.300 GB |
| peak RSS, cold process | 3.0–3.5 GB | 4.3–4.5 GB | 2.8 GB | 2.5–2.8 GB |
| peak RSS, warm cache | 2.8 GB | 4.0 GB | 1.9 GB | 2.1 GB |

Peak RSS per phase (value_and_grad b1, cold → warm): import 0.13 GB; **dfbench problem build
1.2 GB** (its arrays are only 54 MB; the peak comes from differometor's eager build and
dfbench's construction, differometor's code); patch +0.4 GB cold, +0 warm; trace +0.1 GB;
compile +0.8 GB cold, executable load +1.05 GB warm. A laptop with 8 GB runs batch 8
comfortably; the XLA temp memory is a minor part.

### Code mappings on Linux (`vm.max_map_count`)

A Linux process may hold at most `vm.max_map_count` memory mappings (default 65,530). XLA:CPU
(jax 0.9.0.1) loads every kernel of a compiled program as its own object, with three mappings
(r-x, r--, rw-). Code compiled through `jax.jit` stays mapped for the life of the process:
deleting the function and `jax.clear_caches()` do not unmap it (an AOT `Compiled` object does
when it is deleted). Each UIFO program counts against that limit:

| program (topology 1491006541, CPU) | kernels | mappings, x86 | mappings, aarch64 |
|---|---:|---:|---:|
| `value_and_grad`, batch 1 | ~3,050 | 9,479 | 9,147 |
| `jit(vmap(value_and_grad))`, batch 2 | | 9,199–9,617 | 9,265 |
| `value`, batch 1 | | 4,908 | 4,908 |

That is about seven gradient programs per process. Past the limit, LLVM aborts the process while
compiling ("allocateMappedMemory failed with error: Cannot allocate memory", "LLVM ERROR: Unable
to allocate section memory!"), whatever the free RAM: on Galvani the abort came at 65,165
mappings and 4.1 GB RSS of a 48 GB job. macOS has no such limit. A long-running process that
compiles many objectives, batch sizes or option variants should spread them over processes,
or the limit can be raised (`sysctl -w vm.max_map_count=262144`, root).

### Evaluated and not adopted

| idea | result |
|---|---|
| `--xla_backend_optimization_level=0` | compile 49 → 26 CPU s, but **bits change** and calls are ~3× slower: rejected |
| `--xla_llvm_disable_expensive_passes` | same bits, no compile gain |
| single-threaded XLA CPU (`xla1`) | same bits, no latency gain at batch 1 or 8 on 14 cores |
| refinement steps as `fori_loop` | HLO −13 %, compile not faster, gradient moves by 7e-17: rejected |
| fewer kernels per program (initial solve inside the compensated refinement loop; float64 refinement as a loop) | −31 % kernels and mappings, compile −17–36 %; the first keeps the bits, the second moves Mac gradients by ≤ 5e-15; per call on x86 (Xeon 6226R, interleaved A/B) +21 % / +34 % (batch 1 / 8) for the first, +5 % for the second: rejected. The first iteration's residual is computed and discarded, since `vmap` turns `lax.cond` into `select` |
| AOT export (`jax.export`) | serialisation needs `flatbuffers` (not a dependency), `Exported` does not pickle, and dfbench's `vmap(jit)` Objective cannot call an exported module under `vmap`; the warm cache already removes compile, leaving the 5.8 s trace |
| float32 factor or inverse paths | round 3: complex64 LU goes NaN at the weak topology 2140138500, c64 inverse loses ~800× in gradient accuracy; not reopened |
| streamed / lazy frequency rows | temp memory is 0.17 GB at batch 1; peak RSS is build and compile, so streaming would not lower it |
| pure NumPy/SciPy CPU path | JAX dispatch is not the bottleneck (~0.5 ms of a 40 ms call); hand-written adjoints would be needed |

## Exactness gates (CPU)

* `tests/test_baseline.py` and `scripts/record_baseline.py --check`: **BIT-EXACT** with trace
  sharing and the canonical noise plan (3 topologies × 2 points).
* `scripts/parity.py` against the refined reference
  ([perf_footprint_parity_cpu.json](perf_footprint_parity_cpu.json)):
  * 8 topologies (1491006541, 42, 2026, 1428616627, the weak 2140138500, 3 random) × 3 points,
    impls fast, fastb, jointb, dense: worst 2.8e-14 loss and 2.3e-14 grad; feasibility identical.
  * 21 real deep designs (all 6 of 2140138500 plus the best design of the 15 most-designed
    topologies), fastb and jointb: worst 1.4e-10 loss and 3.0e-8 grad. 0 points beyond 10× the
    conditioning floor. jointb's errors equal fastb's at every point.
* Full `pytest` (CPU): 69 passed, 15 skipped, 2 failed. The two failures,
  `test_band_objective_matches_differometor[...]`, fail identically on the original 6025ae7:
  dfbench 0.3.3 raises "vmap_value_and_grad() requires start_logging()". They are a pre-existing
  test/dfbench mismatch, unrelated to this branch.

## GPU experiments (ready to queue; not run here)

All commands run from the repository root with `XLA_PYTHON_CLIENT_PREALLOCATE=false`. The
design file is the challenge repository's `designs.jsonl` (keep it private; it is read, not
copied). Rough H100 durations are given in parentheses.

**G1. Startup and cache on the GPU (~40 min).** Decides whether cluster jobs should call
`enable_startup_caches()` with a shared `DIFO_CACHE_DIR`. It also checks that trace sharing and
joint evaluation keep the GPU bits: compare `out_sha` across options, and between the two
`default` runs to see GPU run-to-run determinism first.

```bash
python scripts/bench_startup.py --platform cuda --modes vg value --batches 1 2 8 \
    --options noshare default joint cache --runs 2 --cache-dir $WORK/dff-cache \
    --out results_startup_gpu.json
```

**G2. GPU parity of the new paths (~2 h in 6 shards).** This is the gate for keeping trace
sharing on by default on GPU (`fastb` vs `noshare`) and for making `joint_entries` the default
(`jointb`).

```bash
python scripts/gpu_parity.py --impls ref refin fast fastb jointb noshare dense \
    --designs designs.jsonl --shard $I/6 --out results_parity_gpu_footprint_$I.jsonl
```

**G3. Latency at batch 1–8, the optimiser regime (~45 min).** Joint evaluation removes 700 of
4,009 entry kernels. Under round 3's time ∝ kernels^1.53 calibration that predicts ~25 % less
time per call at batch 1–2, if the GPU is launch-bound. `cmdbuf` checks whether CUDA graphs
already absorb the difference.

```bash
python scripts/bench_round3.py --stages latency wrapper --xla-sets default cmdbuf \
    --variants v1 v1-noshare v1-joint r3-root96 r3-root96-joint \
    --latency-batches 1 2 4 8 --out results_footprint_latency_gpu.json
```

**G4. Throughput (~1 h).**

```bash
python scripts/bench_round3.py --stages speed --variants v1 v1-joint r3-root96 r3-root96-joint \
    --batches 8 32 64 128 --out results_footprint_speed_gpu.json
```

**G5. Cache in campaign jobs.** Set `DIFO_CACHE_DIR` to a shared directory, call
`difo.enable_startup_caches()` before building problems, and compare the first and second job's
time to the first optimiser step. Cache entries are keyed by device kind, so H100 and A100 jobs
keep separate executables in the same directory.

**How to decide.** G2 must pass first. If G3 then shows a latency gain at batch 1–2, make
joint the default: set `_STATE = {"enabled": True}` in `_joint.py`, then rerun `pytest` and
`scripts/gpu_parity.py`. If G2 shows any `noshare` vs `fastb` gap beyond the gate, switch trace
sharing off on GPU.

## Tests

`tests/test_footprint.py`: the shared-trace toggle; bitwise equality of default, no-sharing and
joint cores (two points of 1428616627); joint with r3-root96 (42); `eval_entries_many` against
`eval_entries` (2026); the compilation cache (a hit in a second process, same bits); the
reference memo (same target bits, original called once, dfbench restored); the guard memo; a
lowering that does not depend on `PYTHONHASHSEED`; `clear_caches`; and the bench script.
`tests/test_baseline.py` (bit-for-bit default path) passes unchanged.
