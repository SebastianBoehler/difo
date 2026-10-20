# Round 3: speed variants (CPU evidence, GPU plan)

Status: implemented and parity-checked on CPU; **not yet measured on a GPU**. v1 remains the
default engine. Every round-3 engine is opt-in:

```python
dff.make_fast_objective(seed, engine="r3-root96")            # or patch_uifo_problem(p, engine=...)
dff.fast_simulate(**arrays, optimized_parameters=x, engine="r3-root96")
```

Code: `src/differometor_fast/_engine3.py` (variants, `Config`, `PRESETS`) and
`_sparselu3.py` (wider dense root, scan tables, precomputed solve coefficients). The v1
modules (`_engine.py`, `_sparselu.py`) are unchanged. Raw CPU results are in
`round3_cpu_results.json`.

## Where the time goes

The Schur systems are tiny. For topology 1491006541 they have n ≈ 390–400 unknowns, about
1,400 nonzeros in S and about 3,200 in L\U, 33–49 sequential levels, at most 4 updates per
slot, and a dense root of only 2–18. On a GPU every level pass is therefore a very small
kernel. One `value_and_grad` call runs about 18 level-scheduled triangular solves of ~80
sequential steps each: the signal, adjoint and shared ampl/freq solves, their implicit-diff
transposes, and refinement steps 0 to 2 for each.

The kernel census agrees with the H100 measurements. From v1 to no-refinement the entry
kernels fall from 4,022 to 2,980 (0.74×), and H100 throughput rises by 204/323 = 0.63× in
time. **GPU time tracks kernel count**, so the round-3 variants mainly reduce sequential
kernels.

The remaining ~3,000 kernels, attributed by op name in v1's CPU-optimised HLO:

* about 1,540 come from the level code (concat form; one fused pass per level and solve step);
* about 800 come from grouped component evaluations (asin, sqrt, expm1, exp and so on), evaluated separately
  for the q, ampl and freq setups;
* the rest are gathers, scatters and autodiff plumbing.

XLA:GPU's horizontal fusion may merge some of the independent component kernels; the GPU
census will show.

## Variants

| variant | idea | parity, 5 topologies × 3 pts | weak-topology design gate¹ | CPU d/s b1 / b8 | compile b8 (s) | temp b8 (GB) | entry kernels b8 |
|---|---|---|---|---:|---:|---:|---:|
| differometor | original | (reference) | – | 0.76 / 0.105 | 4.6 | 34.7 | 1,216 |
| **v1** | package default: carrier refine 3 + core refine 2 | pass | pass (loss 9 %, grad 0.01 % of budget) | 24.6 / 19.6 | 7.3 | 1.36 | 4,022 |
| v1-norefine | core refine 0 (upper bound only) | pass | **FAIL** (5,000× over) | 36.1 / 22.0 | 5.2 | 1.26 | 2,980 |
| v1-dense | dense pivoted LU fallback | pass | pass | 4.1 / 4.1 | 3.3 | 4.06 | 2,246 |
| r3-coef | solve coefficients precomputed at factor time | pass | pass | 19.0 / 20.0 | 8.8 | 1.32 | 4,021 |
| r3-concat | concat level form on GPU too² | pass | pass | (= coef on CPU) | 8.1 | 1.32 | 4,021 |
| r3-scan | factor and solves as `lax.scan` over padded levels | pass | pass | 5.0 / 4.1 | **3.7** | 1.38 | 2,344 (43 while loops; v1: 5) |
| r3-root32 | dense root ≥ 32 (49 → 22 levels) | pass | pass | **29.7** / 21.6 | 6.1 | 1.32 | 3,416 |
| r3-root64 | dense root ≥ 64 (→ 17 levels) | pass | pass | 25.4 / 20.4 | 5.0 | 1.38 | 3,002 |
| **r3-root96** | dense root ≥ 96 (→ 12 levels) | pass | pass (loss 15 % of budget) | 25.8 / 17.3 | 4.6 | 1.52 | **2,783** |
| r3-root128 | dense root ≥ 128 (→ 8 levels) | pass | pass | 18.9 / 14.4 | 4.0 | 1.67 | **2,737** |
| r3-refine1 | core refine 1 | pass | pass, thin (loss **65 %** of budget) | 23.4 / 22.6 | 6.8 | 1.30 | 3,506 |
| r3-adaptive | ≤ 3 core steps, stop at 4 eps (while loop) | pass | pass | 22.6 / 16.8 | 7.7 | 1.45 | 3,118 (11 while loops) |
| r3-lu32 | complex64 LU + float64 refinement (3) | **FAIL** (1e-10 at 2140138500) | **FAIL** (NaN) | 21.9 / 26.1 | 9.3 | 1.26 | 4,627 |
| r3-inv | S⁻¹ from the sparse LU once; every solve is a dense mat-vec | pass | pass | 2.4 / 2.0 | 4.3 | **6.50** | 2,750 |
| r3-inv-root32 | inverse + root ≥ 32 | pass | pass | 2.7 / 2.8 | 4.6 | 6.31 | 2,575 |
| r3-inv32 | S⁻¹ stored in complex64 + float64 refinement (3) | pass | pass, but grad error 8.5e-6 (**16 %** of budget, ~800× v1) | 2.5 / 2.2 | 5.1 | 6.53 | 2,892 |
| r3-inv-scan | inverse + root 32 + scan | pass | pass | 0.9 / 1.1 | 4.1 | 5.24 | 2,247 (11 while loops) |

All measurements are on CPU (Apple M4 Max), dfbench z-space `jit(vmap(value_and_grad))`
on topology 1491006541, with 3 timed repetitions. "Parity" is loss ≤ 1e-12 and grad ≤ 1e-9
against the refined reference, with equal feasibility, at rand0, rand1 and edge0 of
1491006541, 42, 2026, 1428616627 and 2140138500, evaluated through the batched `vmap`
path. Worst errors over all passing variants: loss 1.5e-13 and grad 3e-14 (r3-inv32: 1.8e-13); r3-lu32 fails.

¹ The private design gate covers the 6 real designs of topology 2140138500, the weakest
topology (pivot growth up to 6.9e9). The tolerance there is max(1e-12 / 1e-9, 10× the
conditioning floor), the round-2 GPU parity rule, and the table quotes the worst error as a
fraction of that budget. Those design points are not in this repository.
² On CPU `auto` already picks the concat form, so r3-concat equals r3-coef there. It
differs only on GPU, where `auto` picks the elementwise form.

### What the CPU evidence says

* **Exactness.** Every variant except complex64 factorisation keeps v1's accuracy. Mixed
  precision is unsafe on this matrix family: with pivot growth up to 6.9e9,
  growth × eps₃₂ ≫ 1, and the c64 LU diverges to NaN. A c64 *inverse* still converges,
  but at the weak topology it leaves gradients ~800× less accurate than v1. It needs the
  health screen's dense fallback to be safe, and it saves nothing in kernel count.
  r3-refine1 passes, but at the weak designs it uses 65 % of the loss budget, so it has
  too little margin for a default.
* **Depth versus dense root.** A wider dense root cuts the sequential sparse levels from
  49 to 22, 17, 12 and 8 for roots of 32, 64, 96 and 128. That brings the kernel count of the *exact*
  engine below the no-refinement engine's (2,783 for root 96 against 2,980). On CPU the
  extra O(m³) dense work costs throughput beyond root 32, but CPU is not launch-bound.
* **Inverse.** Forming S⁻¹ once turns every solve, refinement step and transpose into one
  GEMV. Its kernel count (2,750) is lower than v1's, but its temporary memory is ~4.8× larger
  (6.5 GB at batch 8). Linear scaling gives ~26 GB at batch 32 and ~104 GB at batch 128, so batch
  128 will not fit an 80 GB H100. It is 10× slower on CPU (dense 400² mat-vecs). It is a GPU-only
  bet for batches ≤ 32–64.
* **Scan.** `lax.scan` over padded level tables halves compile time (7.3 → 3.7 s on CPU;
  GPU compile was 90–140 s per batch shape) and leaves 43 while loops (v1: 5) with tiny bodies. On CPU the
  elementwise form it requires is 4–5× slower. On GPU it trades launch count for loop
  overhead, so measure it.
* **Precomputed coefficients and concat form.** These make no difference on CPU, where XLA's CSE already
  shares the coefficient pass.
* **Adaptive refinement.** Under `vmap` the loop runs until the slowest batch member converges. It
  saves nothing on CPU, and on GPU it adds while-loop synchronisation.
* **Gradient path (custom_vjp).** No change is needed. The v1 core already uses
  `lax.custom_linear_solve`, so the adjoint reuses the LU factors with refined transpose
  solves. Autodiff only passes through the sparse Schur assembly, which is a few gather and
  scatter kernels.
* **Objective overhead (CPU).** `Objective.vmap_value_and_grad_aux` with logging costs 10–50 ms more
  per call than the raw jitted function. That is noise on CPU. On an H100 at 334 designs/s a batch-32 call takes
  ~96 ms, so the same overhead would be 10–50 %. The `overhead` stage measures it on GPU.

### Expected GPU ranking (a hypothesis to test, not a measurement)

Calibrating time ∝ kernels^1.53 on the one measured pair (v1 vs no-refinement, batch 8)
gives these batch-8 estimates: root32 ≈ 260, root64 ≈ 320, root96 ≈ 360, root128 ≈ 370 designs/s,
against v1's 204. The estimate ignores the growing batched dense-root LU (getrf on 50 × B
matrices of size m), which is exactly what the GPU sweep will price. The inverse variants
depend on GEMV bandwidth, which the proxy does not capture.

## Latency at batch 1–2 (the real optimiser regime)

An end-to-end 4 h H100 run spent ~70 % of its time at batch 2. It saw ~52 ms per call at
batch 2 and ~69 ms at batch 8, against a 39 ms benchmark at batch 8. That is about 30 ms of
fixed cost per call. `bench_round3.py` now splits that cost in two stages.

**`--stages latency`** measures every variant at batches 1, 2, 4 and 8. It reports the
fixed cost (2·t₁ − t₂) and a cumulative stage split (setup, +factor, forward,
value_and_grad, each with its entry-kernel count). It also runs a launch probe: chains of
unfusable sorts give the per-kernel launch latency, and `launch_est_ms` = kernels × that
latency. `--xla-sets default cmdbuf nocmdbuf` repeats the stage with XLA command buffers
(CUDA graphs, including while loops) forced on or off. That is the cheapest test of whether
the fixed cost is launch overhead.

**`--stages wrapper`** splits the time around the jitted core. It times the raw
`jit(vmap(value_and_grad))`, dfbench's own batched function without logging, the full
`Objective.vmap_value_and_grad_aux` with logging, and the same Objective after
`jit_objective_vmaps`.

### CPU findings

**dfbench's wrapper costs 4–13 ms per call, and none of it is logging.** dfbench binds its
batched methods as `vmap(jit(f))`. Called eagerly, that re-batches the whole jaxpr in Python
on every call:

| engine | raw jit, b1 / b2 (ms) | + dfbench eager vmap, b1 / b2 | + logging | with `jit_objective_vmaps` |
|---|---|---|---|---|
| v1 | 38.3 / 62.8 | **+12.6 / +13.3** | +0.8 / +0.1 | 38.3 / 63.3 (= raw) |
| r3-root96 | 36.6 / 69.9 | +4.0 / +4.9 | ≤ 0.3 | 36.7 / 71.7 |
| r3-scan | 183 / 325 | +1.2 / +1.8 | ~0 | = raw |

The overhead grows with jaxpr size: v1's unrolled levels and refinement make the largest
jaxpr. It is host-side Python, so it should be about as large on a GPU host, and there it sits on
top of a ~40 ms call. `differometor_fast.jit_objective_vmaps(obj)`, or
`make_fast_objective(..., jit_vmaps=True)`, compiles the same functions as `jit(vmap(f))`. The
Objective's class, logging and histories are unchanged; `test_jit_vmaps_objective_logs_the_same`
checks the counters and histories. It works on any dfbench Objective; the original differometor Objective was not measured. The
single-point `Objective.value_and_grad` is already a plain jit and has no overhead.

**The jitted core has little fixed cost on CPU.** The fixed parts are v1 ≈ 10 ms, r3-root96 ≈ 0,
r3-refine1 ≈ 11 ms and differometor ≈ 17 ms. The CPU launch probe measures 0.14 µs per kernel, so
4,000 kernels cost about 0.5 ms; CPU is compute-bound. Stage split at batch 1 for v1: setup
4 ms, factor +12 ms, forward +11 ms, backward +16 ms. On GPU the same probe gives
launch latency (typically several µs per kernel). At ~4,000 kernels that alone would be about
15–25 ms, which would explain the rest of the observed fixed cost. Only the GPU run can confirm it.

**Implications for batch ≤ 2:**

1. Use `jit_objective_vmaps`. It costs nothing in exactness and removes the eager-vmap
   overhead entirely (13 ms per call for v1 on CPU).
2. Cut kernels. The census ranks the exact engines as r3-inv-root96 (2,371), r3-scan
   (2,331), root128 (2,724), root96 (2,770) and v1 (4,009). With command buffers the
   while-loop variants (scan) may collapse further. The inverse variants have the fewest
   non-loop kernels and fit easily in memory at batch ≤ 2; on CPU they are slow
   (dense 400² mat-vecs), but on a launch-bound GPU they may win.
3. Fewer refinement passes. r3-refine1 saves about 500 kernels but uses 65 % of the error budget
   at the weak designs. Prefer cheaper passes (inverse or wider root) to fewer passes.

GPU command for this regime (~30–45 min):

```bash
python scripts/bench_round3.py --stages latency wrapper --xla-sets default cmdbuf \
    --variants differometor v1 r3-root96 r3-root128 r3-refine1 r3-scan r3-inv-root96 r3-inv-scan \
    --latency-batches 1 2 4 8 --out results_round3_latency_gpu.json
```

Raw CPU rows: `round3_latency_cpu.json`.

## Running it on the H100

`scripts/bench_round3.py` runs the parity gate, the speed sweep (designs/s at batches 8, 32,
64 and 128; compile time; XLA temp memory; peak device memory; HLO census of entry kernels,
fusions, while loops and custom calls) and the Objective-overhead probe. Each (variant,
batch) runs in its own subprocess. Results are written after every row, and reruns resume.

GPU compiles take 90–140 s per variant and shape, so split the job and start with the
promising subset. Use the challenge repo's design file, filtered to the weak topology, as
the decisive gate. Keep that file private: it is read, not copied.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
grep '"topology_seed": 2140138500' designs.jsonl > weak_designs.jsonl
V="v1 v1-norefine r3-root32 r3-root64 r3-root96 r3-root128 r3-concat r3-scan r3-inv-root32 r3-refine1"

# job 1, parity (~1.5-2 h): 5 topologies x 3 points + the 6 weak designs, per variant
python scripts/bench_round3.py --stages parity --variants $V --designs weak_designs.jsonl \
    --out results_round3_gpu.json

# job 2, speed + overhead (~1.5 h); --gate skips variants that failed job 1's parity
python scripts/bench_round3.py --stages speed overhead --variants differometor $V --gate \
    --batches 8 32 64 128 --out results_round3_gpu.json

# optional: one profiler trace per row (open in Perfetto or TensorBoard)
python scripts/bench_round3.py --stages speed --variants v1 r3-root96 --batches 32 \
    --trace traces/ --out results_round3_trace.json
```

Both jobs can share one output file if they run one after the other. Run them with
different `--out` files to run them in parallel. To test every preset, omit `--variants`.

### How to decide

1. Keep only variants that pass parity, including the design gate, on the GPU. The GPU uses
   the elementwise level form, so the CPU parity does not carry over automatically.
2. Pick the fastest at the batch the optimiser uses. If a root-m variant wins, sweep m
   (any `Config(root_min=m)`). The optimum is where the batched dense-root LU starts to cost
   more than the levels it removes.
3. Make it the default by changing `engine="v1"` in `uifo.py` and `simulate.py`, and rerun
   `pytest` plus `scripts/gpu_parity.py`.

## Next levers (not implemented)

* **Merge component evaluation across setups.** Implemented on branch `perf-footprint` as
  `joint_entries=True` (bench variants `v1-joint`, `r3-root96-joint`): one call per
  component function for the carrier, signal and noise entries of all three setups.
  Bitwise identical on CPU; 4,009 → 3,309 entry kernels. See [performance.md](performance.md).
* **Supernodal levels.** Merge consecutive levels with few pivots into small dense blocks.
  This is a generalisation of the wider root, applied to interior separators.
* **Optimiser side.** Once the core is fast, dfbench's per-call host work (aux
  histories, logging, `device_get`) becomes the bottleneck. The `overhead` stage measures it.
