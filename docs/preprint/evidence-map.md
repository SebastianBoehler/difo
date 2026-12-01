# Evidence map for the preprint

**Update 2026-12-01 (quiet-node reruns).** Paper numbers now come from one exclusive Galvani node
(2x Xeon Gold 5220, 32 pinned cores; job 3177671, follow-up 3180934 for differometor on one thread)
and a companion untimed job (3178347), all with Finesse 3.0.3 and differometor 0.0.6:
`data/quiet-galvani-3177671/`, `data/followup-galvani-3180934/`, `data/untimed-galvani-3178347/`
(each with a README). Resolved below: quiet x86 CPU timings (Q1.1, Q1.4), versions (Q1.5), the
3.0.3 reconciliation (`data/finesse-3.0.3/`, 3.0.2 archived in `data/finesse-3.0.2/` without UIFO
rows), the tuned FD baseline (Q3.1, `fd_*.json`), quiet chain repeats with Finesse (Q5.1), band-sweep
wall clock, seeds 1-2, Finesse re-evaluation and optical-spring check (Q4,
`data/app-band-sweep/checks/`). Still open: Apple-silicon quiet rerun (`mac/run_idle_mac.sh`, owner
runs it overnight), batch-size sweep (Q1.2), Q2 items 1-3, Q3 items 2-3, Q5 items 2-3, and
refractive-index convention change in Finesse 3.0.3 (signal entries of spaces with n != 1; probe
sensitivity differs by 6e-3; stock models unaffected). differometor's JAX CPU backend
oversubscribes with 32 threads on this node (up to 15x slower; homodyne band sweep stopped); the
paper reports each tool at its faster thread setting.

For each paper question: measured evidence already in the repo (file, number, hardware),
whether it is public-safe (see [embargo-audit.md](embargo-audit.md)), and what is missing.
"M4 Max" = Apple M4 Max laptop CPU (10P + 4E cores, 36 GB), macOS 27.2.1, Python 3.12.13.

## Q1. Speed against differometor 0.0.5 and Finesse 3

**Have (public-safe rows of `docs/benchmarks.md`; M4 Max, 2026-11-24, difo wheel `bc3ac7e`,
fresh process and venv per tool, medians over ≥3 processes):**

| quantity (aLIGO strain, 100 f, all threads) | difo | differometor 0.0.5 | Finesse 3.0.2 |
|---|---:|---:|---:|
| time to first result | 57.7 ms | 1.36 s | 639 ms |
| warm evaluation | 948 µs | 8.34 ms | 10.2 ms |
| value and gradient (46 params) | 860 µs | 13.1 ms | 501 ms (forward differences, 47 runs) |
| batch of 128, designs/s | 9,831 | 95.4 | 800 (14-process pool) |
| peak RSS during gradient | 44 MiB | 642 MiB | 174 MiB |

* Voyager (74 params): warm 1.79 ms / 32.3 ms / 17.4 ms; gradient 1.58 ms / 53.1 ms / 1.36 s;
  batch 4,024 / 17.9 / 457 designs/s.
* Setups: Fabry–Pérot, Michelson, aLIGO and Voyager in strain and laser-amplitude modes, and a
  Voyager carrier-tuning sweep. Grids: 100 and 1000 frequencies. Threads: 1 and all.
  Batch: 128 only (current revision).
* Frequency count: aLIGO warm, 1 thread, 954 µs → 9.40 ms for 100 → 1000 f (linear);
  all threads 948 µs → 2.71 ms (the kernel parallelises over frequencies).
* Start-up, install size (21 MiB vs 398 / 243 MiB) and CPU seconds: same file.
* Raw rows: `.collab/results/bench/compare.json`. It is untracked and also holds UIFO rows.
* Earlier revisions at batch sizes 1, 4 and 32 (`docs/benchmarks-history.md`) are superseded.

* **GPU first call (new, 2026-11-26, A100 64 GB, JAX 0.9.0.1, job 65307653,
  `data/gpu-compile/65307653/`, `scripts/compile_profile.py`).** aLIGO `jit(value_and_grad)`:
  difo trace 3.5 s, lower 1.3 s, XLA compile 38.6 s; differometor 1.5 / 0.5 / 23.3 s. The
  optimised program has 380 fused kernels and 6 while loops (differometor 108 and 0).
  Refinement off: 28.7 s (210 kernels, 0 loops), so refinement is ~2/3 of the gap.
  `--xla_gpu_autotune_level=0`: 25.5 s (differometor 16.8 s), loss bitwise identical. Persistent
  cache (`enable_startup_caches`) in a second process: 0.9 s. Forced compilation parallelism:
  no effect. Voyager 43.2 vs 19.6 s, UIFO 3×3 @50: 38.9 vs 17.1 s; vmap b32 aLIGO 43.7 vs 29.5 s.
  Written up in difo-public `docs/gpu.md` § "First call: compilation". Warm calls equal at
  these sizes. Cost: 4 GPUs × 5 min 52 s = 0.39 GPU-h.
  Check through the public API (job 65308093, `data/gpu-compile/65308093/`, `bench_matrix.py
  --platform cuda`, fresh process per cell; 1 GPU × 11 min 14 s = 0.19 GPU-h): first call
  default vs `--xla_gpu_autotune_level=0`: difo aLIGO 41.4 → 28.9 s, Voyager 46.7 → 35.3 s,
  UIFO 3×3 @50 42.9 → 31.2 s; differometor 30.1 → 18.2, 21.2 → 19.0, 18.9 → 17.1 s. Warm
  value+grad unchanged (difo 2.9 / 5.1 / 9.5 ms; differometor 3.1 / 7.7 / 204 ms). Without
  `--platform` and without `JAX_PLATFORMS` the fixed script inherits and records `backend: gpu`.

**Missing:**
1. **Quiet-machine rerun.** The 2026-11-24 session ran at one-minute load 5–130 (median 14).
   Rerun the public cases with nothing else running, or on a dedicated Linux node, and archive
   the raw JSON (tracked and with a DOI).
2. **Batch-size sweep** (1, 8, 32, 128, 512) for the current revision, CPU and GPU.
3. **GPU.** No public-safe GPU number exists: every A100/H100 measurement used the challenge
   workload (`docs/gpu.md`, `h100-2026-10-25.md`, `profile/*`). Measure
   `jit(vmap(value_and_grad))` for aLIGO, Voyager and the chain on one A100 or H100 against
   differometor on the same GPU (`scripts/bench_matrix.py` already covers stock setups).
   Any cluster use needs the owner's explicit request.
4. **A second CPU** (x86-64 Linux) so the claims are not tied to Apple silicon.
5. **Versions moved.** PyPI now has Finesse 3.0.3 and differometor 0.0.6 (2026-11-26); the benchmarks used 3.0.2 and 0.0.5. Rerun with the current versions, or justify the pinned ones (difo derives from 0.0.5).

## Q2. Exactness against extended precision

**Have:**
* **Truth.** `scripts/accuracy_truth.py`: SciPy SuperLU refined on a double-double residual
  (Ogita–Rump–Oishi Dot2) to the correctly rounded solution of the stored float64 system.
  Noise sums use `math.fsum`. `docs/accuracy.md` § "Solver accuracy of every engine".
* **Per engine, largest relative error over 9/100/1000 f** (`docs/accuracy.md`, M4 Max):
  native kernel ≤ 3e-15 (aLIGO/Voyager strain sensitivity), NumPy engine ≤ 4e-16, JAX engine
  ≤ 2e-14 (strain). The Voyager laser-amplitude JAX result is 5e-7, inside its conditioning
  of 2e-6. The conditioning table moves every input by one ulp.
* **Three tools against Finesse's own matrices solved in extended precision** (9 and 100 f;
  `docs/accuracy.md` § "Against differometor 0.0.5 and Finesse 3.0.2"). aLIGO strain
  sensitivity: difo 2e-13, differometor 7e-11, Finesse (KLU) 2e-12. aLIGO laser amplitude:
  2e-11 / 3e-4 (model C1) / 2e-5. Voyager strain: 1e-12 / 2e-10 / n/a (no BHD detector in 3.0.2).
* **Model equivalence.** Matrix entries agree with Finesse to ≤ 7e-13 on 30 of 34 cases and
  2e-10 on Voyager (Finesse's float64 carrier). Four departures of differometor 0.0.5 (C1–C4)
  are documented with their sizes (`docs/accuracy.md`; `scripts/finesse_suite.py`).
* **New, public: reference simulator's accuracy loss at a dark port.**
  `scripts/darkport_probe.py` → `docs/preprint/data/darkport_probe_aligo.jsonl` (M4 Max,
  2026-11-26). It shrinks aLIGO's DC-readout offset from 1.25e-4° to 1e-9°, which takes
  the dark-port carrier from 2.5e-5 to 2.0e-10 of the largest field. differometor's
  plain-LU error against its own double-double-refined pipeline grows as the inverse of
  that ratio: loss error 2.0e-13 → 2.8e-8 and gradient error 3.1e-10 → 5.3e-5. difo's gap to
  that truth stays flat at 1.6e-13 (loss) and 4.9e-9 (gradient). The flat gradient gap is the
  C1/C2 model difference, not solver error.
  **Cause:** a plain LU gives a small *normwise* error (≈ u·‖x‖). A component of size
  r·‖x‖ therefore has relative error ≈ u/r. Readouts at a dark port depend on exactly
  such components. difo refines each solve until every component has settled
  (componentwise), which removes the 1/r growth.

* **Dark-port probe extended to r ≈ 2.5e-16, with Finesse 3.0.3 (new, 2026-11-26, M4 Max;
  `data/darkport_probe_aligo_finesse.jsonl`; `scripts/darkport_probe.py --finesse` and
  `--small --finesse`).** Below 1e-9° the whole differential offset sits on `etmy`
  (`etmy-only`, rows marked), down to offset 0, where only the rounding asymmetry of the arms
  remains (r floors at 2.5e-16). differometor's plain-LU error keeps growing as 1/r:
  loss 2.8e-7 (r = 2e-11), 2.9e-5 (2e-13), 3.5e-4 (2e-14), 6.7e-3 (2e-15), 3.3e-2 / 6.8e-2 /
  1.2e-1 at r ≈ 3e-16 … 2.5e-16 (the last is 12 % of the loss, about 6 in natural-log units);
  its gradient error reaches 5e-2 at r = 2e-13 and O(1) (50–170 %) for r ≤ 2e-14. difo's gap to the
  truth stays 1.6e-13 (loss) and 4.9e-9 (gradient, the C1/C2 model difference) at every r,
  and difo agrees with Finesse's extended-precision solution to ≤ 1.1e-15 on the loss.
  **Finesse's KLU** against its own matrices in extended precision: loss error ≤ 1e-9 at all
  r (1e-15 … 8e-10, no 1/r trend). Finesse is not the failing tool here; differometor is.
  The truth loss stays −53.8344 down to r = 2.5e-16 (noise and signal both scale with the
  dark-port carrier), so the failure is purely numerical.

**Missing:**
1. The strongest published example (1.5e-3 loss and 7 % gradient error, dark-port carriers
   1e-18 of the largest, `docs/numerics.md`) is on a challenge topology. It stays private.
   For the paper, push the public probe further: a Voyager balanced-homodyne setup, or the
   chain at high finesse, until r ≈ 1e-16 and the error reaches O(1e-1).
2. differometor near Voyager's 0° beamsplitter-tuning resonance (signal-matrix condition
   ~1e17). It is in difo's matrix but has no differometor column.
3. One figure of error against r for difo, differometor and Finesse KLU (Finesse needs
   `scripts/compare.py`'s Finesse environment, which is not installed on this Mac now).

## Q3. Gradient correctness and cost

**Have:**
* Normwise gradient error of the mean log sensitivity against the truth gradient, 9 f
  (`docs/accuracy.md`): difo native 7e-16 (aLIGO strain), 9e-16 (Voyager strain), 3e-13 and
  1e-11 (laser amplitude). differometor `jax.grad` 2e-10 / 1e-10. Finesse forward
  differences at relative step 1e-6: 7e-1 on aLIGO, because a relative step on a 4 km
  arm moves its phase by thousands of radians.
* Cost: aLIGO, 1 thread, value and gradient 2.26 ms against warm value 954 µs (2.4×). All
  threads: 860 µs. Voyager 3.93 ms vs 1.74 ms. Chain N = 128: 16.2 ms vs 6.9 ms (2.3×,
  `data/scaling_chain_difo.jsonl`). Cost is independent of the number of parameters
  (aLIGO 46, chain 258), whereas finite differences cost N + 1 evaluations.
* Pilot gradient check (`scripts/app_detuned_sr.py --check`, 6 parameters): adjoint against
  central differences agrees to 2.5e-9 … 1.8e-6, which is the truncation level of the
  differences.
* Tests: `tests/test_accuracy.py` (recorded truths), `test_host.py` (pullbacks 1e-8),
  `test_dropin.py` (gradients against the refined reference).

**Missing:**
1. A **fair finite-difference baseline**: Finesse FD with a per-parameter tuned step
   (absolute step for tunings and lengths, central differences), so the 7e-1 is not read as
   Finesse's fault. Report the best FD error over steps alongside the cost.
2. Second-order and forward-mode derivatives exist only via the JAX engine. Either state this
   as a limitation or add one Hessian-vector-product check.
3. Memory of the adjoint at 1000+ frequencies against differometor (the RSS tables exist;
   add one sentence and a row for the chain).

## Q4. Does speed matter in a realistic public design optimization?

**Have (new pilot, [application-experiment.md](application-experiment.md)):** aLIGO kHz
retuning, 1–4 kHz, 100 f, 32 seeded multistart L-BFGS-B runs, M4 Max, 2026-11-26.
* 6 parameters: difo 3.3 s total, differometor 60.4 s, difo with forward differences 27.6 s.
  Projected Finesse forward differences: 287 s. All three gradient-based runs reach the same
  optimum, −54.719 (stock −54.391, i.e. 28 % lower geometric-mean strain ASD over the band).
  With forward differences only 4/32 starts reach within 1e-3 of the best, against 13/32 with
  adjoint gradients.
* ITMs fixed (4 parameters): 1.3 s / 24.7 s / 9.0 s (projected Finesse FD 95 s). Same
  optimum, −54.633 (21 % lower).

**New (2026-11-26): scaled band sweep**, 24 octave bands × 64 starts, DC and
balanced-homodyne variants (see [application-experiment.md](application-experiment.md) § "Scaled
band sweep"). Detuned SRC optima (+7° … +23°) below ~400 Hz; quadrature freedom gains up to 16 %
ASD at 30–215 Hz (not in every band); every tool reaches the same optima in all 48 cells; exact gradients use
6–7× fewer calls than FD; wall clock (loaded machine, not for the paper) difo 200 / 433 s,
differometor 2,349 / 3,997 s, Finesse FD projected ≈ 1.2 / 2.3 h.

**Missing / honest reading (pilot):** on a 4–6 parameter problem every tool finishes in minutes, so
speed alone does not decide the outcome. The paper needs the scaled-up version in
`application-experiment.md` (band sweep × multistart × more parameters), where the gaps
become hours against seconds. It also needs a check that the optimum is physically
admissible (optical-spring stability, arm power).

## Q5. Scaling with system size

**Have:**
* **New, public:** a chain of N coupled cavities (`scripts/scaling_chain.py`,
  `data/scaling_chain_{difo,differometor}.jsonl`, M4 Max, one run, shared machine). For
  N = 1 … 128 (10 … 518 unknowns, 4 … 258 parameters, 100 f), difo's value and gradient takes
  0.33 → 16.2 ms, roughly linear in N. differometor's `jit(value_and_grad)` takes
  1.9 ms → 7.10 s, which is about quadratic to cubic (dense LU per frequency). The ratio at
  N = 128 is 440×. The losses agree to ~1e-13 at every N.
* Frequency count: linear in both engines (Q1).
* UIFO 2×2/3×3/4×4 rows of `docs/benchmarks.md` (373–771 unknowns). differometor exceeds
  16 GiB at 1000 f. These need decision D of the embargo audit.

* **Chain with Finesse 3.0.3 (new, 2026-11-26; `scripts/scaling_chain.py --tool finesse`,
  `data/scaling_chain_{finesse,difo}_loaded.jsonl`; machine at load 30–60, timings indicative
  only, 3 reps).** Finesse's loss agrees with difo's to ≤ 3e-14 for N = 1 … 128. Finesse warm
  evaluation (100 f, Xaxis): 6 ms (N = 1) → 352 ms (N = 128), roughly linear (KLU is sparse
  too). Projected Finesse forward-difference gradient, (P + 1) × eval: 0.03 s → 91 s at
  N = 128 (P = 258), against difo's value and gradient 1 → 45 ms (this loaded run; 16 ms
  quiet) and differometor's 7.1 s. Rerun quiet via `run_quiet_benchmarks.sh` (step 2 now
  includes Finesse).

**Missing:**
1. Repeat the chain with ≥ 3 processes per point on a quiet machine. Add Finesse (KLU, also
   sparse: the interesting comparison) and the GPU.
2. A second, non-trivial family (for example aLIGO plus N filter or coupled cavities, or a
   branching Michelson tree) so the scaling claim is not specific to banded sparsity. Report
   fill-in and level count of the static LU.
3. Build time against N (difo builder in NumPy; differometor ~0.25–0.33 s constant per build
   in the benchmark).
