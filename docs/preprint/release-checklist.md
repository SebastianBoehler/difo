# Release checklist for the public candidate (private planning, 2026-11-26)

Candidate: local repo `../difo-public` (git, one root commit `825f476` on `main`, **no remote**). Built from
a snapshot of this repo's `preprint-prep` tree with the actions of
[embargo-audit.md](embargo-audit.md), as modified by the owner decision of 2026-11-26: random
UIFO grids from the public `setups.uifo` generator with **fresh seeds** may appear.

## Done in the candidate

* Removed: `uifo.py`, `grids.py`, `health.py`, `reference.py`, `_vmaps.py`, `_engine3.py`,
  `_sparselu3.py`, `_joint.py`, `_shareproof.py`, `data/gravitune_grids.json`; the dfbench
  extra, the `test-dfbench` CI job, the round-3/H100/profile/bands/dfbench/numerics/performance
  docs, `benchmarks-history.md`, the dfbench-only scripts and tests. `_cache.py` keeps only the
  compilation cache. `simulate.fast_simulate(engine=...)` accepts only `"v1"`.
* `setups.uifo` and `constrain_inter_grid_cell_spaces` stay (copied from differometor, MIT).
* Fresh topology seeds, drawn with `np.random.default_rng(20261126)` and kept when the readout is
  a single photodiode: 147374465, 751635400, 1092747224, 854759059. None occurs anywhere in this
  repo or in the research repo (`rg -uu -F -w`, 2026-11-26). They replace every old seed in
  `compare_cases`, `finesse_suite`, `accuracy_matrix` (extras now `uifo3-lowband`,
  `uifo3-saturated` with saturation seed 20261126) and the tests.
* Regenerated: the four UIFO entries of `tests/data/accuracy_truth.json` and the UIFO entry of
  `tests/data/finesse_reference.json` (Finesse 3.0.2, scratch env).
* Docs: every challenge name, campaign seed, cluster name, round name and dfbench-objective
  number removed; UIFO rows on old seeds removed from `docs/benchmarks.md` and `docs/accuracy.md`
  (to be regenerated); benchmark SVGs regenerated without UIFO rows; CHANGELOG 0.1.0 → "Internal
  version."
* New: `scripts/uifo_bench.py` (speed and dark-port/near-resonance accuracy on the fresh grids,
  size 3, 50 f), `scripts/run_quiet_benchmarks.sh` (all public benchmarks in fresh envs with
  differometor 0.0.6 and Finesse 3.0.3, raw JSON to `benchmarks/raw/<stamp>/`),
  `compare.py` versions from `DIFO_BENCH_DIFFEROMETOR` / `DIFO_BENCH_FINESSE`.
* Grep record: [public-snapshot-grep.txt](public-snapshot-grep.txt).

## Test status of the candidate (Apple M4 Max, Python 3.12, 2026-11-26)

* jax 0.9.0.1, differometor 0.0.6: full suite 274 passed, 1 failed, 4 skipped. The failure
  (`test_accuracy` uifo3-saturated, JAX engine, carrier power 1.6e-15 against a recorded 0) came
  from recording the UIFO truths under jax 0.12.1; re-recorded under 0.9.0.1, after which
  `test_accuracy.py` passes under both jax 0.9.0.1 and 0.12.1 (37 passed, 1 skipped). The full
  suite was not rerun after that re-recording.
* jax 0.12.1 (what a fresh `pip install` resolves), differometor 0.0.6: 11 failures, the same
  11 as this repo's own tree under jax 0.12.1 (blocker 2). Skips: Finesse not installed, no GPU.
* ruff check and ruff format --check: clean.

## Blockers before anything goes public (owner decisions marked D)

1. **Owner go (D).** No push, remote, visibility change, PyPI, Zenodo or arXiv without it.
2. **JAX 0.12 incompatibilities (pre-existing, also on this repo's tree).** With jax 0.12.1,
   11 tests fail: `test_static_index` (6; `jax.interpreters.batching.not_mapped` removed),
   `test_cold_profile` (4; e.g. XLA flag `--xla_cpu_use_fusion_emitters` unknown),
   `test_host_entries::test_host_projection_transpose_matches_both_sides_of_the_cut` (sign at
   the branch cut). Either fix or cap `jax<0.10` in `pyproject.toml`; CI would fail today.
3. **Quiet-machine benchmark run** with `scripts/run_quiet_benchmarks.sh` (this Mac was at
   load 8–10 on 2026-11-26). Then regenerate `docs/benchmarks.md`, the README chart and the UIFO
   rows of `docs/accuracy.md` (`scripts/finesse_suite.py uifo`, `accuracy_matrix.py`) from it.
   The script itself has only been syntax-checked; its parts were smoke-run individually.
4. **Numbers still on old (non-challenge) seeds or old versions:** `docs/cold-start.md` (UIFO
   fixture, seed 7), `docs/benchmarks.md` (differometor 0.0.5, Finesse 3.0.2, JAX 0.12.1 rows),
   `docs/accuracy.md` stock-setup tables. Not embargoed; stale.
5. **`docs/method.md`** lost its concrete Schur sizes and evaluation counts (they were on a
   campaign topology); restate them on Voyager or a fresh grid.
6. **Author e-mail (D).** `pyproject.toml` and `SECURITY.md` carry the university address.
7. **A100/H100 strings** remain in `_autotune.py` (device-name matching) and tests, and
   `SLURM_CPUS_PER_TASK` in `_hardware.py`: generic, audit category K; confirm (D).
8. **`UIFO_BOUNDS`** keep the same numeric ranges as the benchmark package's bounds, now described
   as broad physical ranges. Confirm or change (D).
9. **differometor 0.0.6** differs from 0.0.5 only in `plot.py` (diffed 2026-11-26): solver, builder
   and setups are identical, so the C1–C4 and solver findings carry over; say so in the paper.
10. Review the scripts not yet read line by line for the snapshot: `app_detuned_sr.py`,
    `compare_worker.py`, `accuracy_competitors.py`, `make_architecture.py` (grep-clean only).
11. `dist/` and `.collab/` of this repo were not copied; keep it that way.

## Update 2026-11-26 evening (follow-up experiments)

Candidate commits since the snapshot: `4efba56` (bench_matrix `--platform`, compile_profile.py,
dark-port probe to r ≈ 1e-16 with Finesse) and `0baaa5b` (band-sweep application, Finesse in the
chain probe, quiet-run steps 2/4/5 extended, docs/gpu.md § first-call compilation). Grep check
(broad pattern above plus `aifac|feyer`) clean on both; no src change, so the test status above
is unchanged. GPU use: Leonardo 65307653 (0.39 GPU-h) and 65308093 (0.19 GPU-h), 0.58 of the
3 approved GPU-h; raw data with cluster paths only under `data/gpu-compile/` here.

New or changed blockers:

12. **Concurrent public work (D).** START Hack Munich 2026 "Faster Physics" forks of
    differometor (18–22 Nov 2026; related-work.md) published sparse LU + adjoint (+ one
    refinement step) with 13–300× claims. Decide how to cite; confirm no author overlap.
13. **Finesse 3.0.3 (released 2026-11-24)** fixes a signal-matrix scaling accuracy issue, the
    QuantumBHD LO sign and pd1 conjugation. The entry-by-entry reconciliation (C1–C4, accuracy
    tables, `tests/data/finesse_reference.json`) was done on 3.0.2: rerun on 3.0.3 or scope to 3.0.2.
14. Cite numerical prior art the related work lacked: Demmel et al. 2006 (extra-precise
    refinement, componentwise bounds), klujax/SAX, cuDSS/Spineax; expect a cuDSS question.
15. Application: optical-spring stability and Finesse re-evaluation of the detuned optima;
    3 start seeds; quiet timing (all CPU timings from 2026-11-26 were at load 9–135).
16. Blocker 3 (quiet-machine run) is unchanged and now also covers the chain with Finesse,
    the extended dark-port probe and the band sweep (~2 h of the run, mostly differometor).
