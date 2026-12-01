# Embargo audit (difo, branch `preprint-prep`, 2026-11-26)

> **This folder is private planning material.** `docs/preprint/*.md` name the challenge and its
> seeds in order to list them. Exclude the whole `docs/preprint/` folder from any public
> snapshot. Copy `docs/preprint/data/*` and the three pilot scripts separately, after review.

Scope: everything a reader could see if `SebastianBoehler/difo` were made public or mirrored
for the preprint: the tracked tree of `main`, commit messages and file history on every
local ref, and the published docs. Nothing was deleted; this is a list with recommended actions.

**Rule applied.** The challenge (Learn2Design / SPRIND) is under an organizer embargo. Treated
as embargoed: anything naming the challenge or its rounds, the dfbench UIFO *objective*
workload and its z-space/sigmoid conventions, topology seeds used in the challenge
campaigns, GraviTune band work done for the challenge, GPU measurements on challenge
workloads (A100/H100), cluster names and job IDs, and the "round-3" speed work.

**A fact that bears on the decision:** dfbench 0.3.3 (PyPI, repo
`artificial-scientist-lab/Differometor-Benchmark`), the GraviTune dataset and differometor
0.0.5 including `setups.uifo()` are all **publicly reachable** (HTTP 200 on GitHub/PyPI,
checked 2026-11-26). The embargo is therefore about our *use* of them in the challenge,
not about the packages. Whether a generic random UIFO grid (built with differometor's
public `setups.uifo`, fresh seeds, not the dfbench objective) may appear in the paper is
for the owner and organizers to decide. Until they answer, the recommended default
below keeps UIFO out of every public figure. The paper does not need it: aLIGO, Voyager,
Fabry–Pérot, Michelson, recycled Michelson and the generated cavity chain
(`scripts/scaling_chain.py`) cover speed, accuracy and scaling.

Actions: **R** remove from the public tree (keep in the private repo), **M** move to a
private companion package or repo (`difo-dfbench`), **W** rewrite on public setups (aLIGO,
Voyager, chain), **K** keep (public provenance), **D** owner decision.

## 1. Explicit challenge identity: must not be public

| item | what it says | action |
|---|---|---|
| `CHANGELOG.md:103` (0.1.0 entry) | "engine used for the Learn2Design 2026 post-competition runs: dfbench UIFO integration … GraviTune grids" | W: "0.1.0 (not published): internal version." |
| `docs/round3.md`, `docs/round3_cpu_results.json`, `docs/round3_latency_cpu.json` | "Round 3" speed variants, topology 1491006541, H100 plan | R |
| `scripts/bench_round3.py` | round-3 study through dfbench's objective | R |
| `src/difo/_engine3.py`, `src/difo/_sparselu3.py` | "Round-3 engine variants" (opt-in) | M, or keep the code and rename to "experimental engine variants" with no challenge wording (D) |
| `docs/method.md:94-99` "Experimental round-3 engines" | links round3.md | R (section) |
| `docs/method.md:78-92` "Engines of the dfbench integration" | dfbench kinds, CPU batch-8 numbers | M |
| `src/difo/uifo.py:40,138` | `"r3"` kinds, round-3 engines | M (whole file, see §2) |
| `tests/test_parity.py:103-110` | `R3_TESTED`, "round-3 engines" | M |
| `docs/profile-2026-10-24.md:19,453` | "Round 2", "round-3 engines" (whole page is the dfbench workload) | R |
| `docs/h100-2026-10-25.md`, `docs/profile/bench_h100_20261025.json`, `scripts/bench_h100.py` | H100 on the dfbench UIFO objective, topology 1491006541, z space; history also has "Learn2Design" and the Ferranti job ID | R |
| `docs/gpu.md:24-27` | H100 numbers on "the dfbench UIFO objective, 15–26x" | W (no public GPU number exists yet, see evidence-map) |
| `docs/options.md:17,30-32` | A100 allocations and crossovers | W (keep the option description, drop the allocation wording) |
| `src/difo/_autotune.py:68-82` | "Calibrated with compensated refinement on Galvani", A100 crossover | W: comment → "calibrated on an NVIDIA A100"; no cluster name |
| `tests/test_autotune_forward.py:12-20` | A100 device strings | K (a GPU model is not challenge material) once `_autotune.py` is reworded |
| `tests/test_objective_swap.py:131` | "crossed the limit on Galvani" | W ("on a Linux cluster node") and M (the test is dfbench) |

## 2. dfbench objective integration and challenge-workload evidence: move to a private companion

The integration is the challenge's evaluation path (Objective, z space, feasibility, Voyager
targets, the four-hour budget clock). Recommended: split it into a private
`difo-dfbench` package that depends on public difo; the paper describes difo only.

| item | action |
|---|---|
| `src/difo/uifo.py`, `grids.py`, `health.py`, `reference.py`, `_vmaps.py`, `_cache.py` (reference memo) | M |
| `src/difo/data/gravitune_grids.json` (public dataset; used for challenge bands) | M |
| `src/difo/_joint.py`, `_shared.py`, `_shareproof.py` (docstrings speak of "the UIFO objective") | K the code; W docstrings to "a three-setup objective" |
| `src/difo/__init__.py:17-18,59,92-95,176,201-202` exports `make_uifo_problem`, `make_fast_objective`, `patch_uifo_problem`, `grids`, `VERIFIED_CONFIGS` | W (drop exports) |
| `src/difo/_compat.py:1`, `dropin.py:156` (mentions dfbench / "public UIFO setup") | W one line each |
| `docs/dfbench.md`, `docs/bands.md`, `docs/bands/*` (7 files) | M |
| `docs/numerics.md` (all of it: dfbench z space, 35/75 topologies, seed 1428616627, "deep designs", feasibility, objective swap, A100 parity) | M; W a public numerics page from `scripts/darkport_probe.py` + `accuracy.md` "Solver accuracy of every engine" (aLIGO/Voyager rows) |
| `docs/performance.md`, `docs/perf_footprint_cpu.json`, `docs/perf_footprint_parity_cpu.json` | M |
| `docs/profile/*` (17 files; CPU/A100/H100 profiles of the dfbench objective) | M |
| `docs/cold-start.md` (UIFO 3×3 workload, "public UIFO fixture") | W on Voyager/aLIGO or M |
| `docs/testing.md` (lists parity/objective-swap/grids/bands tests, topology 1428616627) | W |
| `docs/host.md:~40` (agreement on topologies 1491006541 and 2140138500) | W (cite aLIGO/Voyager only) |
| `docs/method.md:73-77` (health screen, "35 screened topologies", 2140138500) and `:44-53` ("topology 1491006541 … 24,823 evaluations"; Schur sizes 765/396) | W: same statements on Voyager or the chain |
| tests: `test_parity.py`, `test_objective_swap.py`, `test_grids.py`, `test_bands.py`, `test_band_objective.py`, `test_footprint.py`, `test_baseline.py` + `tests/data/baseline_default.json`, `test_simulate.py`, `test_lean.py` (1491006541, 2140138500), `test_units.py:268-275`, `test_host.py:364-369` (1491006541), `conftest.py:100-102` | M (they move with the integration) |
| scripts: `parity.py`, `gpu_parity.py`, `truth.py` (topology/edge points), `bench.py`, `bench_startup.py`, `bench_auto.py`, `bench_lean.py`, `profile_core.py`, `profile_report.py`, `record_baseline.py`, `band_report.py` | M (`truth.py`'s `truth_solve` is generic: copy it into a public script; `darkport_probe.py` imports it) |
| `pyproject.toml:48,51,93` (dfbench extra, slow marker "UIFO topologies") | W |
| `.github/workflows/tests.yml:69-70` (`test-dfbench` job) | R |
| `README.md:89`, `CONTRIBUTING.md:15-21,58`, `CHANGELOG.md` lines on `make_uifo_problem`/dfbench/"UIFO objective" | W |
| `NOTICE` paragraph on `src/difo/uifo.py` mirroring dfbench `_eval_core` | moves with the file (keep it in the companion) |

## 3. UIFO grids in the public benchmark and accuracy tables (decision D)

| item | content | action |
|---|---|---|
| `docs/benchmarks.md` (84 hits), `README` banner and `docs/assets/benchmark*.svg` | UIFO 2×2/3×3/4×4 rows (seeds 2 and 3 via `compare_cases.py`, differometor's public generator) | D; default W: replace with chain N = 8/32/128 |
| `docs/assets/benchmark-detailed{,-dark}.svg` (`docs/benchmarks-history.md`) | labels "UIFO 3×3 · **1491006541**", "dfbench problem" | W or R (regenerate with `scripts/make_benchmark_chart.py` from public rows) |
| `docs/assets/architecture-detailed{,-dark}.svg` | "setups.uifo(3)" as an example input | W (example → `setups.voyager()`), D |
| `CITATION.cff` abstract | "randomly generated interferometer topologies" | D (harmless wording; drop if UIFO is excluded) |
| `docs/accuracy.md` (78 hits) | "UIFO cases are dfbench topologies"; seeds 3, 11, 42, 7, **1491006541**; `make_uifo_problem` example; "UIFO objective about 1e-10" | W: drop challenge seed 1491006541 in any case; others D |
| `scripts/finesse_suite.py:236` | seeds (2,3), (2,11), (3,1491006541), (3,42), (3,7) | W |
| `scripts/accuracy_matrix.py:44-47`, `tests/data/accuracy_truth.json`, `tests/test_accuracy.py:99` | "weak UIFO" seed **2140138500** on GraviTune 4–8 Hz; "saturated" seed **1428616627** | W (challenge-campaign seeds) |
| `scripts/compare_cases.py:14-37`, `tests/data/finesse_reference.json` (1 hit) | `UIFO_BOUNDS` = "dfbench's bounds" | D |
| `tests/test_native_optimization.py:109`, `test_cold_profile.py:215`, `test_standalone.py:24-34` | `setups.uifo(..., random_seed=2/7)` | K if D allows UIFO; else W with the chain |
| `src/difo/setups.py` `uifo()` and `constrain_inter_grid_cell_spaces` | copied from public differometor 0.0.5 (MIT) | K |

The three seeds 1491006541, 1428616627 and 2140138500 also appear in the Learn2Design
research repo's challenge campaigns (`lab/campaigns/mlcloud_dff_round3.py`), so they should
never appear in public material whatever the UIFO decision is.

## 4. Git history: a fresh-history public repo is needed

* `main` has 202 commits, of which 96 messages match challenge terms (dfbench, UIFO, round 3,
  A100/H100, challenge…). All local refs: 620 commits on 34 branches (`round3-speed`,
  `t3/*`, …).
* **Explicit names in history** (removed from `HEAD`, still in old blobs):
  "Learn2Design" in old versions of `docs/h100-2026-10-25.md`, `docs/bands.md`,
  `docs/profile/bench_h100_20261025.json` (commits `6025ae7`, `4583d97`, `27f2ceb`, `b0a26ff`);
  the "START Hack benchmark" scripts `scripts/challenge_patch.py` and
  `scripts/benchmark_challenge.py` (added `44f8cb3`, removed `b0a26ff`); cluster job IDs
  ("Ferranti job 484939" in the `5714894` subject, "Ferranti job 479903" before `3692cac`).
* Commit subjects such as "Round 3: opt-in speed variants", "H100 benchmark (Ferranti job
  484939)", "Round-2 A100 parity", "benchmark_challenge: add --setup aligo" disclose the
  campaign directly.
* No personal paths, emails or hostnames were found in tracked files (`/Users/`, `/home/`,
  `@uni-`, slurm, hostname: 0 hits). Author identities are the GitHub noreply address and
  "T3 Code".

**Recommendation.** Do not flip the visibility of `SebastianBoehler/difo`. Create a new public
repository (or flip only after replacing its history) whose first commit is a reviewed
snapshot of the cleaned tree, keep the current repo private as the archive, and tag the
snapshot that the paper cites (Zenodo DOI). History rewriting (`git filter-repo`) is
possible, but 96 messages and the deleted scripts make a fresh root commit simpler and
easier to verify. Before the snapshot: `git grep -i -E "learn2design|sprind|challenge|round.?3|dfbench|ferranti|galvani|h100|a100|1491006541|1428616627|2140138500"` must return only lines approved in §3.

## 5. Untracked local material (never publish)

`.collab/` (gitignored: board, plans, raw `compare.json` files, scratch) and `dist/`
(`differometor_fast-0.2.0` wheel/sdist under the old name). The raw `compare.json` behind
`docs/benchmarks.md` is in `.collab/results/bench/compare.json`. For the paper, re-run or
export only the public cases (aLIGO, Voyager, FP, Michelson, laser modes, tuning sweep)
into a tracked data file; check it with the grep above first.

## Addendum 2026-12-01: quiet-node reruns

New private-only material: `cluster/` (Slurm scripts with cluster, account and controller paths) and
the data folders `data/quiet-galvani-3177671/`, `data/untimed-galvani-3178347/`,
`data/followup-galvani-3180934/` (cluster name in folder names, READMEs and argv paths). Their
contents are public setups only (aLIGO, Voyager, cavity chain, fresh-seed UIFO grids 147374465,
751635400, 1092747224, 854759059); the seed grep is clean. Before any public data release, rename
the folders and strip cluster paths (same owner decision as `data/gpu-*`). The manuscript and
`difo-arxiv.tar.gz` grep clean (2026-12-01). `data/finesse-3.0.2/` is the archived 3.0.2 run with
every UIFO case removed (its UIFO seeds included a challenge seed).
