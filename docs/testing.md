# Tests and scripts

```bash
pip install -e ".[jax,dev]"   # JAX, dfbench, pytest, ruff, build, twine
pytest                    # CPU, ~20 min on an Apple M4 Max: parity, entry points, objective swap, health screen
pytest -m "not slow"      # ~7 min
ruff check . && ruff format --check .
```

On Linux, run the full suite in worker processes: `pip install pytest-xdist`, then `pytest -n 4`. XLA:CPU keeps
three memory mappings per compiled kernel for the life of the process, and Linux caps a process
at `vm.max_map_count` (default 65,530). The whole suite in one process reaches that about 66 % in
(`test_native_optimization.py`) and LLVM aborts with "Unable to allocate section memory", with
and without the child-process fix for `test_objective_swap.py`. With `-n 4` it passes. pytest prints
a reminder in its header on such hosts. macOS has no such limit. Details:
[performance.md](performance.md#code-mappings-on-linux-vmmax_map_count).

Without dfbench (`pip install -e ".[jax,test]"`) the integration tests skip. The regression tests compare
with the differometor package, which the `test` and `dev` extras install;
`tests/test_standalone.py` runs the simulator with every import of it refused.

* `test_parity.py`: default engine vs refined reference on 4 topologies (incl. a
  non-homodyne one and the 1428616627 saturated point), loss ≤ 1e-12, grad ≤ 1e-9,
  identical feasibility; the dense fallback and the batched (vmap) path; differometor's own
  error at the saturated point.
* `test_dropin.py`: `simulate` and `run` vs the refined reference on the Voyager and aLIGO
  setups (modes, sweep lengths, carrier sweeps, gradients), `patch_differometor`, the
  traced-array fallback and differometor's signatures.
* `test_physics.py`, `test_finesse.py`: the model against recorded Finesse values and (with
  Finesse installed) against Finesse itself; an optimized signal frequency; the stock pair
  lists; what differometor 0.0.5's model misses.
* `test_standalone.py`: the simulator with differometor, dfbench and Plotly not importable.
* `test_simulate.py`: `fast_simulate` vs the refined dense solver on the
  space-, amplitude- and frequency-modulation setups of a UIFO (carrier, signal, noise ≤ 1e-11).
* `test_objective_swap.py`: the Objective-swap check above. The `jit_vmaps` objective runs in a
  child process: with the module's two objectives it would exceed Linux's per-process mapping
  limit ([performance.md](performance.md#code-mappings-on-linux-vmmax_map_count)).
* `test_baseline.py`: the default configuration's loss, gradient and violations are
  locked bit for bit on 3 topologies × 2 points (`scripts/record_baseline.py`).
* `test_grids.py`, `test_bands.py`: the grids, `GridUIFOProblem`, the registry guard and
  per-kind parity on a root band and a dense-only band.
* `test_footprint.py`: trace sharing, joint evaluation, the compilation cache, the reference
  and guard memos, and a hash-seed-independent lowering, all bitwise against the default.
* `test_lean.py`: the static share proofs (and their rejection of real differences), the exact
  sweep-dependence rule, and the two sparse-LU level forms against each other.
* `test_host.py`: the host route against the JAX engine (outputs 1e-9, pullbacks 1e-8, six
  Voyager / aLIGO modes), the routing rules, linking functions, the JAX-free process, the
  differometor package next to this one, the kernel against the NumPy engine, the device
  option and `fast_build`.
* `test_units.py`: the LU-solve wrapper (bitwise equal to JAX's), the sparse LU (scatter and
  elementwise level forms, all transposes), indexing helpers, scope errors, the health screen and `kind="auto"`.

Scripts (`scripts/`):

* `parity.py`, `gpu_parity.py`: the full parity protocol (55 topologies by default;
  GPU job with PASS/FAIL gate, shardable, resumable). Design points can be added from a
  JSONL file; none are shipped.
* `bench.py`: the throughput and memory benchmark (each config in its own process).
* `bench_matrix.py`: setup × workload matrix through the public API (eager, jit, vmap; any
  stock setup or dfbench UIFO topology; the differometor package and any checkout or profile).
* `bench_startup.py`: per-phase startup time (wall and CPU), peak RSS, latency and an output
  hash per footprint option, cold and warm cache ([docs/performance.md](performance.md)).
* `profile_core.py`, `profile_report.py`, `bench_lean.py`: phase-attributed profiles (kernel
  time per solver phase from `jax.profiler` traces), the report figures, and interleaved A/B
  timing of core options ([docs/profile-2026-10-24.md](profile-2026-10-24.md)).
* `truth.py`: the double-double truth check.
* `parity.py`, `bench.py` and `truth.py` take `--grid`; `band_report.py` summarises the
  per-band parity runs ([docs/bands.md](bands.md)).
