# Tests and scripts

```bash
pip install -e ".[dev]"   # dfbench, pytest, ruff, build, twine
pytest                    # CPU, ~12 min: parity, drop-in, objective swap, health screen
pytest -m "not slow"      # unit tests, ~1 min
ruff check . && ruff format --check .
```

Without dfbench (`pip install -e ".[test]"`) the UIFO tests skip and the drop-in tests run.

* `test_parity.py`: default engine vs refined reference on 4 topologies (incl. a
  non-homodyne one and the 1428616627 saturated point), loss ≤ 1e-12, grad ≤ 1e-9,
  identical feasibility; the dense fallback and the batched (vmap) path; differometor's own
  error at the saturated point.
* `test_dropin.py`: the drop-in functions vs the refined reference on differometor's Voyager
  and aLIGO setups (modes, sweep lengths, carrier sweeps, gradients), `patch_differometor`,
  the traced-array fallback and differometor's signature.
* `test_simulate.py`: `fast_simulate` vs refined `differometor.simulate.simulate` on the
  space-, amplitude- and frequency-modulation setups of a UIFO (carrier, signal, noise ≤ 1e-11).
* `test_objective_swap.py`: the Objective-swap check above.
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
  deferred differometor initializer, the device option and `fast_build`.
* `test_units.py`: the LU-solve wrapper (bitwise equal to JAX's), the sparse LU (scatter and
  elementwise level forms, all transposes), indexing helpers, scope errors, the health screen and `kind="auto"`.

Scripts (`scripts/`):

* `parity.py`, `gpu_parity.py`: the full parity protocol (55 topologies by default;
  GPU job with PASS/FAIL gate, shardable, resumable). Design points can be added from a
  JSONL file; none are shipped.
* `bench.py`: the throughput and memory benchmark (each config in its own process).
* `bench_matrix.py`: setup × workload matrix through the public API (eager, jit, vmap; any
  differometor setup or dfbench UIFO topology; upstream and any checkout or profile).
* `bench_startup.py`: per-phase startup time (wall and CPU), peak RSS, latency and an output
  hash per footprint option, cold and warm cache ([docs/performance.md](performance.md)).
* `profile_core.py`, `profile_report.py`, `bench_lean.py`: phase-attributed profiles (kernel
  time per solver phase from `jax.profiler` traces), the report figures, and interleaved A/B
  timing of core options ([docs/profile-2026-10-24.md](profile-2026-10-24.md)).
* `truth.py`: the double-double truth check.
* `parity.py`, `bench.py` and `truth.py` take `--grid`; `band_report.py` summarises the
  per-band parity runs ([docs/bands.md](bands.md)).
