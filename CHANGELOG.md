# Changelog

## 0.2.0 (unreleased)

First release planned for PyPI.

- Drop-in API: `import differometor_fast as df` provides differometor's top-level names;
  `simulate`, `run_simulation_step`, `run` and `run_setups` use the fast engine.
- `patch_differometor()` / `unpatch_differometor()` route differometor's own functions through
  the fast engine, also as a context manager.
- `initial_parameters(arrays)` gives the optimized-parameter vector of the built setup.
- `fast_simulate` accepts every sweep shape differometor builds. Parity on differometor's
  Voyager and aLIGO setups (three modulation modes, frequency and carrier sweeps, gradients)
  is in `tests/test_dropin.py`; `allow_unverified` is ignored there.
- Dependencies relaxed to `differometor>=0.0.5,<0.0.7` and `jax>=0.9.0.1` (tested on jax
  0.9.0.1 and 0.12.0.1). The dfbench extra still pins dfbench 0.3.3.
- Code formatted with ruff; CI and a trusted-publishing workflow.
- Opt in to the CPU cold-start profile with `configure(profile="cold")` or
  `DIFFEROMETOR_FAST_PROFILE=cold`. The official single-core START Hack UIFO first run
  fell from 18.83 s to 3.49 s. Warm evaluation rose from 70 ms to 281 ms.
  [Benchmark and configuration](docs/cold-start.md)

- `physics="finesse"` (`configure`, `run_build_step`, `make_uifo_problem`): an opt-in build that
  agrees with Finesse 3 entry by entry. It corrects four departures of differometor's builder:
  the lower signal sideband evaluated at +f (aLIGO laser-amplitude coupling 3e-4, Voyager's
  through the homodyne readout 8e-2), the reflection used in the displacement-to-field
  coupling, the back surface of a tilted beamsplitter between two refractive indices, and the
  missing vacuum at open ports of directional beamsplitters and `nothing` components (Voyager
  without its squeezer: quantum noise 25x too small). The default `physics="upstream"` builds
  exactly what differometor builds. Costs 2-10 % per call. [Accuracy](docs/accuracy.md)
- `differometor_fast.finesse_reference`: translate a `Setup` into a `finesse.Model`, solve it
  with Finesse and compare fields, transfer functions, quantum noise and the system matrices
  themselves. `scripts/finesse_suite.py` runs 34 cases; Finesse is not a dependency.
- A `simulate` call with concrete inputs (no `jit`, `grad` or `vmap` around it) is solved on
  the host in NumPy, without tracing or compiling: Voyager with 100 frequencies takes 4.5 ms
  per call instead of 373 ms, and 0.05 s from process start instead of 6.1 s.
  `configure(eager="jax")` restores the eager JAX engine. [Host route](docs/host.md)
- `import differometor_fast` no longer imports JAX, differometor's package initializer or
  Plotly (0.03 s instead of 0.17 s). JAX loads on the first use of a JAX path. Without JAX in
  the process the results are NumPy arrays.
- `differometor_fast.host`: `simulate` and `simulate_with_pullback`, the JAX-free API of the
  host engine.
- `run_build_step` runs differometor's builder in NumPy in every profile (0.4 s to 0.01 s per
  build); `configure(build="jax")` restores the eager JAX build.
- `configure(device="gpu" | "cpu" | "auto")` and `DIFFEROMETOR_FAST_DEVICE`. [Device](docs/gpu.md)
- `make_uifo_problem(..., fast_build=True)` constructs a dfbench problem in 0.44 s instead of
  8.2 s; the objective agrees to 1e-13 relative, not bit for bit.
- `scripts/bench_matrix.py`: setup × workload timings through the public API.

## 0.1.0 (2026-10-17, not published)

The engine used for the Learn2Design 2026 post-competition runs: dfbench UIFO integration,
verified-configuration registry, GraviTune grids, health screen, footprint options.
