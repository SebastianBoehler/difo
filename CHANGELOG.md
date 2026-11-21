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

## 0.1.0 (2026-10-17, not published)

The engine used for the Learn2Design 2026 post-competition runs: dfbench UIFO integration,
verified-configuration registry, GraviTune grids, health screen, footprint options.
