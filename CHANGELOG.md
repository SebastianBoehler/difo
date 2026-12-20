# Changelog

## 0.4.0 (2026-12-20)

- Select `device="metal"` for the normal simulation and gradient APIs on Apple Silicon.
  Use the same setup, arrays and loss as on the CPU. Support carrier and frequency
  sweeps, full signal fields, sparse builds and multiple noise detectors.
- Share signal factors across detectors, skip exact zero adjoint sources and
  size built-in loss batches so the adjoint can reuse the forward factors.
- Extend the dfbench helpers to other root-solver grids. Retain the explicit
  `allow_unverified=True` requirement outside the dfbench verification registry.

## 0.3.1 (2026-12-20)

- Recover a two-row pivot that rounded to zero on GCC by computing the
  determinant with compensated arithmetic. Singular systems still fail.
- Reduce repeated Metal solves for gradients when a short final chunk
  and severe detector cancellation occur in the same batch. Preserve
  the original input order, readout shape and accuracy checks.
- Isolate memory-intensive reference tests on separate CI runners.
  This is the first 0.3 release intended for PyPI after the Linux checks
  blocked the 0.3.0 upload.

## 0.3.0 (2026-12-20)

- Add opt-in Apple Silicon Metal support for 3×3 dfbench UIFO batches on
  the default broadband grid. Install `difo[metal]` on macOS 15 or newer.
  The arm64 wheel includes the bridge and shaders. CPU defaults stay unchanged.
- Use `difo.metal.Precise` for forward solves and gradients. The GPU runs
  sparse solves in both directions. The CPU handles high-precision residuals
  and JAX readout. Failed refinement raises an error. Use `Screen` for
  approximate ranking of initial designs only.
- Improve native CPU sweep scheduling, reuse component and adjoint work,
  and correct premature termination of refinement on difficult designs.
- Refine shared JAX signal solves and fuse sensitivity gradients.
- Add sparse CPU assembly, force drives, KatScript support, coupled modes,
  RF sidebands, correlated noise, Gaussian states and matrix-free Lindblad evolution.

## 0.2.0 (2026-12-11)

First PyPI release.

### The package is `difo`

- The package, developed as differometor-fast, is named **difo**: `pip install difo`,
  `import difo`, repository <https://github.com/SebastianBoehler/difo>. There is no alias for
  the old import name, which was never published. The environment variables are `DIFO_PROFILE`,
  `DIFO_EAGER`, `DIFO_BUILD`, `DIFO_DEVICE` and `DIFO_CACHE_DIR`; the cache directory is
  `~/.cache/difo`.

### A standalone simulator

- **No dependency on the differometor package.** The setups, the component functions, the
  builder, the utilities and the plot of differometor 0.0.5 are part of this package
  (`difo.setups`, `.components`, `.build`, `.utils`, `.plot`; MIT, attribution in
  `NOTICE`), under the same names and with the same signatures: migrating is changing the
  import. `import difo` works with differometor uninstalled.
  Plotly is needed for `visualize_setup` only. differometor remains a test dependency (the
  regression tests compare with it) and a dependency of the optional dfbench integration.
- `difo.simulate` exports `simulate`, `run`, `run_build_step`,
  `run_simulation_step` and `run_setups`, as `differometor.simulate` does.
- `patch_differometor()` is now an optional helper for code that keeps importing differometor
  (it needs the package installed) and also routes `differometor.run_build_step` through this
  package. With both packages in one process they share one registry of linking functions,
  so setups and build arrays of either run on the engines here.
- The core install uses the native kernel on supported Linux and macOS systems. If the kernel
  cannot be built, including on Windows, the core runs on NumPy. Install `difo[jax]` for JAX
  transforms, GPU execution, and the JAX engine. The core exposes `simulate_batch`, `vjp`
  and `value_and_grad` with NumPy loss functions. See [the NumPy API](docs/host.md).

### Behaviour change: the model is Finesse 3's, and results differ from differometor's

- Every build is the model that agrees with Finesse 3 entry by entry (matrix entries to 7e-13
  on the 34 setups of `scripts/finesse_suite.py`). It corrects four departures of differometor
  0.0.5: the lower signal sideband evaluated at +f, the reflection used in the
  displacement-to-field coupling, the back surface of a tilted beamsplitter between two
  refractive indices, and the missing vacuum at open ports of directional beamsplitters and
  `nothing` components.
- **What moves, compared with differometor 0.0.5 and with earlier versions of this package:**
  strain transfer functions and quantum noise of the stock setups by less than 1e-9 (aLIGO
  2e-10, Voyager 1e-9, UIFO objective about 1e-10); laser-amplitude couplings by 3e-4 (aLIGO
  dark port at 5 kHz) to 8e-2 (Voyager through the homodyne readout); the quantum noise of a
  setup with an open port of a `directional_beamsplitter` or a `nothing` by the missing
  vacuum (Voyager without its squeezer: 25x). Details and the full table:
  [docs/accuracy.md](docs/accuracy.md).
- There is no option for the model. To compare with differometor's own model, run the
  differometor package itself.
- An optimized signal frequency (`("f", "frequency")` among the optimization pairs, as in the
  pair lists of `setups.voyager()` and `setups.aligo()`) is supported.
- `make_uifo_problem(...)` constructs a dfbench problem with this package's builder and host
  engine by default (`fast_build=True`): 0.44 s instead of 8.2 s. Its Voyager target
  sensitivities are closer to the exact solution than dfbench's own (2.6e-12 against 3.6e-11).
  `fast_build=False` is dfbench's own construction, bit for bit.
- Cost of the model: one more function evaluation per surface and per displacement coupling
  at every frequency (+1 … 4 % in the JAX and NumPy engines). In the native kernel two changes
  more than pay for it: the kernel evaluates and differentiates the sweep-independent
  instructions of a swept entry once per design instead of once per frequency (outputs bit for
  bit the same, gradients to 4e-15), and a concrete `simulate` call passes a real parameter
  row to the host engines when the parameters are real. A concrete call on the kernel is 11 %
  faster than before (Voyager 1.94 → 1.73 ms, aLIGO 1.19 → 1.06 ms, UIFO size 3 13.5 → 11.9 ms
  at 100 frequencies), the kernel's reverse pass 7 … 10 %. [Cost](docs/accuracy.md#cost)

### Earlier in this release

- `import difo as df` provides differometor's top-level names; `simulate`,
  `run_simulation_step`, `run` and `run_setups` use the fast engine.
- `patch_differometor()` / `unpatch_differometor()` route differometor's own functions through
  the fast engine, also as a context manager.
- `initial_parameters(arrays)` gives the optimized-parameter vector of the built setup.
- `fast_simulate` accepts every sweep shape differometor builds. Parity on differometor's
  Voyager and aLIGO setups (three modulation modes, frequency and carrier sweeps, gradients)
  is in `tests/test_dropin.py`; `allow_unverified` is ignored there.
- Dependencies: `jax>=0.9.0.1` (tested on jax 0.9.0.1 and 0.12.0.1) and numpy. The dfbench
  extra still pins dfbench 0.3.3.
- Code formatted with ruff; CI and a trusted-publishing workflow.
- Opt in to the CPU cold-start profile with `configure(profile="cold")` or
  `DIFO_PROFILE=cold`. A single-core UIFO 3×3 first run fell from 18.83 s
  to 3.49 s. Warm evaluation rose from 70 ms to 281 ms.
  [Benchmark and configuration](docs/cold-start.md)

- `difo.finesse_reference`: translate a `Setup` into a `finesse.Model`, solve it
  with Finesse and compare fields, transfer functions, quantum noise and the system matrices
  themselves. `scripts/finesse_suite.py` runs 34 cases; Finesse is not a dependency.
- A `simulate` call with concrete inputs (no `jit`, `grad` or `vmap` around it) is solved on
  the host in NumPy, without tracing or compiling: Voyager with 100 frequencies takes 4.5 ms
  per call instead of 373 ms, and 0.05 s from process start instead of 6.1 s.
  `configure(eager="jax")` restores the eager JAX engine. [Host route](docs/host.md)
- `import difo` no longer imports JAX or Plotly. JAX loads on the first use of a JAX path. Without JAX in
  the process the results are NumPy arrays.
- `difo.host`: `simulate` and `simulate_with_pullback`, the JAX-free API of the
  host engine.
- `run_build_step` runs the builder in NumPy in every profile (0.4 s to 0.01 s per
  build); `configure(build="jax")` restores the eager JAX build.
- `configure(device="gpu" | "cpu" | "auto")` and `DIFO_DEVICE`. [Device](docs/gpu.md)
- `scripts/bench_matrix.py`: setup × workload timings through the public API.

## 0.1.0 (2026-10-17, not published)

The engine used for the Learn2Design 2026 post-competition runs: dfbench UIFO integration,
verified-configuration registry, GraviTune grids, health screen, footprint options.
