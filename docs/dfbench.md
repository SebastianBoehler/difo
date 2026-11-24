# dfbench integration

difo provides the evaluation core for the UIFO problem of
[dfbench](https://github.com/artificial-scientist-lab/Differometor-Benchmark). Install it with
`pip install "difo[dfbench]"`.

```python
import numpy as np
import difo

# A genuine dfbench Objective with the fast core
obj = difo.make_fast_objective(topology_seed=1491006541, max_time=3600, verbose=0)
z = np.random.default_rng(0).normal(size=187)            # 187 parameters for this topology
obj.start_logging()                                      # dfbench starts its budget clock
loss, grad = obj.value_and_grad(z)

# Patch an existing UIFOProblem in place (before building the Objective)
from dfbench.problems.uifo.uifo_problem import UIFOProblem
problem = difo.patch_uifo_problem(UIFOProblem(size=3, topology_seed=42))          # kind="root"
problem = difo.patch_uifo_problem(UIFOProblem(size=3, topology_seed=42), "auto")  # health screen

# Another frequency grid (dfbench fixes 20-5000 Hz; GridUIFOProblem swaps the grid)
difo.grids.grid_ids()                                   # "dfbench:broadband", "gravitune:4_8", ...
obj = difo.make_fast_objective(42, frequency_grid="gravitune:post_merger")
problem = difo.patch_uifo_problem(difo.make_uifo_problem("gravitune:4_8", topology_seed=42), "dense")
```

`make_uifo_problem(grid, ...)` returns the plain `UIFOProblem` for the default grid and
otherwise a `GridUIFOProblem`: a dfbench `UIFOProblem` subclass whose grid is set before
the Voyager targets and build arrays are computed. It registers with dfbench, so its
`to_spec()` round-trips through `build_problem_from_spec`. While a problem is being constructed,
`dfbench.problems.uifo.uifo_problem.run_build_step` and `run_setups` are difo's (its builder,
its model, and its host engine for the Voyager reference: 0.4 s instead of 8 s), and they are
restored afterwards. `make_uifo_problem(..., fast_build=False)` is dfbench's own construction
with the differometor package, bit for bit; only there do `reference_cache` /
`enable_startup_caches` apply, which replace `run_setups` with a memo for the same span. The 26 GraviTune grids (`float32(logspace(lo, hi, 50))`, as stored in
the dataset) and their provenance are in `src/difo/data/gravitune_grids.json`.

`patch_uifo_problem` sets the instance attribute `problem._eval_core` (same signature and
return tuple as `UIFOProblem._eval_core`) and calls dfbench's own
`problem._build_objective_function()`. Everything above the core is unmodified dfbench code:
space mapping, logging, budget clock, warmups, `vmap_*`, aux histories, `set_penalty_fn`.

The engines (`kind="root"`, `"dense"`, `"auto"`) are described in [method.md](method.md).

## Verified configurations

* **`simulate` and `run`.** Checked against the dense solver with 3 float64 refinement steps
  per solve on the Voyager and aLIGO setups, in space-, amplitude- and frequency-modulation
  mode, for frequency sweeps of 1, 7, 50 (1–10 Hz) and 100 points and for carrier (tuning) sweeps:
  carrier, signal and noise within 1e-11, gradients within 1e-11 (`tests/test_dropin.py`). Tested
  with jax 0.9.0.1 and 0.12.0.1; the regression tests compare with differometor 0.0.5.
* **dfbench UIFO.** Verified on `UIFOProblem(size=3)` with `sensitivity_qamplfreq_noise`, 50
  frequencies, dfbench 0.3.3 and jax 0.9.0.1, on these grids:
  * dfbench's default broadband grid (20–5000 Hz): every engine;
  * 19 [GraviTune](https://github.com/artificial-scientist-lab/GraviTune-Dataset) bands
    whose lowest frequency is ≥ 20 Hz (broadband, supernova, post_merger,
    narrow_post_merger, continuous_2..10, 29_166 … 4126_5500): every engine;
  * 7 GraviTune bands reaching down to ≤ 10 Hz (cosmology, continuous_1, 4_8, 5_10, 5_29,
    5_1379, 6_1000): the dense fallback (`kind="dense"`) only. The default sparse engine
    loses accuracy at deep, strongly resonant designs there; see [docs/bands.md](bands.md).

  The registry is `difo.VERIFIED_CONFIGS`. Any other UIFO configuration raises
  `NotImplementedError` unless you pass `allow_unverified=True`. If you do, run the parity
  scripts on your setup first.
