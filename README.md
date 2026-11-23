# differometor-fast

A fast, differentiable frequency-domain interferometer simulator: carrier fields, signal
sidebands and quantum noise of a setup, with gradients, under `jax.jit`, `jax.grad` and
`jax.vmap` or without JAX at all. It has the API of
[Differometor](https://github.com/artificial-scientist-lab/Differometor) (Artificial Scientist
Lab), whose setups, components and builder it includes, so `import differometor_fast as df`
replaces `import differometor as df`; it does not need the differometor package. An
integration for the UIFO problem of
[dfbench](https://github.com/artificial-scientist-lab/Differometor-Benchmark) is optional.

The model is [Finesse 3](https://finesse.ifosim.org)'s: matrix entries equal Finesse's to
7e-13 on the 34 setups of the reference suite ([Physics](#physics-checked-against-finesse-3)).
The engines solve its carrier, signal and quantum-noise systems with a sparse schedule and
iterative refinement. On an H100 the default engine evaluates
`value_and_grad` of the dfbench UIFO objective at **13–21× the throughput** of differometor
0.0.5, with **~37× less temporary memory**. On differometor's own Voyager and aLIGO setups a
jitted `value_and_grad` with 100 frequencies on CPU is 5–12× faster. It also matches a refined reference *more closely*
than differometor does (see [Accuracy](#accuracy-a-finding-about-differometor-itself)).

## Install

```bash
pip install differometor-fast              # numpy and jax >=0.9.0.1
pip install "differometor-fast[dfbench]"   # + dfbench==0.3.3 (and differometor) for the Objective integration
```

`visualize_setup` needs Plotly (`pip install plotly`).

Until the first PyPI release, install from the repository:
`pip install "differometor-fast @ git+https://github.com/SebastianBoehler/differometor-fast"`.
For a GPU, install the CUDA build of jax that matches your system (e.g.
`pip install "jax[cuda12]"`). The package enables `jax_enable_x64`. Importing
it does not import JAX; JAX loads when a JAX path is first used ([docs/host.md](docs/host.md)).

## Quick start

```python
import numpy as np
import differometor_fast as df

S, pairs = df.setups.voyager()          # or build your own: S = df.Setup(); S.add("laser", "l0", power=1); ...
frequencies = np.geomspace(5, 5000, 100)
carrier, signal, noise, *ports = df.run(S, [("f", "frequency")], frequencies)
```

`df.setups` (`Setup`, `voyager`, `aligo`, `uifo`), `df.components`, `df.build` and `df.utils`
describe and build an interferometer; `run_build_step` turns a setup into arrays, and
`simulate`, `run_simulation_step`, `run` and `run_setups` solve them. Names, inputs, outputs and
shapes are differometor's ([Migrating from differometor](#migrating-from-differometor)).

A call outside `jit`, `grad` and `vmap`, like the `df.run` above, is solved on the host in
NumPy: nothing is traced or compiled. On an M4 Max, process start to the first result of
`simulate` on Voyager with 100 frequencies takes **0.05 s** (differometor 4.5 s, this package
before the host route 6.1 s), and each later call **4.5 ms** (261 ms and 373 ms). See
[First call and eager calls](#first-call-and-eager-calls).

For optimisation, close over the build arrays and pass only the optimized parameters through
`jit`, `grad` or `vmap` (the engine builds its sparse plans from the concrete index arrays):

```python
arrays, *_ = df.run_build_step(S, [("f", "frequency")], frequencies, pairs)
x0 = df.initial_parameters(arrays)       # the build leaves optimized_parameters=None here
arrays.pop("optimized_parameters")

@jax.jit
@jax.value_and_grad
def loss(x):
    carrier, signal, noise = df.simulate(x, **arrays)
    return jnp.sum(jnp.log(noise / jnp.abs(signal[0])))
```

A call whose index arrays are traced (`jax.jit(df.simulate)(**arrays)`) still works: it falls
back to the dense solver and warns. `df.set_simulate_options(kind="dense")` selects the dense
fallback engine; `df.fast_simulate(kind=..., carrier_refine=..., core_refine=..., **arrays)`
takes the options per call.

### Without JAX

```python
import numpy as np
import differometor_fast as df

S, pairs = df.setups.aligo()
arrays, ports, *_ = df.run_build_step(S, [("f", "frequency")], np.logspace(1, 3.7, 100)[None], pairs)
x = df.initial_parameters(arrays).real
arrays.pop("optimized_parameters")
(carrier, signal, noise), pullback = df.host.simulate_with_pullback(x, arrays)
gradient = pullback((np.zeros_like(carrier), np.zeros_like(signal), 1 / noise / noise.size))
```

`df.host.simulate` and `df.host.simulate_with_pullback` are the host engine's NumPy API.
`pullback` equals `jax.vjp(simulate, x)[1]`. A process that uses only these, `run_build_step`
and concrete `simulate` calls never imports JAX: import, build, first value and gradient take
about 70 ms. Details and limits: [docs/host.md](docs/host.md).

### Device

`df.configure(device="gpu")` (or `DIFFEROMETOR_FAST_DEVICE=gpu`) makes the first GPU JAX's
default device and keeps every `simulate` call in JAX, including concrete ones. Without a GPU
backend it warns and continues on the CPU. See [docs/gpu.md](docs/gpu.md).

### CPU cold-start profile

```python
import differometor_fast as df

df.configure(profile="cold")  # before the first JAX device query or computation
```

You can also set `DIFFEROMETOR_FAST_PROFILE=cold` before importing the package. The cold
profile moves sparse LU levels to NumPy callbacks and reduces XLA compilation work. In the
official single-core START Hack UIFO benchmark, first evaluation fell from **18.83 s to 3.49 s**.
Warm evaluation rose from **70 ms to 281 ms**. See [docs/cold-start.md](docs/cold-start.md).

The experimental `cold-fused` profile runs the whole simulation and its reverse pass as two
NumPy host callbacks, so JAX compiles almost nothing. In the official single-CPU START Hack
benchmarks (Docker on an M4 Max), first evaluation took **0.34 s on aLIGO** (differometor 13.9 s)
and **0.45 s on the UIFO grid** (differometor 42.1 s); warm evaluation took 5.0 ms and 37.5 ms.
First-order reverse mode only, one carrier row.

## Defaults

Every default is the fastest and most accurate choice the package has. The options are for
debugging and for hardware; none of them changes the model.

| option | default | what the default does | alternatives |
|---|---|---|---|
| `configure(profile=...)`, `DIFFEROMETOR_FAST_PROFILE` | `"default"` | the engine for calls under `jit` / `grad` / `vmap` | `"cold"`, `"cold-host"`, `"cold-fused"`: less compilation, for short runs ([docs/cold-start.md](docs/cold-start.md)) |
| `configure(eager=...)`, `DIFFEROMETOR_FAST_EAGER` | `"host"` | a `simulate` call with concrete inputs is solved on the host (native kernel or NumPy): nothing is traced or compiled | `"jax"`: the JAX engine, eagerly |
| `configure(device=...)`, `DIFFEROMETOR_FAST_DEVICE` | `"auto"` | JAX's default device; concrete calls on the host | `"cpu"`, `"gpu"` (every call in JAX on the first GPU, [docs/gpu.md](docs/gpu.md)) |
| `configure(build=...)`, `DIFFEROMETOR_FAST_BUILD` | `"numpy"` | `run_build_step` computes in NumPy (5 ms instead of 0.4 s) | `"jax"`: eager JAX |
| `make_uifo_problem(fast_build=...)` | `True` | a dfbench `UIFOProblem` is constructed with this package's builder and host engine (0.4 s instead of 8 s) | `False`: dfbench's own construction with the differometor package |
| `set_simulate_options(kind=...)` | `"root"` | sparse LU with a dense pivoted root block | `"dense"`: dense pivoted LU, for the bands below 10 Hz ([docs/bands.md](docs/bands.md)) |
| `enable_startup_caches()` | off | nothing is written to disk | on: persistent XLA compilation cache ([docs/performance.md](docs/performance.md)) |

The model has no option: every build is Finesse 3's model
([Physics](#physics-checked-against-finesse-3)).

## Migrating from differometor

Change the import; the names and signatures are the same.

| differometor | differometor-fast |
|---|---|
| `import differometor as df` | `import differometor_fast as df` |
| `from differometor.setups import Setup, voyager, aligo, uifo` | `from differometor_fast.setups import ...` |
| `from differometor.simulate import run, run_build_step, simulate` | `from differometor_fast.simulate import ...` |
| `from differometor.components import power_detector, signal_detector` | `from differometor_fast.components import ...` |
| `from differometor.utils import sigmoid_bounding, calculate_sensitivities` | `from differometor_fast.utils import ...` |
| `from differometor.build import build, LINKING_FUNCTIONS` | `from differometor_fast.build import ...` |

What changes:

* **Results.** The model is Finesse 3's, which differs from differometor 0.0.5's in four places
  ([Physics](#physics-checked-against-finesse-3)): strain transfer functions and quantum noise
  of the stock setups move by less than 1e-9, laser-noise couplings by up to 8 %, and a setup
  with an open port of a directional beamsplitter or a `nothing` gains its vacuum noise. The
  solves are refined, so results are also closer to the exact solution of the model
  ([Accuracy](#accuracy-a-finding-about-differometor-itself)).
* **Array types.** In a process that has not imported JAX, the build and concrete `simulate`
  calls return NumPy arrays; once JAX is imported they return JAX arrays.
* **`jit`.** Close over the build arrays and pass only `optimized_parameters` through `jit`
  (see above); `run_simulation_step(arrays, jit_simulation=True)` does that for you.

Code that must keep importing the differometor package (a library you do not control) can be
routed through this one; this is the only feature that needs differometor installed:

```python
import differometor_fast as dff
dff.patch_differometor()                # differometor.simulate / run / run_build_step / run_simulation_step
with dff.patch_differometor():          # or only inside a block
    differometor.run(S, [("f", "frequency")], frequencies)
dff.unpatch_differometor()
```

Names bound before patching (`from differometor import simulate`) keep the original. Setups
made by either package build in both.

## Scope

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
    loses accuracy at deep, strongly resonant designs there; see [docs/bands.md](https://github.com/SebastianBoehler/differometor-fast/blob/main/docs/bands.md).

  The registry is `differometor_fast.VERIFIED_CONFIGS`. Any other UIFO configuration raises
  `NotImplementedError` unless you pass `allow_unverified=True`. If you do, run the parity
  scripts on your setup first.

## dfbench integration

```python
import differometor_fast as dff

# A genuine dfbench Objective with the fast core
obj = dff.make_fast_objective(topology_seed=1491006541, max_time=3600, verbose=0)
loss, grad = obj.value_and_grad(z)

# Patch an existing UIFOProblem in place (before building the Objective)
from dfbench.problems.uifo.uifo_problem import UIFOProblem
problem = dff.patch_uifo_problem(UIFOProblem(size=3, topology_seed=42))          # kind="root"
problem = dff.patch_uifo_problem(UIFOProblem(size=3, topology_seed=42), "auto")  # health screen

# Another frequency grid (dfbench fixes 20-5000 Hz; GridUIFOProblem swaps the grid)
dff.grids.grid_ids()                                   # "dfbench:broadband", "gravitune:4_8", ...
obj = dff.make_fast_objective(42, problem_kwargs={"frequency_grid": "gravitune:post_merger"})
problem = dff.patch_uifo_problem(dff.make_uifo_problem("gravitune:4_8", topology_seed=42), "dense")
```

`make_uifo_problem(grid, ...)` returns the plain `UIFOProblem` for the default grid and
otherwise a `GridUIFOProblem`: a dfbench `UIFOProblem` subclass whose grid is set before
the Voyager targets and build arrays are computed. It registers with dfbench, so its
`to_spec()` round-trips through `build_problem_from_spec`. No dfbench code is patched. The one
exception is opt-in: `reference_cache` / `enable_startup_caches`
replace `dfbench.problems.uifo.uifo_problem.run_setups` with a memo while a problem is
being constructed, and restore it afterwards. The 26 GraviTune grids (`float32(logspace(lo, hi, 50))`, as stored in
the dataset) and their provenance are in `src/differometor_fast/data/gravitune_grids.json`.

`patch_uifo_problem` sets the instance attribute `problem._eval_core` (same signature and
return tuple as `UIFOProblem._eval_core`) and calls dfbench's own
`problem._build_objective_function()`. Everything above the core is unmodified dfbench code:
space mapping, logging, budget clock, warmups, `vmap_*`, aux histories, `set_penalty_fn`.

Engines:

| `kind` | what | when |
|---|---|---|
| `"root"` (default) | static-pattern sparse LU of the Schur system with a dense, partially pivoted root block | always, unless the health screen flags the topology |
| `"dense"` | dense partially pivoted LU of the Schur system | the fallback; slower (CPU batch 8: 4.0 s vs 0.33 s) |
| `"auto"` | runs `differometor_fast.health.screen` (≈3 min on CPU) and picks `"dense"` if it fails | when you want the build-time check |

Both engines run 3 refinement steps on the carrier solve (`carrier_refine=3`) and 2 on
every Schur-core solve (`core_refine=2`). That includes the transposed solves of implicit
differentiation.

### Experimental round-3 engines

`engine="r3-..."` selects opt-in speed variants (wider dense root, scanned levels,
explicit inverse, and others). They pass the same parity tests on CPU but have not been
measured on a GPU yet, so v1 stays the default. See [docs/round3.md](https://github.com/SebastianBoehler/differometor-fast/blob/main/docs/round3.md) for the
variants, the CPU evidence and the H100 benchmark command (`scripts/bench_round3.py`).

## Method

Same model, different schedule. Per setup and evaluation:

1. **Grouped component evaluation.** differometor evaluates
   `vmap(lambda i, x: lax.switch(i, FUNCTIONS, x))` with a *batched* function index. That
   lowers to all 19 component branches for every matrix entry and every frequency, plus a
   select. Here the function indices are build-time constants, so each component function
   runs only on its own entries. Entries that do not read a swept parameter are evaluated
   once, not 50 times. For topology 1491006541 this is 24,823 evaluations instead of
   632,700.
2. **Sparse [A | b].** The signal matrix is held as static entries plus ~1.8k dynamic
   entries per frequency. Carrier scaling and sideband conjugation are applied per entry,
   so no dense `(50, 765, 766)` matrix is rebuilt.
3. **Exact unit-pivot elimination.** Every interferometer row has a static unit diagonal.
   A maximal set E of mutually uncoupled rows (all source rows and many propagation rows)
   has `A_EE = I`. It is eliminated without any division:
   `S = A_KK − A_KE A_EK`, `x_E = b_E − A_EK x_K`. The adjoint is handled the same way. The
   system shrinks from 765 to 396 unknowns (space modulation) and from 696 to 387
   (amplitude/frequency).
4. **Static-pattern sparse LU with a dense root.** A minimum-degree order and the exact
   symbolic fill are computed once per topology. The numeric phase is level-scheduled:
   one gather-only pass per level, with no custom calls and no data-dependent control flow.
   The trailing block that fill makes completely dense gets a partially pivoted dense LU.
   On GPU each level is one elementwise pass over all slots; on CPU it is a compact gather.
5. **One factorisation, three solves.** The same factors serve the adjoint
   detector-weight solve (`S^H`), the signal solve and the noise-covariance solve. The
   covariance solve is stacked with the signal right-hand side. The amplitude- and
   frequency-modulation setups share one factorisation when a build-time guard finds
   identical structure and bitwise-identical S. Otherwise each is factorised separately.
6. **Sparse implicit differentiation.** Each core solve is a `lax.custom_linear_solve`
   with the sparse matvec of S, so reverse mode produces cotangents only at the dynamic
   entries. It never forms dense N×N outer products per frequency.
7. **Float64 views for all complex indexing.** XLA:GPU serialises scatters of elements
   wider than 64 bits. Every complex gather and scatter (including autodiff transposes) is
   done on a `(re, im)` float64 view.
8. **Iterative refinement.** The carrier solve gets 3 float64 refinement steps against
   its LU, and every Schur-core solve gets 2 (with the sparse matvec). Both are wrapped so
   that the gradient also goes through refined solves.

The only fallback is the dense LU. `health.screen` measures the static-pivot backward error
(gate 1e-12) and the pivot growth (gate 1e8) at random, saturated and caller-supplied
points. A failing topology gets `kind="dense"`. Of 35 screened topologies, one was
flagged (2140138500, growth 6.9e9). Because refinement is applied at every evaluated point,
even that topology stays at reference accuracy without the fallback.

## Exactness

The yardstick is the **refined reference**: differometor's own pipeline with 3 float64
iterative-refinement steps on every dense solve. Metrics are relative: |Δloss|/|loss| and
‖Δgrad‖/‖grad‖ (gradient in bounded x). Points: `random` = z ~ N(0, 2²) in dfbench's
sigmoid space; `saturated` = half of the coordinates at |z| ∈ [15, 27] (near bounds and
near resonances). All numbers come from CPU runs (Apple M4 Max).

Default engine vs refined reference (35 topologies, 76 points):

| points | loss max | grad max | feasibility |
|---|---:|---:|---|
| random | ≤ 2.3e-16 | ≤ 2.2e-14 | identical |
| saturated | ≤ 5e-15 | ≤ 4.5e-11 | identical |

Earlier validation of the same schedule without core refinement covered 75 topologies and
196 points. Every random and saturated point matched to ≤ 2.3e-13 (loss) and ≤ 1.1e-11
(grad). At the deepest real optimised designs the agreement is limited by the conditioning
of the problem rather than by the solver: a 1-ulp change of the *inputs* moves the loss by
up to 2.3e-6 relative. There the default engine stays within 10× that conditioning floor,
and with core refinement it agrees with a double-double truth to the same level as the
refined reference (~1e-11 loss, ~1e-8 grad). Feasibility never flipped in any
comparison (fast vs refined, fast vs differometor, and every truth check).

On GPU, a parity run of the full protocol (`scripts/gpu_parity.py` on an A100, 6 shards:
55 topologies plus 209 real deep designs, per-point and batched default engine, dense
fallback) completed 371 checks with 0 failures. The dense fallback was within 6e-9 of the
refined reference in loss.

**Objective swap.** A dfbench `Objective` from `make_fast_objective` and an original one
were driven through the same mixed call sequence. That sequence covered `set_space_mode`,
warmups, `vmap_value_and_grad_aux`, `vmap_value_aux`, `value`, `value_and_grad`, `grad`,
`vmap_value`, `value_and_grad_aux` and `__call__`. The two gave identical eval counts, log
counts, eval types, improvement counts, best indices, feasibility, params, penalties,
violations and powers. Losses agreed to 1.5e-10 and gradients to 7.8e-9; both gaps are
differometor's own error. An unmodified optimizer package also ran on the fast Objective for
300 s. Its logged batches, replayed through differometor, showed 0 feasibility mismatches.

## Physics: checked against Finesse 3

The components follow [Finesse](https://finesse.ifosim.org), and every build is compared with
Finesse 3.0.2 entry by entry (`differometor_fast.finesse_reference`, 34 setups in
`scripts/finesse_suite.py`: Fabry-Perot, Michelson, recycled Michelson, aLIGO, Voyager, random
UIFO topologies and probe setups, each with a strain, a laser-amplitude and a laser-frequency
signal): **matrix entries equal Finesse's to 7e-13** (2e-10 on Voyager, where Finesse's own
float64 carrier limits the comparison), no entry exists on one side only, and outputs agree to
1e-9 … 1e-15.

differometor 0.0.5, from which the setups, components and builder come, departs from Finesse
in four places, which this package corrects (`differometor_fast.physics`):

| differometor 0.0.5 | effect on its results |
|---|---|
| lower signal sideband evaluated at +f | laser-amplitude coupling: aLIGO 3e-4 at 5 kHz, Voyager through the homodyne readout 8 % |
| displacement-to-field coupling uses the sideband's reflection | ≤ 3e-7 once the first is fixed |
| back surface of a tilted beamsplitter between two refractive indices | 3-5 % in powers and noise (no stock setup has one) |
| no vacuum at open ports of directional beamsplitters and `nothing` | Voyager without its squeezer: quantum noise 25× too small |

[Method, the full table and the catalog](docs/accuracy.md).

## Accuracy: a finding about differometor itself

**Plain differometor is not the yardstick at hard points.** At saturated or near-resonant
points it loses up to **1.5e-3 relative loss and 6.9e-2 (7 %) relative gradient** against
the refined reference (topology 1428616627, point `edge0`). It loses up to 7.5e-6 loss and
2.1e-4 gradient at real deep designs. The cause is the carrier solve. At those points the
loss depends on dark-port carrier amplitudes about **1e-18 of the largest one**. After a
plain LU solve their componentwise error is O(1) (146 % at that point), even though cond(A)
is only about 90 and the normwise error is 1e-16.

A **double-double truth check** settles which side is right. `scripts/truth.py` redoes
every dense solve by iterative refinement with Ogita–Rump–Oishi Dot2 residuals and
differentiates through an adjoint solve done the same way. It reproduces
`jnp.linalg.solve` gradients to 1.6e-15 and an exact rational Hilbert solve (cond 1.6e13) to
1.8e-21. At 1428616627 `edge0` the truth agrees with the refined reference to 0.0. Three
refinement steps on the carrier, differentiated through `custom_linear_solve`, are enough
to fix the error. That is the `carrier_refine=3` default; it costs about 5 % on CPU.

Errors vs truth (loss / grad) at selected points:

| point | differometor | refined reference | differometor-fast |
|---|---|---|---|
| 1428616627 edge0 (saturated)¹ | 1.5e-3 / 6.9e-2 | 0 / 5.1e-18 | 0 / 1.9e-16 |
| deep design A | 7.3e-8 / 1.5e-4 | 1.7e-11 / 8.2e-8 | 9.8e-12 / 8.3e-8 |
| deep design B | 7.2e-7 / 2.3e-5 | 1.9e-11 / 2.3e-9 | 2.1e-11 / 1.6e-9 |
| deep design C | 5.7e-8 / 8.8e-6 | 7.3e-12 / 2.1e-7 | 7.2e-12 / 2.1e-7 |

¹ Reproduced with this package: `python scripts/truth.py 1428616627 edge0` (CPU, about 3 min).

## Benchmarks

dfbench UIFO objective, topology 1491006541 (187 parameters), `jit(vmap(value_and_grad))`
in dfbench's z space, measured with `scripts/bench.py`.

**NVIDIA H100**, designs per second:

| batch | differometor 0.0.5 | differometor-fast (default engine) | speed-up |
|---:|---:|---:|---:|
| 8 | 15.8 | 204 | ≈13× |
| 32 | out of memory (80 GB) | 334 | ≈21× vs differometor's best (15.8) |

XLA temporary memory at batch 1: **3.36 GB → 0.09 GB**.

**CPU (Apple M4 Max, 14 cores)**, seconds per call. The middle column is the root engine
*without* refinement; the default engine adds about 27 % on CPU (batch 8 value_and_grad:
0.326 s → 0.413 s).

| batch | mode | differometor | fast (no refinement) | speed-up |
|---:|---|---:|---:|---:|
| 1 | value | 0.903 | 0.017 | 54× |
| 1 | value_and_grad | 1.336 | 0.026 | 52× |
| 4 | value | 5.45 | 0.056 | 98× |
| 4 | value_and_grad | 12.6 | 0.095 | 133× |

With the default engine (`scripts/bench.py`, this package, batch 1, value_and_grad in z
space), differometor takes 1.38 s and 4.5 GB of temporary memory, and the default engine
takes 0.037 s and 0.17 GB, about 37× faster. On CPU the temporary memory at batch 4 drops
from 17.4 GB to 0.62 GB.

### First call and eager calls

`scripts/bench_matrix.py`: a fresh process per cell, public API only, 100 frequencies unless
noted, Apple M4 Max (14 cores), jax 0.9.0.1. Each cell is *process start to first result*
(import + build + first call), then the warm median with a new parameter vector per call
(eager call, `value_and_grad`), or the batched throughput at batch 8. "before" is the package
at `8b9f52d`.

| setup | workload | differometor 0.0.5 | before | default profile | cold-fused |
|---|---|---:|---:|---:|---:|
| voyager | eager | 4.46 s / 261 ms | 6.06 s / 373 ms | 0.05 s / 4.46 ms | 0.16 s / 4.54 ms |
| voyager | jit | 2.90 s / 51.8 ms | 2.54 s / 4.58 ms | 2.14 s / 4.61 ms | 0.22 s / 9.55 ms |
| voyager | vmap | 3.69 s / 19.8/s | 3.11 s / 268/s | 2.65 s / 256/s | 0.34 s / 70.6/s |
| voyager:frequency_modulation | eager | 4.52 s / 250 ms | 6.11 s / 380 ms | 0.05 s / 4.15 ms | 0.16 s / 4.38 ms |
| voyager:frequency_modulation | jit | 2.71 s / 44.2 ms | 2.50 s / 4.49 ms | 2.27 s / 4.41 ms | 0.22 s / 8.89 ms |
| voyager:frequency_modulation | vmap | 3.44 s / 23.6/s | 3.07 s / 280/s | 2.72 s / 280/s | 0.34 s / 76.7/s |
| aligo | eager | 4.65 s / 201 ms | 6.27 s / 339 ms | 0.04 s / 2.92 ms | 0.16 s / 3.01 ms |
| aligo | jit | 3.00 s / 13.2 ms | 2.37 s / 3.57 ms | 1.97 s / 3.6 ms | 0.22 s / 6.56 ms |
| aligo | vmap | 3.53 s / 55/s | 3.32 s / 328/s | 2.44 s / 341/s | 0.30 s / 108/s |
| aligo:amplitude_modulation | eager | 4.75 s / 202 ms | 6.03 s / 302 ms | 0.04 s / 2.78 ms | 0.15 s / 2.88 ms |
| aligo:amplitude_modulation | jit | 2.73 s / 12.9 ms | 2.13 s / 3.45 ms | 1.71 s / 3.41 ms | 0.23 s / 6.31 ms |
| aligo:amplitude_modulation | vmap | 3.48 s / 68.7/s | 2.69 s / 368/s | 2.09 s / 363/s | 0.31 s / 115/s |
| aligo@30 | eager | 4.76 s / 186 ms | 6.30 s / 331 ms | 0.04 s / 1.87 ms | 0.15 s / 1.92 ms |
| aligo@30 | jit | 2.72 s / 3.96 ms | 2.52 s / 1.22 ms | 2.06 s / 1.21 ms | 0.21 s / 3.99 ms |
| aligo@30 | vmap | 3.41 s / 210/s | 2.94 s / 989/s | 2.43 s / 1.05e+03/s | 0.28 s / 171/s |
| voyager-tuning | eager | 4.89 s / 271 ms | 6.61 s / 515 ms | 6.58 s / 439 ms | 1.18 s / 143 ms |
| voyager-tuning | jit | 3.26 s / 58.1 ms | 3.82 s / 13.6 ms | 3.30 s / 13.1 ms | 0.48 s / 51.4 ms |
| voyager-tuning | vmap | 4.76 s / 15.3/s | 4.51 s / 64.9/s | 5.12 s / 45.9/s | 1.53 s / 20.1/s |
| uifo:3:1491006541 | eager | 5.33 s / 1.96e+03 ms | 7.94 s / 755 ms | 0.10 s / 37.4 ms | 0.24 s / 29.1 ms |
| uifo:3:1491006541 | jit | 4.85 s / 1.95e+03 ms | 4.85 s / 21.8 ms | 4.19 s / 21.3 ms | 0.41 s / 63.9 ms |
| uifo:3:1491006541 | vmap | 57.73 s / 0.191/s | 5.65 s / 45.1/s | 6.06 s / 47.3/s | 1.04 s / 11/s |
| uifo:3:42 | eager | 6.64 s / 3.42e+03 ms | 9.08 s / 818 ms | 0.12 s / 45.1 ms | 0.46 s / 39.3 ms |
| uifo:3:42 | jit | 5.17 s / 2.12e+03 ms | 5.91 s / 43.9 ms | 4.11 s / 20 ms | 0.48 s / 66.7 ms |
| uifo:3:42 | vmap | 101.98 s / 0.0932/s | 5.27 s / 44/s | 5.00 s / 43/s | 1.20 s / 9.35/s |

`uifo:SIZE:SEED` is the quantum-noise setup of a dfbench UIFO topology; dfbench's problem
construction is not included in those cells. `voyager-tuning` is a carrier sweep, which the
NumPy host engine does not cover. The table was measured without the optional C++ kernel
(`scripts/build_native.py`). With it the host engine also covers carrier sweeps, and an
eager call on Voyager or aLIGO takes 1.3–1.9 ms. The `uifo:3:42` cells ran while other jobs
used the machine.

The eager rows are the host route. The jit and vmap rows of the default profile gain the
NumPy build (0.35–0.45 s per build) and nothing else: their time is JAX tracing and XLA
compilation of the default engine. `cold-fused` removes that (first `value_and_grad` in
0.2 s) and pays for it in warm throughput on a multi-core machine.

`make_uifo_problem(...)` constructs a dfbench `UIFOProblem` in 0.44 s instead of 8.2 s (this
package's builder, and its host engine for dfbench's Voyager reference).
`make_uifo_problem(..., fast_build=False)` is dfbench's own construction.

### Footprint and startup

Before the first evaluation, a CPU process used to spend ~43 s per topology. XLA compilation
was 8.5 s of that; the rest was building the dfbench problem (9.7 s), the share-core guard
(8.1 s) and tracing (13.5 s). The default now traces each sparse solve once (bitwise identical),
decides the share-core question by a static proof instead of evaluating (bitwise identical),
and an opt-in cache removes almost all of the rest on a repeated topology or band:

```python
dff.enable_startup_caches()   # persistent XLA cache + dfbench reference memo, ~/.cache/differometor_fast or $DFF_CACHE_DIR
```

| `value_and_grad`, batch 1, Apple M4 Max | startup | per call | XLA temp | peak RSS |
|---|---:|---:|---:|---:|
| before (round 3) | 42.8 s | 46–49 ms | 0.17 GB | 3.0–3.5 GB |
| perf-footprint default | 32.8 s | 39–41 ms | 0.17 GB | 3.0–3.3 GB |
| **default now** (2026-10-24) | **24–25 s** | **23 ms** | 0.16 GB | 2.4–2.5 GB |
| warm `enable_startup_caches` | **11.7 s** | 23 ms | 0.16 GB | 2.8 GB |

Since 2026-10-24 ([docs/profile-2026-10-24.md](https://github.com/SebastianBoehler/differometor-fast/blob/main/docs/profile-2026-10-24.md), the profile against
differometor and Finesse) the default core solves the carrier system once for all three setups
when a static proof shows they are the same, evaluates a component entry once per design unless
it actually reads a swept parameter, and on CPU updates the sparse factor and solves in place and
moves complex data natively (the (re, im) packing is kept for XLA:GPU, which needs it). CPU
calls are 1.7–4× faster than before (value_and_grad 39 → 23 ms at batch 1, 382 → 120 ms at batch
8); on an A100 value_and_grad at batch 1 drops from 15.3 to 11.3 ms and its cold start from 193 to
160 s. Results move by round-off (gradients ≤ 1e-14 relative); every change passed the parity
protocol on CPU and A100. The superseded code paths were removed; they are in the git history.

`joint_entries=True` (opt-in) evaluates the component functions of the three modulation setups
together (bitwise identical). On a GPU, `level_mode="scatter"` speeds up large batches (1.4–2.2×
from batch 8, 420 designs/s at batch 32 on one A100) but is ~10 % slower at batch 1, so it is the
caller's choice (dfbench's inner `jit` hides the batch size from the core). `dff.clear_caches()` frees in-process caches in long sweeps.
Details, the rejected ideas and the earlier GPU experiments are in
[docs/performance.md](https://github.com/SebastianBoehler/differometor-fast/blob/main/docs/performance.md).

## Tests

```bash
pip install -e ".[dev]"   # dfbench, pytest, ruff, build, twine
pytest                    # CPU, ~12 min: parity, drop-in, objective swap, health screen
pytest -m "not slow"      # unit tests, ~1 min
ruff check . && ruff format --check .
```

Without dfbench (`pip install -e ".[test]"`) the UIFO tests skip. The regression tests compare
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
  differometor package next to this one, the device option and `fast_build`.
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
  hash per footprint option, cold and warm cache ([docs/performance.md](https://github.com/SebastianBoehler/differometor-fast/blob/main/docs/performance.md)).
* `profile_core.py`, `profile_report.py`, `bench_lean.py`: phase-attributed profiles (kernel
  time per solver phase from `jax.profiler` traces), the report figures, and interleaved A/B
  timing of core options ([docs/profile-2026-10-24.md](https://github.com/SebastianBoehler/differometor-fast/blob/main/docs/profile-2026-10-24.md)).
* `truth.py`: the double-double truth check.
* `parity.py`, `bench.py` and `truth.py` take `--grid`; `band_report.py` summarises the
  per-band parity runs ([docs/bands.md](https://github.com/SebastianBoehler/differometor-fast/blob/main/docs/bands.md)).

## Limitations

* Verified scope only: see [Scope](#scope). Below ~10 Hz the static-pivot growth at
  deep designs exceeds what core refinement can correct, and the build-time health
  screen does not detect it. Those bands are verified for `kind="dense"` only.
* The host route (concrete `simulate` calls, `differometor_fast.host`) uses the same
  static-pivot sparse LU and shares the limit above. It covers one carrier row and
  first-order reverse mode; other calls run the JAX engine.
* In a process that never imports JAX, `run_build_step`, `simulate` and `run` return NumPy
  arrays. They return JAX arrays as soon as JAX is imported.
* The grid registry applies to the dfbench integration only; `simulate` accepts any setup and
  sweep the builder builds.
* Results differ from differometor's: the model is Finesse's, and the solves are refined
  ([Migrating from differometor](#migrating-from-differometor)). On GPU, scatter-add ordering
  can add run-to-run noise at ~1e-16.
* The carrier's reflection in a displacement-to-field coupling uses the incidence angle and
  the refractive index the setup is built with; if an optimizer moves them, that matrix entry
  is off by `2·tuning·f/f0` times the change of `n·cos(angle)` (below 6e-11).
* The fast engine needs concrete (non-traced) build arrays. `optimized_parameters` may be
  traced, batched and differentiated. `simulate` falls back to the dense solver for traced
  arrays; `fast_simulate` raises.
* `run_simulation_step(..., jit_simulation=True)` compiles once per built setup, because the
  arrays are closed over (differometor reuses one compilation across setups of equal shapes).
* The ampl/freq sharing guard compares structure and values at 3 random points; it is not
  a symbolic proof. If it fails, both setups are factorised separately, which is still exact.
* The health screen samples a topology; it cannot follow an optimizer everywhere. Core
  refinement covers that case at every evaluated point.

## Credits and license

differometor-fast is MIT-licensed (see `LICENSE`). Its setups, components, builder and
utilities are those of **Differometor** 0.0.5 (© 2025 Artificial Scientist Lab, MIT), included
with marked changes, and parts of the engine follow differometor's `simulate.py` closely; see
`NOTICE` for the attribution and the reproduced license. It integrates with **dfbench**
(© 2025 Artificial Scientist Lab, MIT). If you use this simulator, please cite Differometor
as its authors ask.
