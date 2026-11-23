# Host route, lazy import and the JAX-free API

Three things make the first result cheap for every user of the package, without changing
how `jit`, `grad` and `vmap` work.

## A concrete `simulate` call runs in NumPy

`differometor.simulate` is a JAX function. Called without `jit`, JAX executes it one
primitive at a time and compiles a small program for each new operation and shape. For the
drop-in engine that meant seconds for the first call and hundreds of milliseconds for every
later one.

`differometor_fast.simulate` (and `run`, `run_simulation_step`, `run_setups`, which call it)
now checks its inputs. When none of them is a JAX tracer the call is solved on the host by
the NumPy engine of the `cold-fused` profile (`_fused.Context`): a dense refined carrier
solve, the static-pattern sparse LU for the signal rows, and the quantum-noise solves.
Nothing is traced and nothing is compiled. The first call builds the plans of the setup; later
calls with the same build arrays reuse them.

```python
import differometor_fast as df
from differometor import setups

S, pairs = setups.voyager()
carrier, signal, noise, *ports = df.run(S, [("f", "frequency")], frequencies)   # no compile
```

Under `jit`, `grad` or `vmap` the parameter vector is a tracer and the call takes the JAX
engine exactly as before.

The host route applies when

* every input is concrete,
* the engine options are the defaults (`set_simulate_options` was not used to select
  `kind="dense"` or other refinement counts),
* the setup is one that `_fused.applicable` covers (one carrier row; a carrier sweep goes to the
  JAX engine), and
* no GPU was selected with `configure(device="gpu")`.

Anything else runs the JAX engine eagerly, as before. `configure(eager="jax")` or
`DIFFEROMETOR_FAST_EAGER=jax` switches the host route off.

The host route only accelerates. If the host engine cannot plan a setup (a component
function outside what its backends evaluate) or cannot solve a system (an exactly singular
matrix raises on the host, where JAX returns inf or nan), the call warns and runs the JAX
engine. A planning failure is remembered for that setup.

With the optional C++ kernel built (`python scripts/build_native.py`), `_fused.Context` uses
it: the host route then also covers carrier sweeps and is 2–3 times faster per call.

Outputs agree with the JAX engine to round-off: at most 4e-12 relative on Voyager and aLIGO
in all three modulation modes, and at most 3e-12 on the three setups of two dfbench UIFO
topologies (1491006541 and the weakly conditioned 2140138500) at a random and a
half-saturated design. `tests/test_host.py` checks 1e-9 for outputs and 1e-8 for pullbacks.

## The package imports without JAX

`import differometor_fast` used to import JAX (0.13–0.22 s), differometor's package
initializer and Plotly. It now imports NumPy and three differometor modules, about 30 ms in
total. JAX is imported when a JAX path is first used: a traced call, a cold profile, the
dfbench integration, `enable_startup_caches`, or `configure(device=...)`.

What stays the same:

* `jax_enable_x64` is on. If JAX is already imported the package sets it at import, as
  before. Otherwise it sets `JAX_ENABLE_X64=true` in the environment, which JAX reads when it
  is imported by anyone, and sets the flag again when it loads JAX itself.
* `DIFFEROMETOR_FAST_PROFILE=cold` (or `cold-host`, `cold-fused`) still imports JAX at package
  import and applies the XLA flags before the backend initializes.
* Results are JAX arrays whenever JAX is in the process. Only a process that has never
  imported JAX gets NumPy arrays from `run_build_step`, `simulate` and `run`.

`import differometor` imports JAX in its package initializer. To build setups without it, the
package registers `differometor` with a deferred initializer and loads
`differometor.components`, `differometor.setups` and `differometor.build` with `jax.numpy`
resolved to NumPy until JAX is there (`_upstream.py`). There is one copy of each module, under
its own name. The first access to a differometor attribute (`differometor.run`,
`from differometor import Setup`) runs the real initializer; from then on the three modules
use the real `jax.numpy`. If differometor or JAX was imported first, nothing is deferred.
`DIFFEROMETOR_FAST_LAZY=0` disables the deferral.

## NumPy build by default

`run_build_step` runs differometor's builder with NumPy in place of `jax.numpy` in every
profile (it was the cold profile's behaviour). Eager JAX compiled about 60 one-operation
programs per build: 0.4 s against 5–15 ms. The build arrays are equal up to one ulp in a few
matrix entries that `simulate` recomputes anyway (see [cold-start.md](cold-start.md)).
`configure(build="jax")` or `DIFFEROMETOR_FAST_BUILD=jax` restores the eager JAX build.

## JAX-free API

`differometor_fast.host` exposes the host engine directly, for scripts and services that
never need JAX:

```python
import numpy as np
import differometor_fast as df
from differometor import setups

S, pairs = setups.aligo()
arrays, ports, *_ = df.run_build_step(S, [("f", "frequency")], np.logspace(1, 3.7, 100)[None], pairs)
x = df.initial_parameters(arrays).real
arrays.pop("optimized_parameters")

carrier, signal, noise = df.host.simulate(x, arrays)

# value and gradient of mean(log(noise)) without JAX
(carrier, signal, noise), pullback = df.host.simulate_with_pullback(x, arrays)
gradient = pullback((np.zeros_like(carrier), np.zeros_like(signal), 1 / noise / noise.size))
```

`pullback` takes one cotangent per output and returns the cotangent of `x`, with JAX's
convention for complex values, so it equals `jax.vjp(simulate, x)[1](cotangents)[0]`.
`df.power_detector` and `df.signal_detector` are differometor's functions and compute in
NumPy while JAX is not imported.

Linking functions (differometor ties a signal amplitude to the square root of a laser power)
are differentiated on the host with a first-order dual number. That covers arithmetic and
NumPy ufuncs, including `jnp.sqrt` and the other `jax.numpy` namesakes of NumPy ufuncs. A
linking function written with other JAX calls is evaluated and transposed by JAX, which is
imported at that point.

Limits: first-order reverse mode only, and one process-wide cache of the plans of the 16 most
recently used setups (`differometor_fast.clear_caches()` empties it). The plans are keyed by
the identity of the build arrays, so pass the same arrays to reuse them. The component
functions are swapped to NumPy while a build runs; other threads must not call differometor's
component functions during a build.

## Numbers

See the table in the README (`scripts/bench_matrix.py`, fresh process per cell).
