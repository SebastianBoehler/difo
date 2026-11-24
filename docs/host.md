# Host route, lazy import and the JAX-free API

Three things make the first result cheap for every user of the package, without changing
how `jit`, `grad` and `vmap` work.

## Concrete CPU calls can run on the host

`differometor.simulate` is a JAX function. Called without `jit`, JAX executes it one
primitive at a time and compiles a small program for each new operation and shape. For the
drop-in engine that meant seconds for the first call and hundreds of milliseconds for every
later one.

`difo.simulate` (and `run`, `run_simulation_step`, `run_setups`, which call it)
checks its inputs. The default profile solves eligible concrete CPU calls with the
native kernel. The host engine (`_fused.Context`) runs a dense refined carrier
solve, the static-pattern sparse LU for the signal rows, and the quantum-noise solves.
Nothing is traced and nothing is compiled. The first call builds the plans of the setup; later
calls with the same build arrays reuse them.

```python
import difo as df

S, pairs = df.setups.voyager()
carrier, signal, noise, *ports = df.run(S, [("f", "frequency")], frequencies)   # no compile
```

Under `jit`, `grad`, or `vmap`, JAX invokes the fused CPU kernel through callbacks.

The host route applies when

* every input is concrete,
* the engine options are the defaults (`set_simulate_options` was not used to select
  `kind="dense"` or other refinement counts),
* the kernel supports the setup, and
* the selected device is a CPU.

With no native kernel, the default profile uses the JAX engine. Choose
`configure(eager="host")` to allow the NumPy host engine for supported concrete
calls, or `configure(eager="jax")` to route concrete calls through JAX.

The host route only accelerates. If the host engine cannot plan a setup (a component
function outside what its backends evaluate) or cannot solve a system (an exactly singular
matrix raises on the host, where JAX returns inf or nan), the call warns and runs the JAX
engine. A planning failure is remembered for that setup.

The C++ kernel also covers carrier sweeps. It runs 2–3 times faster per call than the
NumPy kernel on the measured frequency sweeps.

Outputs agree with the JAX engine to round-off: at most 4e-12 relative on Voyager and aLIGO
in all three modulation modes, and at most 3e-12 on the three setups of two dfbench UIFO
topologies (1491006541 and the weakly conditioned 2140138500) at a random and a
half-saturated design. `tests/test_host.py` checks 1e-9 for outputs and 1e-8 for pullbacks.

## The package imports without JAX

`pip install difo` installs NumPy and the native kernel. Install `difo[jax]` for JAX
transforms or the JAX engine. The package loads JAX on demand, for example when a cold profile
or `enable_startup_caches` needs it.

What stays the same:

* `jax_enable_x64` is on. If JAX is already imported the package sets it at import, as
  before. Otherwise it sets `JAX_ENABLE_X64=true` in the environment, which JAX reads when it
  is imported by anyone, and sets the flag again when it loads JAX itself.
* `DIFO_PROFILE=cold` (or `cold-host`, `cold-fused`) still imports JAX at package
  import and applies the XLA flags before the backend initializes.
* Results are JAX arrays whenever JAX is in the process. Only a process that has never
  imported JAX gets NumPy arrays from `run_build_step`, `simulate` and `run`.

The setups, the component functions, the builder and the utilities (`setups`, `components`,
`build`, `utils`) are written against `jax.numpy`. They import it from `_arraylib.py`, which
resolves it to NumPy until JAX is in the process and to the real `jax.numpy` from then on, so
a setup can be described, built and solved without JAX. A linking function taken before JAX
was imported (`jnp.sqrt` stored in a `Setup`) follows JAX once it is there.

## NumPy build by default

`run_build_step` runs the builder with NumPy in place of `jax.numpy` in every
profile (it was the cold profile's behaviour). Eager JAX compiled about 60 one-operation
programs per build: 0.4 s against 5–15 ms. The build arrays are equal up to one ulp in a few
matrix entries that `simulate` recomputes anyway (see [cold-start.md](cold-start.md)).
`configure(build="jax")` or `DIFO_BUILD=jax` restores the eager JAX build.

## JAX-free API

`difo.host` exposes the host engine directly, for scripts and services that
never need JAX:

```python
import numpy as np
import difo as df

S, pairs = df.setups.aligo()
arrays, ports, *_ = df.run_build_step(S, [("f", "frequency")], np.logspace(1, 3.7, 100)[None], pairs)
x = df.initial_parameters(arrays).real
arrays.pop("optimized_parameters")

carrier, signal, noise = df.host.simulate(x, arrays)

# value and gradient of mean(log(noise)) without JAX
(carrier, signal, noise), pullback = df.host.simulate_with_pullback(x, arrays)
gradient = pullback((np.zeros_like(carrier), np.zeros_like(signal), 1 / noise / noise.size))
```

`difo.value_and_grad(loss, x, arrays)` runs the forward simulation and calls a NumPy loss
function you supply. The loss takes the three optical outputs and returns the loss value
and its cotangents with respect to those outputs.

```python
def noise_loss(carrier, signal, noise):
    return np.log(noise).mean(axis=-1), (
        np.zeros_like(carrier),
        np.zeros_like(signal),
        1 / noise / noise.shape[-1],
    )

value, gradient = df.value_and_grad(noise_loss, x, arrays)

designs = np.stack([x, another_design])
carriers, signals, noises = df.simulate_batch(designs, arrays)
values, gradients = df.value_and_grad(noise_loss, designs, arrays)
```

This example uses one noise detector and a frequency sweep with more than one point.
`df.losses.mean_log_noise` handles multiple noise detectors and a single-point sweep.
For batched inputs, both functions preserve the leading design dimensions. The loss returns
one real value per design and cotangent arrays of the same shapes as the optical outputs.
Batched calls require the native kernel. For long sweeps the native adjoint can recompute
frequency rows on demand to limit memory.

`outputs, pullback = df.vjp(x, arrays)` also supports single and batched designs.
The pullback pairs complex cotangents with the output differential as
`real(sum(cotangent * delta))`. This is the same convention as `jax.vjp`.

### Optimize with SciPy

Install SciPy separately. Pass `jac=True` so the optimizer uses the adjoint gradient.

```python
from scipy.optimize import minimize

objective = df.losses.MeanLogSensitivity(np.asarray(ports).ravel())
result = minimize(
    lambda x: df.value_and_grad(objective, x, arrays),
    x,
    jac=True,
    method="L-BFGS-B",
    bounds=parameter_bounds,
)
```

Set `parameter_bounds` to one physical interval per optimized parameter.
`MeanLogSensitivity` accepts one detector port or two ports for balanced readout.
`df.losses.mean_power(port)` returns the mean optical power at a carrier port.
`df.power_detector` and `df.signal_detector` are differometor's functions and compute in
NumPy while JAX is not imported.

Linking functions (differometor ties a signal amplitude to the square root of a laser power)
are differentiated on the host with a first-order dual number. That covers arithmetic and
NumPy ufuncs, including `jnp.sqrt` and the other `jax.numpy` namesakes of NumPy ufuncs. A
linking function written with other JAX calls is evaluated and transposed by JAX, which is
imported at that point.

Limits: first-order reverse mode only, and one process-wide cache of the plans of the 16 most
recently used setups (`difo.clear_caches()` empties it). The plans are keyed by
the identity of the build arrays, so pass the same arrays to reuse them. The component
functions are swapped to NumPy while a build runs; other threads must not call differometor's
component functions during a build.

## Numbers

See [earlier benchmarks](benchmarks-history.md#first-call-and-eager-calls) (`scripts/bench_matrix.py`, fresh process per cell).
