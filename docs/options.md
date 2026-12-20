# Options

## Defaults

`difo.configure(...)` sets process-wide options for hardware and debugging. The settings
with environment variables can also be set before importing difo.

| option | default | other values |
|---|---|---|
| `configure(profile=...)`, `DIFO_PROFILE` | `"auto"` selects an engine for the workload | `"default"` uses the native kernel when JAX selects CPU. `"jax"` selects the JAX engine. See [cold-start.md](cold-start.md) for the cold profiles. |
| `configure(device=...)`, `DIFO_DEVICE` | `"auto"` uses the profile's device policy | `"gpu"`, `"metal"` or `"cpu"` selects a device explicitly |
| `configure(threads=...)`, `DIFO_NATIVE_THREADS` | `"auto"` uses the available physical cores and CPU allocation | Positive integer for native workers |
| `configure(chunk_size=...)` | `"auto"` sizes concrete batches using available memory | Positive integer maximum designs per chunk |
| `configure(eager=...)`, `DIFO_EAGER` | `"auto"` restores the default route. Plain `simulate` calls use the native kernel when eligible. | `"host"` also permits the NumPy host engine. `"jax"` runs plain `simulate` calls through JAX. |
| `configure(build=...)`, `DIFO_BUILD` | `"numpy"` runs the builder with NumPy | `"jax"` builds with eager JAX |
| `set_simulate_options(kind=...)` | `"root"` uses sparse LU with a dense pivoted root block | `"dense"` uses dense pivoted LU for frequency bands below 10 Hz ([bands.md](bands.md)) |
| `make_uifo_problem(fast_build=...)` | `True` constructs the dfbench `UIFOProblem` with difo's builder and host engine | `False` uses dfbench's own construction with the differometor package ([dfbench.md](dfbench.md)) |
| `enable_startup_caches()` | Off | On enables the persistent XLA compilation cache ([performance.md](performance.md)) |

The simulation needs 64-bit arithmetic. difo enables `jax_enable_x64` when it uses JAX.
All settings use the model documented in [accuracy.md](accuracy.md).

## Automatic device selection

Plain `simulate` calls use the native CPU kernel when available. Small concrete batches
also use that kernel. Larger batches can use JAX on a GPU. The crossover estimate uses
the design count, sweep length, signal matrix size, and number of optical entries. It
targets repeated calls. The first GPU call with a new model or chunk shape compiles a
device program. The 16-worker calibration favored the native kernel for forward sweeps
and batched `MeanLogSensitivity`. The A100 favored the GPU for larger mean-log-noise
gradients. The RTX 2080 Ti favored the GPU for a sufficiently long mean-log-noise gradient
on one design. A second A100 allocation had slower native runtimes and different crossovers.

`simulate_batch`, `vjp`, and `value_and_grad` accept NumPy inputs and return NumPy
outputs on either device. `mean_log_noise` can run with the solve and gradient in a single
GPU program. On the CPU, `MeanLogSensitivity` computes its gradient while the sweep's
factorization is still available. Other losses compute on the host and supply cotangents
to the selected engine. On the native kernel, a singular design can raise `RuntimeError`
for the entire batch.

GPU chunks are sized from the compiled XLA program's memory estimate and available VRAM.
CPU chunks use available RAM and Linux cgroup memory limits. The public arrays returned by
`simulate_batch` or `vjp` must still fit in host RAM. Chunking preserves design order,
output shapes, and results to floating-point precision.

The native worker limit respects affinity, cgroup CPU quota, `SLURM_CPUS_PER_TASK`, and
`OMP_NUM_THREADS`. On Apple Silicon it uses performance cores. An explicit `threads`
setting takes precedence over `DIFO_NATIVE_THREADS`. An explicit `chunk_size` takes
precedence over memory-based sizing. Set either to `"auto"` to restore the default.

```python
import difo

difo.info()
difo.configure(device="cpu", threads=4, chunk_size=128)
difo.configure(device="auto", threads="auto", chunk_size="auto")
```

`difo.info()` prints and returns the hardware, process settings, and last concrete solve.
It reports the worker limit. The native kernel can use fewer workers for a small solve.
The usable GPU count can be unknown until difo queries a GPU-capable JAX backend. CPU
calls can run with only the core install.

## Explicit GPU and JAX transforms

Install a compatible CUDA or ROCm build of JAX for GPU execution.
`difo.configure(device="gpu")` selects the first usable JAX GPU and warns if
the GPU backend is unavailable. On Apple Silicon with macOS 15 or newer,
select [`device="metal"`](metal-backend.md) to use the normal optical API.
Metal runs sparse solves directly. JAX transforms run on the CPU with callbacks
to Metal. The NumPy API can run without JAX.

User-written `jit`, `vmap`, and differentiation compositions keep JAX's placement and
compilation semantics. Use the concrete batch API for automatic memory sizing. See
[gpu.md](gpu.md) for device setup and GPU benchmarks.
