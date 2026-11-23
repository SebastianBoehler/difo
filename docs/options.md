# Options

## Defaults

Every default is the fastest and most accurate choice difo has. The options are for hardware
and for debugging; none of them changes the model. `difo.configure(...)` sets the first four
for the process, and each can also come from the environment before the package is imported.

| option | default | other values |
|---|---|---|
| `configure(profile=...)`, `DIFO_PROFILE` | `"default"`: the native kernel on a CPU when it is built and covers the setup, the JAX engine otherwise | `"jax"`: the JAX engine for every call. `"cold"`, `"cold-host"`, `"cold-fused"`: shorter first compilation of JAX programs on a CPU ([cold-start.md](cold-start.md)) |
| `configure(device=...)`, `DIFO_DEVICE` | `"auto"`: JAX's default device | `"gpu"`, `"cpu"` |
| `configure(eager=...)`, `DIFO_EAGER` | plain calls (no `jit`, `grad` or `vmap` around them) use the native kernel, with nothing traced or compiled | `"host"`: also allow the NumPy host engine, which needs no compiler. `"jax"`: run plain calls through JAX |
| `configure(build=...)`, `DIFO_BUILD` | `"numpy"`: `run_build_step` computes in NumPy (milliseconds) | `"jax"`: build with eager JAX (0.4 s) |
| `set_simulate_options(kind=...)` | `"root"`: sparse LU with a dense pivoted root block | `"dense"`: dense pivoted LU, for frequency bands below 10 Hz ([bands.md](bands.md)) |
| `make_uifo_problem(fast_build=...)` | `True`: a dfbench `UIFOProblem` is constructed with difo's builder and host engine (0.4 s instead of 8 s) | `False`: dfbench's own construction with the differometor package ([dfbench.md](dfbench.md)) |
| `enable_startup_caches()` | off: nothing is written to disk | on: persistent XLA compilation cache ([performance.md](performance.md)) |

difo enables 64-bit JAX (`jax_enable_x64`), which the simulation needs.

The model has no option: every build is Finesse 3's model ([accuracy.md](accuracy.md)).

## GPU

```python
import difo

difo.configure(device="gpu")   # needs a CUDA build of JAX; falls back to the CPU with a warning
```

On a GPU every `simulate` call stays in JAX, and a `jit(vmap(value_and_grad))` batch is a
single device program. On an NVIDIA H100, the UIFO 3×3 design objective runs at 127, 315 and
405 designs per second at batch 1, 8 and 32, which is 15 to 26 times differometor 0.0.5. A
single design is usually faster on the CPU; the GPU pays off for batches. Apple GPUs are not
supported, because the engine needs float64. Details: [gpu.md](gpu.md).
