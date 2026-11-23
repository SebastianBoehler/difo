# Options

## Defaults

The defaults are the fastest and most accurate configuration. `difo.configure(...)` changes
them for the process:

| option | default | other values |
|---|---|---|
| `profile` | `"default"`: the native kernel on a CPU when it is built and covers the setup, the JAX engine otherwise | `"jax"`: the JAX engine for every call. `"cold"`, `"cold-fused"`: shorter first compilation of JAX programs on a CPU ([cold-start.md](cold-start.md)) |
| `device` | `"auto"`: JAX's default device | `"gpu"`, `"cpu"` |
| `eager` | plain calls use the native kernel | `"host"`: also allow the NumPy host engine, which needs no compiler. `"jax"`: run plain calls through JAX |
| `build` | `"numpy"` | `"jax"`: build with eager JAX |

difo enables 64-bit JAX (`jax_enable_x64`), which the simulation needs.

The options can also be set from the environment before the package is imported; see
`difo.configure` for the names.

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
