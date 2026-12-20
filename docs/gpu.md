# Device option

On Apple Silicon, use [`difo.configure(device="metal")`](metal-backend.md).
For a JAX GPU backend, use the following setting.

```python
import difo as df

df.configure(device="gpu")      # or DIFO_DEVICE=gpu
```

| value | effect |
|---|---|
| `"auto"` (default) | Plain calls and small concrete batches use the native kernel on the CPU ([host.md](host.md)); larger concrete batches can run on a GPU ([automatic device selection](options.md#automatic-device-selection)). Under your own `jit` or `vmap`, JAX's default device. |
| `"gpu"` | JAX's default device becomes the first GPU. Every `simulate` call stays in JAX: no host route, and no host callbacks from the cold profiles. |
| `"metal"` | Apple GPU for sparse optical solves with CPU refinement. Explicit selection requires a working Metal bridge. |
| `"cpu"` | JAX's default device becomes the CPU. |

`configure(device="gpu")` without a GPU backend warns once and continues as `"auto"` on the
CPU, so the same script runs on a laptop and on a GPU node. Select a cold profile before the
device, or in the same `configure` call: a device query initializes the JAX backend, after
which the XLA flags of the cold profiles can no longer be applied.

## What runs on the GPU

The JAX engine runs on the GPU. It solves the signal and noise systems with the
static-pattern sparse LU in its `elementwise` level form (`level_mode("gpu")`), moves complex
data through float64 views so that scatters stay parallel, and contains no host callback, so a
`jit(vmap(value_and_grad(...)))` batch is one device program. `scripts/bench_h100.py` measured
it at 127 / 315 / 405 designs per second at batch 1 / 8 / 32 on an H100 for the dfbench UIFO
objective, 15–26x differometor 0.0.5 ([h100-2026-10-25.md](h100-2026-10-25.md)).

The host route and the `cold-host` / `cold-fused` profiles are CPU paths: NumPy on the host.
On a GPU process they would move every call off the device, which is why `device="gpu"`
switches the host route off. The cold profiles already select the GPU level form when JAX's
default backend is a GPU.

`dfbench` objectives (`make_fast_objective`, `patch_uifo_problem`) do not go through
`simulate` and are unaffected by the option, apart from the default device.

## Requirements and limits

* A CUDA build of JAX (`pip install "jax[cuda12]"`). The engine needs float64 and complex128,
  which `jax-metal` does not provide.
* `device="cpu"` sets the default device only. On a machine with a GPU backend JAX's
  default *backend* is still the GPU, and the engine picks its level form from that. For a
  CPU-only process on such a machine set `JAX_PLATFORMS=cpu` before importing JAX.
* One design at a time is usually faster on the CPU (a few milliseconds per
  `value_and_grad` on Voyager or aLIGO); the GPU pays off for batches.

## Measuring

`scripts/bench_matrix.py --workloads vmap --batch 32` reports first-call time and designs per
second for `jit(vmap(value_and_grad))` on any setup, including dfbench UIFO topologies
(`uifo:SIZE:SEED`), on whatever device JAX selects:

```bash
DIFO_DEVICE=gpu JAX_PLATFORMS= python scripts/bench_matrix.py \
    --variants differometor branch --setups uifo:3:1491006541 uifo:3:42 voyager aligo \
    --workloads vmap --batch 32 --out matrix_gpu.json
```

The H100 numbers above are the JAX engine's from October 2026. The automatic device selection
was calibrated on A100 and RTX 2080 Ti nodes ([options.md](options.md#automatic-device-selection)).
The GPU test (`tests/test_host.py::test_device_gpu_keeps_simulate_in_jax_on_the_gpu`) skips
without a GPU.
