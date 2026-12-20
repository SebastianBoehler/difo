# Metal for optical simulations

The development version on `main` adds `device="metal"` to the public optical
API. PyPI 0.3.1 contains the specialized [Precise](metal-precision.md) and
[Screen](metal.md) helpers. It predates the general device option.

## Install from main

Use arm64 Python 3.11–3.13 on Apple Silicon, macOS 15 or newer, with Xcode
Command Line Tools. The core install needs only NumPy at runtime.

```bash
python -m pip install "difo @ git+https://github.com/SebastianBoehler/difo@main"
```

For an editable checkout, rebuild both libraries after changing the native sources.

```bash
python scripts/build_native.py
bash scripts/metal/build.sh
```

## Change the device, keep the experiment

```python
import difo
import numpy as np

difo.configure(device="metal")
setup, pairs = difo.setups.aligo()
grid = np.geomspace(20, 5000, 51)
arrays, *_ = difo.run_build_step(setup, [("f", "frequency")], grid, pairs)
x = difo.initial_parameters(arrays).real
arrays.pop("optimized_parameters")
carrier, signal, noise = difo.simulate(x, **arrays)
designs = np.stack([x, x * (1 - 1e-6)])
values, gradients = difo.value_and_grad(difo.losses.mean_log_noise, designs, arrays)
difo.info()
```

Choose `"cpu"` for the native CPU or `"gpu"` for a supported JAX GPU.
`DIFO_DEVICE=metal` selects Metal at import time. Automatic selection is unchanged.
For concrete calls, inspect `difo.info()["last_call"]["engine"]`. The Metal
backend uses the default Apple GPU and shares system memory with the CPU.

- `run`, `simulate` and `simulate_batch` return the full carrier, signal and noise
  outputs. A setup can have zero, one or several noise detectors.
- `vjp` and `value_and_grad` accept real and complex design parameters.
  Repeated or interleaved pullbacks reuse matching factors or repeat the
  forward solve on Metal. Built-in losses process large batches in chunks.
- `run_sparse_build_step` supports concrete inputs. For JAX transforms, use
  `run_build_step`, close over the static arrays and trace the design parameters.
  Select the device before tracing. Existing compiled functions retain their
  original device, so trace a new function when switching.
- With the JAX extra, `jit`, `vmap` and first-order reverse mode use the Metal
  solver through callbacks. In the default profile, JAX on the CPU computes
  forward-mode tangents and higher derivatives using the reference equations.

## Scope and precision

Use the default root solver. The bridge supports frequency sweeps with one
carrier row and carrier sweeps with one signal row. The GPU factors the sparse
signal matrix and solves for the sidebands and all detector weights. It also
solves the adjoint systems. The CPU runs the carrier solve, assembly,
high-precision residuals and component derivatives.

Metal requires a fixed pivot order and at most 65,535 sparse factor slots.
A valid CPU model may exceed this limit or require different pivots. Unsupported
solver options, unavailable hardware and failed refinement raise errors.
The device option applies to the optical solver. Independent modules such as
Fock-state evolution and spatial-mode utilities keep their own implementations.

The dfbench helpers require the `metal` extra for JAX and dfbench. The verification
registry still applies. For other sizes or grids, pass `allow_unverified=True`
both to `make_fast_problem` and to `Precise` or `Screen`. Check the results against
a reference for your layout. The registry records CPU validation. The
[released Metal stress tests](metal-results.md) cover the default 3×3 problem.
`Screen` is approximate and requires static noise, one readout and at least two
frequencies. The general optical API has no dfbench size or grid check.

## Validate on an Apple GPU

With JAX, dfbench and pytest installed, run the integration checks from the checkout.
The benchmark itself needs only the core package.

```bash
MTL_DEBUG_LAYER=1 DIFO_PROFILE=cold-fused JAX_PLATFORMS=cpu python -m pytest -q scripts/metal
python -m scripts.metal.bench_general
```

## M4 Max results, 20 December 2026

Median milliseconds for one `value_and_grad(mean_log_noise, designs, arrays)`
call with 50 frequencies from 20 to 5,000 Hz. Each pair uses the same arrays
and parameter values. After one warmup, the benchmark alternates device order
for seven timed repeats. UIFO uses seed 2. These timings include the full
fields and host work. The specialized dfbench objective has a different cost.

| Layout | CPU, 1 design | Metal, 1 design | CPU, 32 designs | Metal, 32 designs | CPU, 65 designs | Metal, 65 designs |
|---|---:|---:|---:|---:|---:|---:|
| aLIGO | 0.47 | 2.29 | 2.20 | 6.92 | 5.26 | 13.12 |
| Voyager | 0.83 | 2.85 | 4.71 | 10.59 | 11.40 | 19.73 |
| UIFO 2×2 | 2.43 | 4.33 | 30.45 | 23.41 | 54.92 | 48.54 |
| UIFO 3×3 | 4.43 | 8.03 | 63.52 | 45.03 | 129.96 | 92.66 |
| UIFO 4×4 | 7.92 | 12.20 | 117.88 | 79.22 | 216.11 | 168.88 |
| UIFO 5×5 | 11.03 | 17.35 | 200.64 | 132.92 | 375.98 | 292.01 |

The CPU won every single-design case. Metal was faster on all eight batched
UIFO cases in this run. The largest relative discrepancy across loss and
gradient norms was 9.01 × 10⁻¹³. These are local comparisons against the
native CPU on one machine. No CUDA device was involved.

The bridge sizes chunks from the sweep dimensions, detector count and
available memory. It targets at most 1 GiB of solver storage per plan,
with at least one design and at most 32 per chunk. This estimate excludes
returned fields and other cached plans. The benchmark process peaked at
5.06 GiB resident across all six layouts. Use a smaller `chunk_size` to
limit concrete batches on memory-constrained Macs.
