<p align="center">
  <img src="https://raw.githubusercontent.com/SebastianBoehler/difo/main/docs/assets/banner.svg" alt="difo: differentiable interferometer simulation" width="100%">
</p>

A differentiable frequency-domain simulator for laser interferometers. Compute carrier fields,
signal transfer functions and quantum noise, then differentiate a design objective with respect
to the optical parameters. Start with an Advanced LIGO or Voyager model, or build your own.

[Quickstart](#quickstart) · [Benchmarks](#performance) · [Validation](docs/accuracy.md) · [How it works](#how-it-works) · [Citation](#citing)

## One aLIGO sweep

On an Apple M4 Max, a warm **100-frequency aLIGO strain sweep took 0.948 ms in difo
and 10.2 ms in Finesse 3.0.2** in the [November three-tool benchmark](docs/benchmarks.md).
That measures repeated evaluations after setup, not startup. In a separate
[nine-frequency accuracy check](docs/accuracy.md#results) on the aLIGO strain model, the
largest relative difference in quantum-noise-limited sensitivity was **3 × 10⁻¹¹**
against Finesse's matrices solved in extended precision.

[Benchmark method and reproduction](docs/benchmarks.md#reproduce)

## Install

```bash
pip install difo
```

Python 3.11–3.13. The core install needs only NumPy. Prebuilt wheels include the native C++ kernel; a
source install compiles it when a C++17 compiler is available and otherwise uses the NumPy engine.
Install `difo[jax]` for JAX transforms and JAX GPU support (JAX has no wheels for Intel Macs).
Automatic device and batch settings are described in [Options](https://github.com/SebastianBoehler/difo/blob/main/docs/options.md).
The development version: `pip install "difo @ git+https://github.com/SebastianBoehler/difo"`.

## Quickstart

```python
import numpy as np
import difo

setup, parameters = difo.setups.aligo()
frequencies = np.logspace(1, 3.7, 200)                  # 10 Hz to 5 kHz

carrier, signal, noise, detectors, *_ = difo.run(setup, [("f", "frequency")], frequencies)
readout = difo.signal_detector(carrier, signal)[detectors[0]]
sensitivity = noise / np.abs(readout)                  # quantum-noise-limited
```

Gradients and batches with the [JAX extra](https://github.com/SebastianBoehler/difo/blob/main/docs/host.md):

```python
import jax
import jax.numpy as jnp

arrays, *_ = difo.run_build_step(setup, [("f", "frequency")], frequencies, parameters)
x0 = difo.initial_parameters(arrays).real               # the design parameters
arrays.pop("optimized_parameters")

@jax.jit
@jax.value_and_grad
def loss(x):
    carrier, signal, noise = difo.simulate(x, **arrays)
    readout = difo.signal_detector(carrier, signal)[detectors[0]]
    return jnp.mean(jnp.log(noise / jnp.abs(readout)))

value, gradient = loss(x0)
values, gradients = jax.vmap(loss)(jnp.stack([x0, 1.001 * x0]))
```

## Performance

### Apple Silicon Metal

In difo 0.4.0 or later, select Metal for custom optical layouts, aLIGO, Voyager and UIFO with
`difo.configure(device="metal")` or `DIFO_DEVICE=metal`. Keep your existing calls to
`run`, `simulate`, `simulate_batch`, `vjp` and `value_and_grad`. The core API needs only
NumPy. See [installation, examples and limits](https://github.com/SebastianBoehler/difo/blob/main/docs/metal-backend.md).
Metal requires Apple Silicon and macOS 15 or newer. CPU defaults stay unchanged.

**dfbench helpers** · Install with `python -m pip install "difo[metal]"` for the
specialized dfbench helpers. The arm64 wheel includes the Metal bridge and shaders.
`Precise` runs forward and adjoint solves on the GPU for batches of 3×3 dfbench
UIFO designs on the default broadband grid. JAX and high-precision residuals run
on the CPU. Use `Screen` only for approximate initial ranking.

```python
import difo
import numpy as np

difo.configure(profile="cold-fused", device="cpu")
from difo.metal import Precise

problem = difo.make_fast_problem(1491006541)
solver = Precise(problem)
x = np.mean(np.asarray(problem.bounds), axis=0, keepdims=True)
values, gradients = solver.value_and_grad(x)
```

Reuse the solver for the same problem and penalty. See the [API and input limits](https://github.com/SebastianBoehler/difo/blob/main/docs/metal-precision.md)
and [M4 Max measurements](https://github.com/SebastianBoehler/difo/blob/main/docs/metal-results.md).

### Native CPU speedups

On an Apple M4 Max, native build `2d13506` ran a 100-frequency aLIGO strain sweep in
**341 µs**, down from 1.143 ms on `6267518`. These are median wall times from the same
12 December 2026 run. Batch times cover 128 designs. This compares two difo builds,
not difo against Finesse.

| Workload | aLIGO | Speedup | Voyager | Speedup |
|---|---:|---:|---:|---:|
| Forward | 1.143 → 0.341 ms | 3.35× | 2.269 → 0.755 ms | 3.00× |
| Value and gradient | 1.054 → 0.721 ms | 1.46× | 2.025 → 1.313 ms | 1.54× |
| Batch forward and loss | 24.17 → 16.40 ms | 1.47× | 47.11 → 32.51 ms | 1.45× |
| Batch value and gradient | 53.75 → 29.85 ms | 1.80× | 92.43 → 52.38 ms | 1.76× |

The two builds produced identical outputs and gradients in all ten validation cases.
[Method and raw timings](https://github.com/SebastianBoehler/difo/blob/main/docs/native-sweeps.md)

### Three-tool comparison (24 November 2026)

This earlier benchmark predates the native CPU changes. Its batch evaluation figure
uses the JAX engine.

| | difo | differometor 0.0.5 | Finesse 3.0.2 |
|---|---:|---:|---:|
| Time to first result | 57.7 ms | 1.36 s | 639 ms |
| Warm evaluation | 948 µs | 8.34 ms | 10.2 ms |
| Value and gradient | 860 µs | 13.1 ms | 501 ms |
| Batch evaluations, designs/s | 9,831 | 95.4 | 800 |
| Peak RSS during gradient | 44 MiB | 642 MiB | 174 MiB |
| Core install size | 21 MiB | 398 MiB | 243 MiB |
| Largest sensitivity error vs. extended precision | 2e-13 | 7e-11 | 2e-12 |
| Gradient error vs. extended precision | 7e-16 | 2e-10 | 7e-1 |

aLIGO strain on an Apple M4 Max CPU. Timing uses 100 frequencies and batches of 128. Accuracy uses nine frequencies. Finesse gradients use forward differences. [Full benchmarks](https://github.com/SebastianBoehler/difo/blob/main/docs/benchmarks.md) · [Engine accuracy](https://github.com/SebastianBoehler/difo/blob/main/docs/accuracy.md#solver-accuracy-of-every-engine)

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture.svg" alt="An optical setup is built into system arrays. A solver computes carrier fields, signal and noise; the adjoint computes gradients." width="100%">
</picture>

Build the optical graph once, then reuse the system layout as frequencies or design parameters
change. The native C++ solver handles CPU runs; the JAX engine supports GPU runs and higher
derivatives. The reverse pass reuses the factors from the forward solve.
[Solver and engine details](docs/method.md)

## Features

- A plain `simulate` call is solved directly, with nothing traced or compiled.
- Reverse-mode gradients from one adjoint pass; `jit`, `grad` and `vmap` compose as usual.
- A native C++ kernel that runs batches on all cores, and a sparse JAX engine for GPUs.
- Every solve refined on a double-double residual to the correctly rounded solution, and a model compared with Finesse 3 entry by entry.
- aLIGO, Voyager and a generator for grid topologies are included.

## Documentation

- [How it works](https://github.com/SebastianBoehler/difo/blob/main/docs/method.md), with the architecture diagram
- [Benchmarks](https://github.com/SebastianBoehler/difo/blob/main/docs/benchmarks.md), with the three-tool comparison and earlier charts
- [Performance gates and paired measurements](docs/verification.md)
- [Sparse assembly, optical networks and Gaussian states](docs/optical-extensions.md)
- [Simulator capabilities](docs/simulator-comparison.md), including the esQueranto paper comparison
- Experimental: [structured optical modes](docs/spatial.md) and [few-photon Fock optics](docs/fock.md)
- [Accuracy against Finesse 3](https://github.com/SebastianBoehler/difo/blob/main/docs/accuracy.md) and [solver accuracy](https://github.com/SebastianBoehler/difo/blob/main/docs/numerics.md)
- [Options and GPU](https://github.com/SebastianBoehler/difo/blob/main/docs/options.md)
- [Plain calls and the NumPy API](https://github.com/SebastianBoehler/difo/blob/main/docs/host.md)
- [Migrating from differometor](https://github.com/SebastianBoehler/difo/blob/main/docs/migrating.md)
- [dfbench integration](https://github.com/SebastianBoehler/difo/blob/main/docs/dfbench.md)
- [Contributing](https://github.com/SebastianBoehler/difo/blob/main/CONTRIBUTING.md) and the [changelog](https://github.com/SebastianBoehler/difo/blob/main/CHANGELOG.md)

## Citing

Please cite difo ([CITATION.cff](https://github.com/SebastianBoehler/difo/blob/main/CITATION.cff)) together with
[Differometor](https://github.com/artificial-scientist-lab/Differometor#citing-differometor), from
which its optical model is derived:

```bibtex
@software{difo,
  author = {Sebastian Boehler},
  title  = {difo: a fast, differentiable frequency-domain simulator for laser interferometers},
  url    = {https://github.com/SebastianBoehler/difo},
  year   = {2026},
}
```

## License

MIT, see [LICENSE](https://github.com/SebastianBoehler/difo/blob/main/LICENSE). The optical components, builder and stock setups are derived from
[Differometor](https://github.com/artificial-scientist-lab/Differometor) by the Artificial
Scientist Lab (MIT); [NOTICE](https://github.com/SebastianBoehler/difo/blob/main/NOTICE) has the attribution.
