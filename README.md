<p align="center">
  <img src="docs/assets/banner.svg" alt="difo: fast, differentiable frequency-domain simulation of laser interferometers" width="100%">
</p>

<p align="center">
  <a href="https://github.com/SebastianBoehler/difo/actions/workflows/tests.yml"><img src="https://github.com/SebastianBoehler/difo/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776ab" alt="Python 3.11, 3.12, 3.13">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-2ea44f" alt="MIT license"></a>
  <a href="docs/accuracy.md"><img src="https://img.shields.io/badge/physics-checked%20against%20Finesse%203-d92d4b" alt="physics checked against Finesse 3"></a>
</p>

**difo** (*dif*ferentiable interfer*o*meter) simulates laser interferometers in the frequency
domain: the carrier field at every port, signal transfer functions and quantum noise of
detectors such as Advanced LIGO and LIGO Voyager, or of randomly generated grid topologies. It
is built for design optimisation. Every output is differentiable, calls compose with
`jax.jit`, `jax.grad` and `jax.vmap`, and a native C++ kernel solves one design in milliseconds
and a batch at up to thousands of designs per second on a laptop CPU. The optical model agrees
with [Finesse 3](https://finesse.ifosim.org) matrix entry by matrix entry.

## Highlights

- **Fast from the first call.** A plain `simulate` call is solved directly: nothing is traced,
  nothing is compiled. From process start, aLIGO's sensitivity curve is there in 0.05 s.
- **Differentiable.** Reverse-mode gradients come from one adjoint pass that reuses the
  factorisation of the forward solve. `jit`, `grad` and `vmap` work as on any JAX function;
  forward-mode and higher derivatives are available through the JAX engine.
- **Native kernel, batched and threaded.** Static-pattern sparse LU in C++17, built when you
  install. Under `vmap` a batch is one call that runs its designs on all cores.
- **GPU.** `difo.configure(device="gpu")` moves the same simulation to a sparse JAX engine
  that runs a whole batch as one device program.
- **Checked physics.** The system matrices are compared with Finesse 3's entry by entry on 34
  test setups, and every solve is iteratively refined.
- **Light.** `import difo` takes about 30 ms and does not import JAX until you use it. A
  NumPy-only API with pullbacks is included.
- **Ready-made setups.** aLIGO, Voyager and the UIFO grid generator ship with the package, and
  there is an integration for the [dfbench](https://github.com/artificial-scientist-lab/Differometor-Benchmark)
  design benchmark.

## Install

```bash
pip install difo
```

Until the first PyPI release, install from the repository:
`pip install "difo @ git+https://github.com/SebastianBoehler/difo"`.

difo needs Python 3.11–3.13, NumPy and JAX (≥ 0.9.0.1). Source installs build the native CPU
kernel with a C++17 compiler on macOS and Linux (arm64 and x86_64). With no compiler, the
install succeeds and uses the JAX engine. Extras: `difo[plot]` (Plotly, for
`visualize_setup`) and `difo[dfbench]` (the benchmark integration). For a GPU, install the CUDA
build of JAX that matches your system, for example `pip install "jax[cuda12]"`.

## Quickstart

Simulate Advanced LIGO and get its quantum-noise-limited sensitivity:

```python
import numpy as np
import difo

setup, parameters = difo.setups.aligo()                 # also: voyager(), uifo(3)
frequencies = np.logspace(1, 3.7, 200)                  # 10 Hz to 5 kHz

carrier, signal, noise, detectors, *_ = difo.run(setup, [("f", "frequency")], frequencies)
sensitivity = noise / np.abs(signal[detectors[0]])
```

Differentiate it and evaluate a batch of designs:

```python
import jax
import jax.numpy as jnp

arrays, *_ = difo.run_build_step(setup, [("f", "frequency")], frequencies, parameters)
x0 = difo.initial_parameters(arrays).real               # the 46 design parameters of aLIGO
arrays.pop("optimized_parameters")

@jax.jit
@jax.value_and_grad
def loss(x):
    carrier, signal, noise = difo.simulate(x, **arrays)
    return jnp.mean(jnp.log(noise / jnp.abs(signal[detectors[0]])))

value, gradient = loss(x0)

designs = x0 + 1e-3 * np.random.default_rng(0).normal(size=(32, x0.size))
values, gradients = jax.vmap(loss)(designs)                # 32 designs in one call
```

Build once, close over the arrays, and pass only the parameters you optimise through `jit`,
`grad` or `vmap`. Without JAX, `difo.host.simulate_with_pullback(x, arrays)` returns the same
outputs and a pullback in NumPy ([docs/host.md](docs/host.md)).

## Benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmark-dark.svg">
  <img src="docs/assets/benchmark.svg" alt="Time to first result and batched gradient throughput of difo against differometor 0.0.5; the numbers are in the table below and in docs/benchmarks.md" width="100%">
</picture>

Measured against [Differometor](https://github.com/artificial-scientist-lab/Differometor)
0.0.5, the simulator whose optical model difo started from, on an Apple M4 Max (14 cores, CPU)
with Python 3.12 and JAX 0.9.0.1, one fresh process per cell:

| workload | setup | differometor 0.0.5 | difo | speed-up |
|---|---|---:|---:|---:|
| first result of a plain `simulate` call, from process start | Voyager | 4.46 s | 0.05 s | 93× |
| | aLIGO | 4.65 s | 0.04 s | 104× |
| | UIFO 3×3 | 5.33 s | 0.10 s | 54× |
| `jit(value_and_grad)`, one design | Voyager | 34.5 ms | 2.3 ms | 15× |
| `jit(vmap(value_and_grad))`, batch 4 | Voyager | 28 designs/s | 1,610 designs/s | 57× |
| | aLIGO | 52 designs/s | 1,386 designs/s | 27× |
| | UIFO 3×3 | 0.9 designs/s | 282 designs/s | 313× |
| NVIDIA H100: UIFO 3×3 design objective, batch 8 | | 15.8 designs/s | 315 designs/s | 20× |
| NVIDIA H100: the same, batch 32 | | out of memory (80 GB) | 405 designs/s | |

Setups, frequency counts, the remaining rows and the method are in
[docs/benchmarks.md](docs/benchmarks.md). Run the matrix on your machine with
`python scripts/bench_matrix.py`.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg">
  <img src="docs/assets/architecture.svg" alt="A setup is built with NumPy into system arrays; simulate picks the native C++ kernel, the JAX engine or the NumPy host engine; outputs are carrier, signal and noise; gradients return through one reverse pass" width="100%">
</picture>

1. **Describe.** A `Setup` is a graph of optical components (lasers, mirrors, beamsplitters,
   squeezers, detectors, suspended masses) connected by spaces.
2. **Build.** `run_build_step` turns the graph into the sparse carrier, signal and noise
   systems. It runs in NumPy and takes about 10 ms for aLIGO or Voyager.
3. **Solve.** `simulate` picks an engine per call. On a CPU the native kernel solves a plain
   call directly, and under `jit`, `grad` or `vmap` it runs as one callback per pass. The JAX
   engine takes over on a GPU, for forward-mode and higher derivatives, and for anything the
   kernel does not cover. Every engine runs the same steps: a dense, refined carrier solve,
   the optical matrix entries, a static-pattern sparse LU that is factored once per frequency
   and reused for the signal, noise and adjoint solves.
4. **Differentiate.** The reverse pass is the adjoint of those steps, registered as a custom
   VJP, so a gradient costs about one more solve with the factors already at hand.

[docs/method.md](docs/method.md) describes the linear algebra; [docs/host.md](docs/host.md)
the direct route for plain calls and the JAX-free API.

## Accuracy

difo's model is compared with Finesse 3.0.2 on 34 setups: Fabry–Perot cavities, Michelsons,
aLIGO, Voyager, random UIFO topologies and probes built to expose differences. The system
matrices agree entry by entry, to 7e-13 or better on 30 of the cases and to 2e-10 on the four
Voyager cases. The table gives the largest relative deviation of the quantum-noise-limited
sensitivity from Finesse (its own matrices, solved in extended precision):

| setup | differometor 0.0.5 | difo |
|---|---:|---:|
| aLIGO, strain | 4e-11 | 7e-11 |
| aLIGO, laser amplitude noise | 3e-4 | 2e-9 |
| Voyager, strain | 2e-10 | 1e-12 |
| Voyager, laser amplitude noise | 8e-2 | 9e-7 |
| UIFO 3×3, strain | 8e-8 | 1e-14 |
| Voyager without its squeezer (an open port) | 1e+0 | 5e-13 |
| tilted beamsplitter between two refractive indices | 1e-2 | 4e-16 |

The solver is held to the same standard as the model. Carrier and signal solves are
iteratively refined, also inside the gradient, and checked against a refined reference on 35
UIFO topologies and against a double-double solve at the hardest points. Method, the full
table and the catalogue of differences:
[docs/accuracy.md](docs/accuracy.md) and [docs/numerics.md](docs/numerics.md).

## GPU

```python
import difo

difo.configure(device="gpu")   # needs a CUDA build of JAX; falls back to the CPU with a warning
```

On a GPU every `simulate` call stays in JAX, and a `jit(vmap(value_and_grad))` batch is a
single device program. On an NVIDIA H100, the UIFO 3×3 design objective runs at 127, 315 and
405 designs per second at batch 1, 8 and 32, which is 15 to 26 times differometor 0.0.5. A
single design is usually faster on the CPU; the GPU pays off for batches. Apple GPUs are not
supported, because the engine needs float64. Details: [docs/gpu.md](docs/gpu.md).

## Defaults

The defaults are the fastest and most accurate configuration. `difo.configure(...)` changes
them for the process:

| option | default | other values |
|---|---|---|
| `profile` | `"default"`: the native kernel on a CPU when it is built and covers the setup, the JAX engine otherwise | `"jax"`: the JAX engine for every call. `"cold"`, `"cold-fused"`: shorter first compilation of JAX programs on a CPU ([docs/cold-start.md](docs/cold-start.md)) |
| `device` | `"auto"`: JAX's default device | `"gpu"`, `"cpu"` |
| `eager` | plain calls use the native kernel | `"host"`: also allow the NumPy host engine, which needs no compiler. `"jax"`: run plain calls through JAX |
| `build` | `"numpy"` | `"jax"`: build with eager JAX |

difo enables 64-bit JAX (`jax_enable_x64`), which the simulation needs.

## Migrating from differometor

difo keeps Differometor's API, so existing code moves by changing the import:

```python
import difo as df            # was: import differometor as df
from difo import setups      # was: from differometor import setups
```

`Setup`, `setups`, `run`, `run_setups`, `run_build_step`, `run_simulation_step` and `simulate`
take the same arguments and return the same shapes. Results differ from Differometor's where
its model departs from Finesse ([Accuracy](#accuracy)). To speed up code that must keep
importing `differometor`, call `difo.patch_differometor()`.

## Documentation

| | |
|---|---|
| [docs/method.md](docs/method.md) | how the systems are solved and differentiated |
| [docs/host.md](docs/host.md) | plain calls, lazy import, the NumPy API |
| [docs/accuracy.md](docs/accuracy.md) | the model against Finesse 3 |
| [docs/numerics.md](docs/numerics.md) | solver accuracy, refinement, known limits |
| [docs/benchmarks.md](docs/benchmarks.md) | every benchmark table and how it was measured |
| [docs/gpu.md](docs/gpu.md) | the device option and GPU requirements |
| [docs/cold-start.md](docs/cold-start.md) | the cold-start profiles |
| [docs/dfbench.md](docs/dfbench.md) | the dfbench UIFO integration and its verified configurations |
| [docs/testing.md](docs/testing.md) | the test suite and the scripts |
| [CHANGELOG.md](CHANGELOG.md) | what changed |

## Citing

If difo is useful in your research, please cite it ([CITATION.cff](CITATION.cff)) together
with Differometor, from which its optical model is derived:

```bibtex
@software{difo,
  author = {Sebastian Boehler},
  title  = {difo: a fast, differentiable frequency-domain simulator for laser interferometers},
  url    = {https://github.com/SebastianBoehler/difo},
  year   = {2026},
}

@software{differometor2025github,
  author  = {Jonathan Klimesch and Yehonathan Drori and Rana X Adhikari and Mario Krenn},
  title   = {Differometor: A Differentiable Interferometer Simulator for the Computational Design of Gravitational Wave Detectors},
  url     = {http://github.com/artificial-scientist-lab/Differometor},
  version = {0.0.5},
  year    = {2026},
}
```

## Contributing

Bug reports, measurements on other hardware and pull requests are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the setup and what a change needs to show, and
[SECURITY.md](SECURITY.md) for reporting a vulnerability. This project follows the
[Contributor Covenant](CODE_OF_CONDUCT.md).

## License and acknowledgements

difo is released under the [MIT License](LICENSE).

Its optical components, builder and stock setups are derived from
[Differometor](https://github.com/artificial-scientist-lab/Differometor) by the Artificial
Scientist Lab (MIT, © 2025), and the dfbench integration builds on their
[Differometor-Benchmark](https://github.com/artificial-scientist-lab/Differometor-Benchmark).
[NOTICE](NOTICE) has the attribution and the reproduced license. The physics is validated
against [Finesse 3](https://finesse.ifosim.org), and the transformations come from
[JAX](https://github.com/jax-ml/jax).
