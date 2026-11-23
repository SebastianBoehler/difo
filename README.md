<p align="center">
  <img src="docs/assets/banner.svg" alt="difo: differentiable interferometer simulation" width="100%">
</p>

**difo** is a fast, differentiable frequency-domain simulator for laser interferometers. It
computes the carrier fields, signal transfer functions and quantum noise of detectors such as
Advanced LIGO and LIGO Voyager, composes with `jax.jit`, `jax.grad` and `jax.vmap`, and solves
on the CPU with a native C++ kernel or on a GPU. Its optical model is checked against
[Finesse 3](https://finesse.ifosim.org).

## Install

```bash
pip install difo
```

Python 3.11–3.13. The C++ kernel is built during installation when a compiler is available;
without one difo runs on its JAX engine. Until the first PyPI release:
`pip install "difo @ git+https://github.com/SebastianBoehler/difo"`.

## Quickstart

```python
import numpy as np
import difo

setup, parameters = difo.setups.aligo()                 # also: voyager(), uifo(3)
frequencies = np.logspace(1, 3.7, 200)                  # 10 Hz to 5 kHz

carrier, signal, noise, detectors, *_ = difo.run(setup, [("f", "frequency")], frequencies)
sensitivity = noise / np.abs(signal[detectors[0]])      # quantum-noise-limited
```

Gradients and batches, through JAX:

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
    return jnp.mean(jnp.log(noise / jnp.abs(signal[detectors[0]])))

value, gradient = loss(x0)
values, gradients = jax.vmap(loss)(jnp.stack([x0, 1.001 * x0]))
```

## Performance

| | difo | differometor 0.0.5 | Finesse 3 |
|---|---:|---:|---:|
| Time to first result | 0.05 s | 4.7 s | — |
| Warm evaluation | 1.1 ms | 9.2 ms | — |
| Value and gradient | 2.6 ms | 19.6 ms | — |
| Batched gradients, designs per second | 2,401 | 37 | — |
| Largest deviation from Finesse 3 | 2e-9 | 3e-4 | reference |

aLIGO with about 100 frequencies on an Apple M4 Max (CPU), Python 3.12, JAX 0.9.0.1. First
result is process start to the first `simulate` output; the warm rows are jitted, the batch
has 32 designs. A dash is a cell that has not been measured yet. Every table and the method:
[docs/benchmarks.md](docs/benchmarks.md) and [docs/accuracy.md](docs/accuracy.md).

## Features

- A plain `simulate` call is solved directly, with nothing traced or compiled.
- Reverse-mode gradients from one adjoint pass; `jit`, `grad` and `vmap` compose as usual.
- A native C++ kernel that runs batches on all cores, and a sparse JAX engine for GPUs.
- Iteratively refined solves, and a model compared with Finesse 3 entry by entry.
- `import difo` takes about 30 ms and does not load JAX until you use it.
- aLIGO, Voyager and a generator for grid topologies are included.

## Documentation

- [How it works](docs/method.md), with the architecture diagram
- [Benchmarks](docs/benchmarks.md), with charts for every measured setup
- [Accuracy against Finesse 3](docs/accuracy.md) and [solver accuracy](docs/numerics.md)
- [Options and GPU](docs/options.md)
- [Plain calls and the NumPy API](docs/host.md)
- [Migrating from differometor](docs/migrating.md)
- [dfbench integration](docs/dfbench.md)
- [Contributing](CONTRIBUTING.md) and the [changelog](CHANGELOG.md)

## Citing

Please cite difo ([CITATION.cff](CITATION.cff)) together with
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

MIT, see [LICENSE](LICENSE). The optical components, builder and stock setups are derived from
[Differometor](https://github.com/artificial-scientist-lab/Differometor) by the Artificial
Scientist Lab (MIT); [NOTICE](NOTICE) has the attribution.
