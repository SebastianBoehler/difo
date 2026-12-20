# Metal screening on Apple Silicon

For general optical simulations with difo 0.4.0 or later, see [the Metal backend](metal-backend.md).

Use `Screen` for inexpensive **initial starts** on the 3×3 dfbench UIFO broadband problem.
For optimization, use [Precise with Metal gradients](metal-precision.md) or the native CPU solver.
The single-precision screen can lose the correct ranking near a minimum, even when every output is finite.
It is opt-in, lives under [difo.metal](../src/difo/metal) and leaves device selection unchanged.

## Install

Use `python -m pip install "difo[metal]"` with arm64 Python on macOS 15 or newer.
The Apple Silicon wheel includes the bridge. Call
`difo.configure(profile="cold-fused", device="cpu")` before importing JAX or
`difo.metal`. The bridge submits GPU work directly.

## Reproduce from source

From the checkout on Apple Silicon, use a recent macOS SDK with Metal math-mode support
and the project's development environment with JAX and dfbench. The Objective-C++ bridge
uses the system Metal compiler at runtime. It does not need the offline Metal toolchain.

```bash
python scripts/build_native.py
bash scripts/metal/build.sh
export JAX_PLATFORMS=cpu DIFO_PROFILE=cold-fused PYTHONHASHSEED=0
python -m pytest -q scripts/metal/test_screen.py
python -m scripts.metal.bench --seed 1491006541 42 2140138500 --out build/metal.json
```

JAX runs the parameter map, loss and reference on CPU. The bridge dispatches Metal directly.
Build one screen per topology and reuse it across batches of 1–256 bounded designs.
Rebuild the screen after changing the problem or penalty.

```python
import difo
import jax
import numpy as np
from difo.utils import sigmoid_bounding
from difo.metal import Screen

problem = difo.make_fast_problem(1491006541)
screen = Screen(problem)
z = np.random.default_rng(0).normal(0, 2, (192, problem.n_params))
x = jax.vmap(lambda row: sigmoid_bounding(row, problem.bounds))(z)
indices, values = screen.shortlist(x, 40)
starts = z[indices[:10]]
```

`shortlist` screens the population on Metal and ranks the selected subset again with the original objective (CPU in this example).
It returns original indices and CPU scores in increasing order. Rescoring cannot recover
a design omitted by the GPU. Calling `screen(x)` alone returns approximate objective,
sensitivity loss and violations. Invalid readouts raise `FloatingPointError` with row indices.
There is no automatic retry. Verify final candidates on CPU.

## M4 Max results, 20 December 2026

[Raw samples and stress tests](profile/metal-m4-max-2026-12-20.json).
Warm median wall time in milliseconds over nine repetitions. Every call covers all three
modulations, 50 frequencies and the loss. CPU and Metal alternate order. The final column
times a fresh screen plus CPU rescoring of eight designs at batch 32 or forty at batch 192.

| Topology | Batch | Native CPU | Metal estimate | Screen and rescore |
|---|---:|---:|---:|---:|
| 1491006541 | 32 | 43.81 | 10.85 | 25.42 |
| 42 | 32 | 49.31 | 13.05 | 31.81 |
| 2140138500 | 32 | 49.52 | 13.32 | 33.86 |
| 1491006541 | 192 | 213.13 | 23.05 | 73.99 |
| 42 | 192 | 239.81 | 25.95 | 79.65 |
| 2140138500 | 192 | 252.14 | 33.47 | 95.19 |

The [historical A100 scatter run](profile-2026-10-24.md#3-in-place-scatter-level-form-for-the-sparse-lu-and-solves-cpu-default)
took 35.41 ms for 32 full-precision values on 1491006541. The Mac screens that population faster
at reduced precision. Neither Mac timing supplies 32 full-precision values or gradients.
The A100 figure comes from an earlier build and a separate machine.

The benchmark starts from bounded parameters generated with NumPy seed 0, normal logits with
standard deviation 2 and the dfbench sigmoid map. The CPU reference uses difo's native fused
path and the same dfbench loss. Each timed GPU run checks repeated sensitivity losses for
bitwise equality. The benchmark checks rescored values against the CPU batch within 1e-12
absolute and relative tolerance. First calls and shader compilation are excluded. The saved
run hit the Metal cache. Uncached shader builds took tens of seconds in development.
Small batches varied with call order. The batch-32 screen on 1491006541 ranged from 4.94 to 15.28 ms.

Process CPU time sums work across threads. GPU command intervals overlap across queues,
so their sum can exceed wall time. Neither measure establishes energy savings.

## Accuracy limits

- Across ten independent populations of 192 per topology (seeds 0–9), all 30 top-ten sets
  matched the CPU. The maximum absolute sensitivity loss error was 6.26e-5 or less.
  Power violation decisions agreed. These trials cover random starts only.
- Pushing about half the logits to magnitudes 15–27 produced errors up to 4.16 on 2140138500.
  On topology 42 one design produced an invalid readout and the screen rejected the batch.
- On six previously optimized designs of 2140138500, three failed and the three finite results
  had absolute loss errors of 0.237–0.391. The private parameters are excluded. To repeat this
  test, pass `--designs` a JSONL file with `topology_seed` and `best_bounded` per line.
  Stress failures appear in the report even when the timing run succeeds.

## Implementation

The native C++ solver computes the carrier and frequency-independent component values
in double precision. The first Metal kernel evaluates the remaining component instructions
in groups, with adjacent frequencies writing adjacent complex values. The second kernel
specializes sparse elimination to the topology. One thread handles one design and frequency.
The quantum kernel also solves the transposed system to contract noise at the sources.
The detector difference and noise selector have separate weights.

The bridge overlaps the three GPU submissions with CPU preparation and retains buffers
between calls. Runtime shaders use safe math and complex pairs of 32-bit floats.
Static pivots, limited precision and cancellation at dark ports make this path unsuitable
for the accuracy guarantees of the native solver. Only the refined path implements gradients.
