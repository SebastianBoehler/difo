# Few-photon quantum optics (experimental)

`difo.fock` works with photon occupations rather than classical field powers.
It complements, rather than replaces, Difo’s frequency-domain interferometer.

```python
import numpy as np
from difo.fock import FockPlan, group_counts

plan = FockPlan.prepare([(1, 1)])
beam_splitter = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
out = plan.evolve(beam_splitter)
print(group_counts(plan.occupations, out, ((0,), (1,))))
# (2, 0) and (0, 2): each 0.5; coincidence (1, 1): zero.
```

- **Passive optics:** exact complex evolution within a fixed total photon
  number for an occupation or coherent superposition. Output modes can be
  explicit orthogonal transverse channels. Difo does not infer a quantum
  mode basis automatically from a classical layout.
- **Counting and heralding:** group counts without resolving internal modes,
  or project onto specified counts to get a normalized conditional ket and
  success probability. Unmeasured vacuum-environment outputs may be ignored
  when computing probabilities.
- **Noise:** vacuum-environment dilation models independent output loss.
  `phase_diffusion` applies an independent Gaussian phase channel to an
  explicitly supplied density matrix. It is not a general open-system solver.
- **Sources:** prepare a truncated coherent state or single- and two-mode squeezed
  vacuum. These return weights across photon-number sectors without normalizing
  away the cutoff. The current passive solver evolves one sector at a time.
- **Differentiation:** with fixed occupations, `FockPlan.evolve` supports JAX
  `jit`, `vmap` and `grad`. Photon-count grouping and conditional output
  selection currently run on the host.

## What's verified

A direct check against esQueranto 0.1.0 at
[`f1020c5`](https://github.com/artificial-scientist-lab/esQueranto/commit/f1020c5ba6f30bf7a47a87ea5169da759633add0)
matched photon-number probabilities over **39 two-photon Mach–Zehnder
configurations** and **nine loss settings**, with maximum absolute errors
of 3.34e-16 and 2.78e-16. The [receipt](profile/esqueranto-fock-parity.json)
records the reference version and scope. Other tests cover independent
three-photon matrix permanents, partial distinguishability, heralding,
Gaussian phase diffusion, source cutoff and an analytic JAX gradient.
There is no cross-tool speed claim for the quantum module.

The reference check uses a separate environment because the two packages
pin different JAX versions:

```sh
uv venv --python 3.12 /tmp/difo-esqueranto-check
uv pip install --python /tmp/difo-esqueranto-check/bin/python \
  'esQueranto @ git+https://github.com/artificial-scientist-lab/esQueranto.git@f1020c5ba6f30bf7a47a87ea5169da759633add0'
PYTHONPATH=src /tmp/difo-esqueranto-check/bin/python scripts/check_esqueranto_fock.py
```

## Still missing

General in-circuit squeezing, multi-sector and mixed-state
circuit composition, mode-selective detection and automatic
Laguerre–Gaussian spatial-quantum propagation are not implemented as circuit
features. This is an initial implementation, not esQueranto API or feature
parity. See the [simulator comparison](simulator-comparison.md).
