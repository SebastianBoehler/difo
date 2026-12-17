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

Higher-level circuit compilation, native mode-selective detection and
automatic Laguerre–Gaussian spatial-quantum propagation remain unimplemented.
This is not esQueranto API or feature parity. See the
[simulator comparison](simulator-comparison.md) and
[coverage roadmap](simulator-roadmap.md).

## Mixed-state circuits

```python
import numpy as np
from difo.fock_density import FockSpace

space = FockSpace(2, cutoff=4)
ket = np.zeros(len(space.occupations))
ket[space.occupations.index((1, 0))] = 1
c, s = np.cos(0.37), np.sin(0.37)
rho = space.passive(space.density(ket), np.array([[c, -s], [s, c]]))
rho = space.dephase(rho, [0.2, 0.0])
rho = space.loss(rho, 0, 0.7)
conditioned, probability = space.project(rho, {1: 1})
```

This global-cutoff basis retains cross-sector coherences. `loss` traces out
unobserved loss outcomes; `project` postselects in the same Hilbert space.
Arbitrary finite trace-preserving Kraus channels can also be supplied.
These density operations are NumPy-only and subject to an explicit size cap.

## Squeezing inside a circuit

Single- and two-mode gates can act on arbitrary supported input occupations
or mixed states, not just vacuum. For example, apply a two-mode squeezer
before the beam splitter in the mixed-state example (using a larger cutoff):

```python
space = FockSpace(2, cutoff=8)
ket = np.zeros(len(space.occupations))
ket[space.occupations.index((1, 0))] = 1
c, s = np.cos(0.37), np.sin(0.37)
rho = space.squeeze(space.density(ket), 0, 0.41, 0.62, other_mode=1)
rho = space.passive(rho, np.array([[c, -s], [s, c]]))
conditioned, probability = space.project(rho, {1: 1})
```

The example above is valid for a cutoff of two, but a larger cutoff (such as
eight) is preferable for nonzero squeezing. `space.prepare_squeezing(0, 1)`
returns a reusable gate plan; omit the second mode to squeeze a single mode.
Its matrix supports JAX `jit`, `vmap` and `grad` in strength and phase.
The surrounding density circuit is a NumPy path.

The gate is a projection of the infinite-space operator, not the exponential
of a truncated ladder-operator matrix that can artificially retain high-order
amplitude. Norm or trace deficits are not renormalized away. Each gate applies
the cutoff, so increase it and verify observables converge before interpreting
a multi-gate result.

The [pinned esQueranto check](profile/esqueranto-squeezing-parity.json) matched
complex amplitudes in 18 single- and two-mode tests, including non-vacuum
inputs, to **2.51e-16**. It also matched the heralding probability and
conditional photon counts of a squeezed, interfered single-photon input.
Reproduce with `PYTHONPATH=src python scripts/check_esqueranto_squeezing.py`
in the separate reference environment above.

## Open-system dynamics

Install the optional `difo[quantum]` extra for SciPy. A constant Hamiltonian
and collapse operators (with square-root rates included) define a small
Lindblad generator:

```python
import numpy as np
from difo.open_system import Lindblad

lowering = np.array([[0, 1], [0, 0]])
plan = Lindblad.prepare(np.zeros((2, 2)), [np.sqrt(0.7) * lowering])
out = plan.propagate(np.diag([0, 1]), time=0.4)
```

Use `Lindblad.prepare` to construct a plan. It stores the drift and jumps using
quadratic storage per operator. Propagation applies a matrix-free exponential.
Accessing `plan.generator` explicitly materializes the dense generator using
quartic storage. The internal constructor arguments have changed.

The earlier dense implementation and QuTiP 5.3.1 agreed on 51 density matrices in driven, lossy
examples (dimensions 2, 3 and 5). Max element error: **1.09e-13**.
See the [receipt](profile/qutip-lindblad-parity.json) and executable
`scripts/check_qutip_lindblad.py`. This does not cover time-dependent
generators or larger sparse systems.
