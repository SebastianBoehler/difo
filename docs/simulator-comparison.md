# Optical simulator capabilities

The table follows the native-support categories in Table I of the esQueranto paper.
The ten comparison rows reproduce the paper's classifications. The difo row is
based on its documented frequency-domain model, JAX interface and experimental spatial module.
[Armezzani et al. (2026), Table I](https://arxiv.org/html/2610.00750v1) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ·
[difo model](accuracy.md) · [difo JAX interface](host.md)

✓ indicates native support, ◐ limited support, and — no native support in this comparison.
**Fock** means a photon-number representation. **Gaussian** refers to a quantum-state
representation. **Structured** refers to structured-light propagation and
**Vectorial** to vectorial classical wave propagation. **Freq. IFO** means
frequency-domain interferometry. **AD** means automatic differentiation.

| Simulator | Main application | Fock | Gaussian | Loss¹ | Dephasing | Open-system dynamics | Structured | Vectorial | Freq. IFO | AD |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| esQueranto | Structured quantum light | ✓ | — | ✓ | ✓ | — | ✓ | — | — | ✓ |
| MrMustard | Photonic quantum optics | ✓ | ✓ | ✓ | ✓ | — | — | — | — | ✓ |
| Piquasso | Photonic quantum computing | ✓ | ✓ | ✓ | — | — | — | — | — | ✓ |
| Perceval | Photonic quantum computing | ✓ | — | ✓ | — | — | — | — | — | — |
| Strawberry Fields | Photonic quantum computing | ✓ | ✓ | ✓ | — | — | — | — | — | ✓ |
| QuTiP | Open quantum systems | ✓ | — | ✓ | ✓ | ✓ | — | — | — | ✓ |
| XLuminA | Super-resolution microscopy | — | — | ✓ | — | — | ✓ | ✓ | — | ✓ |
| Chromatix | Microscopy and holography | — | — | ✓ | — | — | ✓ | ✓ | — | ✓ |
| Finesse | Gravitational-wave detectors | — | — | ✓ | — | — | ✓ | — | ✓ | — |
| Differometor | Gravitational-wave detectors | — | — | ✓ | — | — | — | — | ✓ | ✓ |
| **difo** | **Gravitational-wave detectors** | — | — | ✓ | — | — | ◐² | — | ✓ | ✓ |

¹ Loss depends on the model. Quantum-state simulators can represent a photon-loss
channel, classical wave simulators can model attenuation or absorption, and
frequency-domain interferometer simulators such as difo model lossy optical transfer.

² [Experimental scalar HG mode tools](spatial.md) cover field evaluation,
propagation, waist mismatch, paraxial misalignment, one two-mirror cavity,
sampled screens and weighted detector beats. [Parity gaps and matched
benchmarks](spatial-parity.md). General optical-graph HOM support and
polarization are still missing. A scalar Gaussian beam envelope is not a
Gaussian **quantum-state** representation. The other classifications above
are the paper's taxonomy, not an independent end-to-end feature audit.

The performance comparison measures difo, Differometor 0.0.5 and Finesse 3.0.2
on matched interferometer workloads. It includes aLIGO and Voyager timings,
memory use and numerical accuracy. [Benchmark results and method](benchmarks.md)
