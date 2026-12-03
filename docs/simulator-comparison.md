# Optical simulator capabilities

The table follows the native-support categories in Table I of the esQueranto paper.
The ten comparison rows reproduce the paper's classifications. The Difo row
is our addition, based on the frequency-domain solver and the separately documented experimental spatial and Fock modules. This is not a benchmark table.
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
| **difo** | **Frequency-domain interferometry, experimental quantum optics** | ◐³ | — | ✓ | ◐³ | ◐⁵ | ◐² | — | ✓ | ✓⁴ |

¹ Loss depends on the model. Quantum-state simulators can represent a photon-loss
channel, classical wave simulators can model attenuation or absorption, and
frequency-domain interferometer simulators such as difo model lossy optical transfer.

² [Scalar structured optics](spatial-parity.md): seeded HG lens trains,
mismatch and misalignment operators, port-network carrier fields, mapped cavities,
and weighted detection. Finesse comparisons cover specific fixtures, not a fully
auto-traced general interferometer. This is not vectorial propagation.

³ [Few-photon optics](fock.md): fixed photon-number sectors, passive evolution,
photon counting, heralding, vacuum loss and independent Gaussian phase diffusion.
The loss check includes quantum loss in this module and classical attenuation in
the interferometer model. Coherent and squeezed-vacuum sources have a
finite-cutoff preparation API. Small mixed-state circuits compose single-
and two-mode squeezing, passive optics, loss, dephasing and counting.
General circuit compilation and automated spatial-quantum transport remain
unsupported. Gaussian beam tracing does not
constitute a Gaussian **quantum-state** representation.

⁴ The frequency-domain JAX solver and prepared passive Fock evolution are
differentiable. The spatial port-network and lens-tracing APIs are NumPy paths.

⁵ [Open-system dynamics](fock.md#open-system-dynamics): finite Kraus channels
and small time-independent Lindblad systems. No time-dependent or sparse solver.

[Full-coverage roadmap and criteria](simulator-roadmap.md).

The performance comparison measures difo, Differometor 0.0.5 and Finesse 3.0.2
on matched interferometer workloads. It includes aLIGO and Voyager timings,
memory use and numerical accuracy. [Benchmark results and method](benchmarks.md)
