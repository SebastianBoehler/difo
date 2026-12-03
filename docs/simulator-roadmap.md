# Roadmap to full simulator-table coverage

The goal is for Difo to cover **all nine capabilities** in the
[paper-based simulator comparison](simulator-comparison.md) through
documented, interoperable APIs. It does not mean cloning every reference
tool or achieving comparable speed on dissimilar workloads.

## What earns a check

1. A documented public API with an executable example and explicit units,
   conventions and validity limits.
2. Independent analytic tests and a version-pinned reference comparison on
   representative configurations, with numerical tolerances declared.
3. Composition tests for adjacent features, such as loss after squeezing
   and detecting a spatially propagated quantum state.
4. Scaling measurements on comparable workloads, including accuracy,
   retained probability or discretization convergence where relevant.
5. Tests in an appropriate CI job. Partial implementations keep ◐.

| Capability | Current scope | Next gate before treating the category as complete |
| --- | --- | --- |
| Photon-number / Fock representation | Fixed and global-cutoff small Fock spaces, exact passive kets, finite-cutoff source preparation, single-/two-mode in-circuit squeezing, density channels and heralding | Compose squeezed sources and loss in reusable circuits, expand measurement and state preparation, and reproduce the paper’s nonlinear heralding workflows with cutoff convergence |
| Gaussian quantum states | Not implemented | Symplectic means/covariances for multimode Gaussian states, displacement, squeezing, loss and homodyne; test conversions on overlapping few-photon examples against Piquasso or MrMustard |
| Loss | Classical lossy transfer and binomial quantum pure loss | Verify distributed losses composed with sources, Gaussian loss and inefficient detectors; preserve normalization or report missing weight |
| Dephasing | Independent Gaussian phase diffusion and finite density channels | Correlated phase noise, differentiated channel parameters, and a reproduced phase-estimation workflow |
| Open-system dynamics | Finite Kraus maps and small constant Lindblad generators | Time-dependent Hamiltonians and dissipators, sparse solving and integration; compare against QuTiP on driven and dissipative systems |
| Structured light | Scalar HG tracing, mode mixing, mirrors/maps and seeded lenses | Automatic basis propagation across branched interferometers, LG/radial bases and quantum-state transport; reproduce a structured-photon interference workflow |
| Vectorial classical waves | Not implemented | Jones/polarization components first, then transversality-aware vector diffraction and nonparaxial propagation against Chromatix or XLuminA; Jones matrices alone do not close this category |
| Frequency-domain interferometry | Existing carrier, signal, and noise solver; separate scalar HOM path | Bring higher-order modes into the full setup and RF sideband/noise solver; verify complex fields and spectra in multiple Finesse networks |
| Automatic differentiation | Existing frequency-domain JAX solver and prepared passive Fock evolution | End-to-end differentiable mixed-state, Gaussian and structured/vector paths with gradients checked against finite differences and reference calculations |

## Dependency order

1. **Quantum circuit core:** extend the implemented squeezed and mixed-state gates into reusable
   circuits with richer sources, detection and benchmark cases.
2. **Gaussian backend:** separate phase-space representation sharing mode
   labels, parameter semantics and measurement vocabulary with Fock.
3. **Structured/vector waves:** add transferable mode and polarization
   bases. Bridge them into quantum and interferometer circuits only after
   testing their coordinate conventions.
4. **Open-system scale and gradients:** add time dependence, sparse
   solvers, channel differentiation and system-level benchmark fixtures.

Reference tools establish correctness for individual capabilities. They are
not a single performance target, and optional engines should not raise the
install cost for the interferometer-only use case.
