# Method

How a simulation is solved. The model (components, couplings, quantum noise) is described in
[accuracy.md](accuracy.md); this page is about the linear algebra.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <img src="assets/architecture.svg" alt="Setup, build, solve with the native C++ kernel, JAX or a GPU, results; gradients flow back" width="100%">
</picture>

1. **Setup.** A `Setup` is a graph of optical components (lasers, mirrors, beamsplitters,
   squeezers, detectors, suspended masses) connected by spaces.
2. **Build.** `run_build_step` turns the graph into the sparse carrier, signal and noise
   systems. It runs in NumPy and takes about 10 ms for aLIGO or Voyager.
3. **Solve.** `simulate` picks an engine per call. On a CPU the native kernel solves a plain
   call directly, and under `jit`, `grad` or `vmap` it runs as one callback per pass. The JAX
   engine takes over on a GPU, for forward-mode and higher derivatives, and for anything the
   kernel does not cover. Every engine runs the same steps: a dense, refined carrier solve,
   the optical matrix entries, a static-pattern sparse LU that is factored once per frequency
   and reused for the signal, noise and adjoint solves.
4. **Gradients.** The reverse pass is the adjoint of those steps, registered as a custom VJP,
   so a gradient costs about one more solve with the factors already at hand.

The engines and what selects them:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-detailed-dark.svg">
  <img src="assets/architecture-detailed.svg" alt="A setup is built with NumPy into system arrays; simulate picks the native C++ kernel, the JAX engine or the NumPy host engine; outputs are carrier, signal and noise; gradients return through one reverse pass" width="100%">
</picture>

## The JAX engine

Same model, different schedule. Per setup and evaluation:

1. **Grouped component evaluation.** differometor evaluates
   `vmap(lambda i, x: lax.switch(i, FUNCTIONS, x))` with a *batched* function index. That
   lowers to all 19 component branches for every matrix entry and every frequency, plus a
   select. Here the function indices are build-time constants, so each component function
   runs only on its own entries. Entries that do not read a swept parameter are evaluated
   once, not 50 times. For topology 1491006541 this is 24,823 evaluations instead of
   632,700.
2. **Sparse [A | b].** The signal matrix is held as static entries plus ~1.8k dynamic
   entries per frequency. Carrier scaling and sideband conjugation are applied per entry,
   so no dense `(50, 765, 766)` matrix is rebuilt.
3. **Exact unit-pivot elimination.** Every interferometer row has a static unit diagonal.
   A maximal set E of mutually uncoupled rows (all source rows and many propagation rows)
   has `A_EE = I`. It is eliminated without any division:
   `S = A_KK − A_KE A_EK`, `x_E = b_E − A_EK x_K`. The adjoint is handled the same way. The
   system shrinks from 765 to 396 unknowns (space modulation) and from 696 to 387
   (amplitude/frequency).
4. **Static-pattern sparse LU with a dense root.** A minimum-degree order and the exact
   symbolic fill are computed once per topology. The numeric phase is level-scheduled:
   one gather-only pass per level, with no custom calls and no data-dependent control flow.
   The trailing block that fill makes completely dense gets a partially pivoted dense LU.
   On GPU each level is one elementwise pass over all slots; on CPU it is a compact gather.
5. **One factorisation, three solves.** The same factors serve the adjoint
   detector-weight solve (`S^H`), the signal solve and the noise-covariance solve. The
   covariance solve is stacked with the signal right-hand side. The amplitude- and
   frequency-modulation setups share one factorisation when a build-time guard finds
   identical structure and bitwise-identical S. Otherwise each is factorised separately.
6. **Sparse implicit differentiation.** Each core solve is a `lax.custom_linear_solve`
   with the sparse matvec of S, so reverse mode produces cotangents only at the dynamic
   entries. It never forms dense N×N outer products per frequency.
7. **Float64 views for all complex indexing.** XLA:GPU serialises scatters of elements
   wider than 64 bits. Every complex gather and scatter (including autodiff transposes) is
   done on a `(re, im)` float64 view.
8. **Iterative refinement.** The carrier solve and the signal and noise solves are refined
   on a double-double (compensated) residual until no component moves by more than a unit
   roundoff, with the LU of the carrier system and the factors of S as the inner solvers.
   Both are wrapped so that the gradient also goes through refined solves
   ([accuracy.md](accuracy.md)).

The only fallback is the dense LU. `health.screen` measures the static-pivot backward error
(gate 1e-12) and the pivot growth (gate 1e8) at random, saturated and caller-supplied
points. A failing topology gets `kind="dense"`. Of 35 screened topologies, one was
flagged (2140138500, growth 6.9e9). Because refinement is applied at every evaluated point,
even that topology stays at reference accuracy without the fallback.

## Engines of the dfbench integration

Engines:

| `kind` | what | when |
|---|---|---|
| `"root"` (default) | static-pattern sparse LU of the Schur system with a dense, partially pivoted root block | always, unless the health screen flags the topology |
| `"dense"` | dense partially pivoted LU of the Schur system | the fallback; slower (CPU batch 8: 4.0 s vs 0.33 s) |
| `"auto"` | runs `difo.health.screen` (≈3 min on CPU) and picks `"dense"` if it fails | when you want the build-time check |

Both kinds refine the carrier solve (`carrier_refine=3`) and the signal system
(`core_refine=2`) on a compensated residual until settled, including the transposed solves
of implicit differentiation. `core_refine=1` (one float64 step per Schur-core solve) and `0`
are faster and less accurate.

### Experimental round-3 engines

`engine="r3-..."` selects opt-in speed variants (wider dense root, scanned levels,
explicit inverse, and others). They pass the same parity tests on CPU but have not been
measured on a GPU yet, so v1 stays the default. See [docs/round3.md](round3.md) for the
variants, the CPU evidence and the H100 benchmark command (`scripts/bench_round3.py`).
