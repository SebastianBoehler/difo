# Paper outline (arXiv preprint, then Computer Physics Communications: Computer Programs in Physics)

Working title: **difo: exact, differentiable frequency-domain simulation of laser
interferometers with a refined sparse solver**

Target: CPC "Computer Programs in Physics" (CPiP) full article (new version of nothing; a new
program). arXiv categories: `physics.comp-ph` (primary), `gr-qc`, `physics.optics`.
Length target: 12–16 pages in the Elsevier preprint layout plus the program summary.

## CPC program summary (fields as best known; **verify against the official guide**)

The guide (sciencedirect.com/journal/computer-physics-communications/publish/guide-for-authors)
returned 403 to automated fetches; open it in a browser and copy the current field list.

| field | draft |
|---|---|
| Program title | difo |
| CPC Library link to program files | (assigned by the journal) |
| Developer's repository link | the *new* public repository (see embargo-audit §4); Zenodo DOI of the tagged release |
| Code Ocean capsule | optional (verify whether CPC still offers it) |
| Licensing provisions | MIT |
| Programming language | Python 3.11–3.13, C++17 (native kernel); optional JAX |
| Supplementary material | benchmark and accuracy scripts, raw JSON |
| Nature of problem | Steady-state carrier fields, audio-sideband transfer functions and quantum noise of plane-wave laser interferometers with radiation-pressure coupling, and their derivatives with respect to all design parameters, for design optimisation of gravitational-wave detectors. |
| Solution method | Sparse complex linear systems per signal frequency. Static-pattern sparse LU with exact unit-pivot elimination, one factorisation reused for signal, noise and adjoint solves. Componentwise iterative refinement on double-double (Dot2) residuals to the correctly rounded solution. Reverse-mode gradients by the adjoint method. Native C++ kernel (multithreaded over frequencies and designs) and a JAX engine (jit/vmap/grad, GPU). |
| Additional comments including restrictions and unusual features | Plane waves only (no higher-order spatial modes, no RF modulation or control loops). Model checked entry by entry against Finesse 3. Optical model derived from Differometor (MIT). |
| (verify) Journal reference of previous version / Does the new version supersede … | not applicable (new program) |

## Sections

1. **Introduction.** Design optimisation of GW detectors needs many evaluations and
   gradients. Existing tools are either broad but non-differentiable (Finesse 3, Optickle) or
   differentiable but dense, memory-hungry and inexact near dark ports (differometor 0.0.5).
   Contributions: (i) a solver that returns the correctly rounded solution of the float64
   system at near-solve cost; (ii) an adjoint gradient at ≈ 1–2.5× a forward solve,
   independent of the parameter count; (iii) a model reconciled with Finesse 3 (four documented
   departures of differometor 0.0.5 corrected); (iv) measured speed, memory, accuracy and
   scaling; (v) a public design application.
2. **Physics model.** Components, conventions, carrier/signal/noise systems, quantum noise
   with squeezing and balanced homodyne. Table: the four differences C1–C4 from differometor
   and their output sizes (`docs/accuracy.md`). Validation strategy: printed outputs, matrices
   in extended precision, entry-by-entry.
3. **Numerical method.** Exact unit-pivot Schur reduction; static symbolic analysis, level
   schedule, dense root; reuse of factors across signal, noise and adjoint solves; why plain LU
   fails at dark ports (normwise vs componentwise error, error ≈ u/r); componentwise
   refinement with Dot2 residuals and adaptive stopping; ill-conditioned outputs and the
   one-ulp conditioning yardstick.
4. **Gradients.** Adjoint of the refined solves; custom VJP for JAX; NumPy loss interface
   with output cotangents; cost model.
5. **Implementation.** Package layout; engines and selection (native kernel, NumPy, JAX/GPU);
   no-JAX core install; drop-in API compatibility with differometor; tests (recorded truths,
   Finesse comparisons, standalone import).
6. **Validation and accuracy.** Per-engine error against truth (aLIGO, Voyager, FP, Michelson,
   recycled Michelson, laser-noise modes); three tools against the same truth; dark-port probe.
7. **Performance.** First result, warm evaluation, gradient, batch throughput, memory, install
   footprint; threads; 100 vs 1000 f; scaling with system size (chain); GPU (if measured).
8. **Application.** aLIGO signal-recycling retuning across bands; tool comparison at matched
   protocol; envelope figure; validation of optima in Finesse 3.
9. **Limitations and outlook.** Plane-wave scope; first-order reverse mode on the host; static
   pivots below ~10 Hz on some systems (state generically, without challenge evidence); GPU
   coverage.
10. **Availability, reproducibility.** Repository, DOI, exact commands, raw data.

## Figures and tables mapped to data

| # | content | data / script | status |
|---|---|---|---|
| F1 | architecture: setup → build → engines → outputs, gradients back | `docs/assets/architecture.svg` (`scripts/make_architecture.py`) | have; replace the `setups.uifo(3)` example in the detailed variant |
| F2 | speed against differometor and Finesse (warm, gradient, batch, first result) for aLIGO and Voyager | `docs/benchmarks.md` public rows; raw `compare.json` (untracked) | rerun on a quiet machine; export public rows |
| F3 | accuracy against extended precision per tool and setup (log bars) | `docs/accuracy.md` tables (`scripts/accuracy_matrix.py`, `accuracy_competitors.py`) | have |
| F4 | relative error against dark-port ratio r: differometor ∝ u/r, difo flat | `data/darkport_probe_aligo.jsonl` (`scripts/darkport_probe.py`) | pilot; extend to r ≈ 1e-16 and add Finesse KLU |
| F5 | time per value+gradient against unknowns (chain N = 1…128): difo, differometor, Finesse | `data/scaling_chain_*.jsonl` (`scripts/scaling_chain.py`) | pilot; add Finesse and repeats |
| F6 | gradient cost against parameter count: adjoint flat, FD linear | chain + aLIGO/Voyager rows | derive |
| F7 | application: optimized ASD per band and envelope; best-so-far against wall clock per tool | `data/app_detuned_sr_*.json` (`scripts/app_detuned_sr.py`) | pilot (1 band); scaled run needed |
| T1 | model differences C1–C4 | `docs/accuracy.md` | have |
| T2 | headline benchmark table (README) | `docs/benchmarks.md` | rerun |
| T3 | install footprint and dependencies | `docs/benchmarks.md` | have |

No figure or table may use the dfbench objective, challenge seeds, A100/H100 numbers from
challenge workloads or the round-3 material (embargo-audit §1–3).

## Disclosure of AI use (draft; check against Elsevier's policy at submission)

Elsevier asks authors to disclose generative-AI use in the writing process in a separate
statement placed before the references. Policy text to verify:
"Declaration of generative AI and AI-assisted technologies in the writing process".
Software development is not covered by that statement, but the code history makes the use
visible, so disclose it too:

> During the preparation of this work the author used AI coding and writing assistants
> (Anthropic Claude models, run through agentic coding tools) to implement and test parts of
> the software, to run and summarise benchmarks, and to edit the text. The author designed
> the methods, reviewed and verified the code, results and text, and takes full
> responsibility for the content of the publication.

Name the tools accurately at submission time (model family and tool), and state that all
numbers come from scripts in the repository rather than from model output.

## Other pre-submission items

* Authorship and attribution: differometor (Artificial Scientist Lab) is the origin of the
  model code. Cite it prominently and keep `NOTICE`. Consider contacting its authors before
  posting, given the C1–C4 corrections to their model.
* Name check: `difo` is not taken on PyPI (HTTP 404 on 2026-11-26). The package is not
  published yet and must not be published before the owner decides.
* Archive: tag a release, deposit it on Zenodo (DOI in the paper), include raw benchmark JSON.
