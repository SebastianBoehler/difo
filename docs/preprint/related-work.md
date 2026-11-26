# Related work

Links and bibliographic data were checked on 2026-11-26 (first pass; a literature refresh with
primary-source checks was added the same day, entries marked "added 2026-11-26") (arXiv API, Crossref, GitHub, PyPI,
project docs). The CPC guide for authors could not be loaded (Cloudflare 403); see outline.md.

## Frequency-domain interferometer simulators

* **Finesse 3.** <https://finesse.ifosim.org>. It solves the interferometer matrix with KLU
  from SuiteSparse. API docs, `finesse.simulations.sparse.KLU.KLUSolver`: "This extends the
  BaseSolver for using the KLU (Suitesparse) library for solving linear sparse systems of
  equations"
  (<https://finesse.ifosim.org/docs/latest/api/finesse.simulations.sparse.KLU.html>).
  The cmatrix module "Sparse matrix objects with factorisation and solving routines performed
  via KLU" (<https://finesse.ifosim.org/docs/latest/api/finesse.cymath.cmatrix.html>).
  Cite via Zenodo concept DOI 10.5281/zenodo.821363
  (<https://finesse.ifosim.org/docs/latest/about/how_to_cite.html>). PyPI current is **3.0.3**;
  our benchmarks used 3.0.2.
  Background: Freise et al., "Frequency domain interferometer simulation with higher-order
  spatial modes", CQG 21 (2004) S1067, doi:10.1088/0264-9381/21/5/102, arXiv:gr-qc/0309012;
  Brown et al., "Pykat", SoftwareX 12 (2020) 100613, doi:10.1016/j.softx.2020.100613,
  arXiv:2004.06270; Bond, Brown, Freise, Strain, "Interferometer techniques for
  gravitational-wave detection", Living Rev. Relativ. 19, 3 (2016),
  doi:10.1007/s41114-016-0002-8, arXiv:0909.3661.
* **Differometor.** <https://github.com/artificial-scientist-lab/Differometor>: "a
  differentiable frequency domain interferometer simulator" in JAX, modelled on Finesse;
  plane waves, quantum noise, optomechanics. Its README gives a software citation (Klimesch,
  Drori, Adhikari, Krenn, "Differometor: A Differentiable Interferometer Simulator for the
  Computational Design of Gravitational Wave Detectors", v0.0.6, 2026). PyPI current is
  **0.0.6**; difo derives from and benchmarks **0.0.5**. Use case: Krenn, Drori, Adhikari,
  "Digital Discovery of interferometric Gravitational Wave Detectors", Phys. Rev. X 15,
  021012 (2025), doi:10.1103/PhysRevX.15.021012, arXiv:2312.04258.
* **Optickle.** <https://github.com/Optickle/Optickle>: "MATLAB based, frequency domain,
  quantum-opto-mechanics simulation of optical interferometers", with mechanics included
  "only as far as is necessary to include radiation pressure effects".
* **MIST** (Modal Interferometer Simulation Tool). MATLAB, Hermite–Gauss modal basis, GPLv3,
  <https://sourceforge.net/projects/optics-mist/>. G. Vajente, CQG 30, 075014 (2013),
  doi:10.1088/0264-9381/30/7/075014.
* **pygwinc** (noise budgets, not a field solver): <https://git.ligo.org/gwinc/pygwinc>,
  PyPI `gwinc`.
* Physics of the application: Buonanno & Chen, Phys. Rev. D 64, 042006 (2001),
  doi:10.1103/PhysRevD.64.042006, arXiv:gr-qc/0102012.

* (added 2026-11-26) **Finesse 3 release history.** PyPI and GitLab tags give the dates:
  3.0b1 2026-01-09, 3.0rc1 2026-06-02, **3.0.0 2026-06-12** (the changelog header says
  2026-06-10), 3.0.1 2026-08-25, 3.0.2 2026-08-26, **3.0.3 2026-11-24**. CHANGELOG for 3.0.0:
  "This is the first stable release of Finesse 3.0"
  (<https://gitlab.com/ifosim/finesse/finesse3/-/raw/3.0.3/CHANGELOG.rst>). A VU Amsterdam
  news item dated 15 June 2026 announces the release and says "Finesse3 is considerably faster
  than version 2"
  (<https://vu.nl/en/news/2026/vu-nikhef-team-launches-new-software-package-for-designing-interferometers>).
  We found no Finesse 3 software paper on arXiv or Crossref. Zenodo (concept DOI
  10.5281/zenodo.821363) is still the citation the docs ask for. *Relevance:* say "Finesse
  3.0.2 (Aug 2026)" for the benchmarks and give the date the first stable release came out.
* (added 2026-11-26) **Finesse 3.0.3 (2026-11-24) changes that bear on our reconciliation.**
  The 3.0.2→3.0.3 diff touches `cymath/cmatrix.pyx`. The solver stays KLU; there is no new
  algorithm. The changelog lists these fixes:
  (a) "Strain signals are now used internally in units of a new `h_scale` constant (default
  `1e-12`) … The strain couplings of a space previously added very large elements to the
  signal matrix, which reduced the accuracy of signal and quantum noise results … This fixes
  issue 371."
  (b) "Fixed the four quantum noise demod detectors overcounting HOM vacuum."
  (c) "Fixed sign of the LO phase for QuantumBHD."
  (d) A `pd1` demodulated at `fsig` "conjugated the upper signal sideband instead of the
  carrier".
  (e) `KLUMatrix.zgemv` renamed to `ztgemv`, because it computes `A^T x`, with "no numerical
  results change".
  (f) Angular-coupling sign and cos(α) fixes for mirror and beamsplitter.
  *Relevance:* (a) is a documented accuracy loss in Finesse caused by matrix scaling, which
  Finesse fixed by rescaling, not by refinement. It is a useful comparison for our dark-port
  argument. (c) and (d) may change BHD and demodulated outputs, so the entry-by-entry
  reconciliation done against 3.0.2 should be rerun against 3.0.3 before submission.
  Finesse 3 still has no autodiff or GPU path. Neither the changelog nor the API docs mention
  one; this is an absence of evidence.
* (added 2026-11-26) **Differometor release history** (PyPI and GitHub releases):
  0.0.1 2025-05-16/18, 0.0.2 2025-08-26 (UIFO examples), 0.0.3 2026-02-02 (frequency
  sampling, bug fixes), 0.0.4 2026-02-09 (plotly setup visualisation), **0.0.5 2026-04-27**
  ("introdues an optional signal flooring that can prevent nan values in optimizations with
  weak signals"), **0.0.6 2026-08-20** ("extends orientation options in the setup
  visualization module"). The repository is MIT-licensed. The README BibTeX is
  `@software{differometor2025github, …, version = {0.0.6}, year = {2026}}` with authors
  Klimesch, Drori, Adhikari, Krenn. arXiv full-text search for "differometor" returns 0 hits,
  so there is no Differometor software paper on arXiv as of today. *Relevance:* 0.0.6 changes
  only visualisation, so solver results from 0.0.5 and 0.0.6 should be the same. Check this
  once by rerunning one accuracy case on 0.0.6 rather than assuming it. Cite the 0.0.6 software
  record and state that the benchmarks used 0.0.5.
* (added 2026-11-26) **dfbench / Differometor-Benchmark.**
  <https://github.com/artificial-scientist-lab/Differometor-Benchmark> (MIT), PyPI `dfbench`
  0.1.0 2026-05-15 … 0.3.3 2026-08-19, "A Black-Box Optimization Framework for
  JAX-Differentiable Gravitational Wave Detector Discovery". README: "The problems are
  JAX-based and differentiable up to second order", with `vmap_value_and_grad`,
  `vmap_hessian` and similar helpers. *Relevance:* this is the standard optimiser-benchmark
  harness on differometor. A difo backend or comparison would show drop-in use, and the README
  confirms that batching (vmap) is a feature users of the reference already rely on.

* (added 2026-11-26) **Concurrent public differometor speed-ups (START Hack Munich 2026, Feyer
  "Faster Physics" challenge, 18–22 Nov 2026; MIT).** Base task: make differometor faster "while
  preserving its physical predictions and gradients" on a saved 3×3 UIFO setup, 101 frequencies,
  193 parameters (<https://github.com/feyerlabs/start-hack-munich-2026>). Forks (GitHub API
  creation dates checked 2026-11-26):
  <https://github.com/mpb700/start-hack-munich-2026-feyer> (created 2026-11-20; README "Differometor,
  about 300× faster", 1st place in the challenge; single pivot sequence for all frequencies in a C
  kernel), <https://github.com/akshat-bhat/faster-differometor> (2026-11-22; one step of iterative
  refinement, 80-bit-residual check, BHD error of differometor "2.1e-6 … ours 5e-13"),
  <https://github.com/pochndai/start-hack-munich-2026-MICRODUCK>,
  <https://github.com/oenderg/differometor-faster-physics>,
  <https://github.com/YuechenWang331/START_Hack_Munich_2026_Feyer_Faster_Physics>.
  *Relevance:* dated public disclosures of sparse LU, factor-reusing adjoints, refinement and
  measured differometor accuracy loss. Cite as concurrent independent work (owner to confirm no
  author overlap). This private file may name them; the public candidate does not need to.

## Differentiable design in optics and gravitational-wave detection

* dLux (JAX differentiable optics, imaging): Desdoigts et al., JATIS 9(2) 028007 (2023),
  doi:10.1117/1.JATIS.9.2.028007, arXiv:2406.08703; part II, Open J. Astrophys. 9 (2026),
  doi:10.33232/001c.172540, arXiv:2406.08704.
* Ruiz-Gonzalez et al., "Neural surrogates for designing gravitational wave detectors",
  arXiv:2511.19364: a differentiable *surrogate* of Finesse. This is the closest alternative
  route to gradients, and the paper should contrast exact adjoints with learned surrogates.
* Schillings & Erdmann, CQG 42, 065025 (2025), arXiv:2411.03251: gradient-based
  seismometer placement at the Einstein Telescope, not optics.
* Dorigo et al., arXiv:2603.26613: co-design with a differentiable gwinc on a LIGO-like toy.

* (added 2026-11-26) **Ruiz-Gonzalez et al., now published.** C. Ruiz-Gonzalez, S. Arlt,
  S. Lehner, A. Berzins, Y. Drori, R. X. Adhikari, J. Brandstetter, M. Krenn, "Neural
  surrogates for designing gravitational wave detectors", *Mach. Learn.: Sci. Technol.* 7(5),
  055010 (2026), doi:10.1088/2632-2153/ae9de9 (Crossref, issued 2026-09-11);
  arXiv:2511.19364 (v1 2025-11-24). Abstract: "we train a neural network to surrogate the
  gravitational wave physics simulator Finesse … Assisted by auto-differentiation and GPU
  parallelism, our method proposes high-quality experiments much faster than direct
  optimization. Solutions that our algorithm finds within hours outperform designs that take
  five days for the optimizer to reach." *Relevance:* cite the journal version. Its motivation
  is that "CPU-based simulators" are a "major limitation", which is the bottleneck difo
  removes with exact gradients and no surrogate error.
* (added 2026-11-26) **Feng et al., ADAPT for Science.** Z. Feng, Y. Ni, J. Liu, L. Liu,
  D. Dou, K. Feng, "ADAPT for Science: A Multi-Agent System for Self-Evolving Scientific
  Optimization", arXiv:2610.30851 (2026-10-22). Abstract: "We evaluate ADAPT on the design of
  gravitational wave detectors using a differentiable physics simulator and eight unseen
  detector topologies … reducing loss by 54.9% relative to the best classical optimizer". The
  full text uses the "size-three UIFO representation" and "a four-hour budget on one H100 GPU"
  per target. It does not name the simulator, and it does not discuss simulator speed or
  accuracy. *Relevance:* this is a 2026 LLM/agentic optimiser whose results are limited by the
  cost of each simulator call. It motivates fast exact gradients. It does not overlap with
  difo.
* (added 2026-11-26) **"Urania" naming.** The MPL press release of 14 Apr 2025 says the group
  "has designed an AI-based algorithm called ›Urania‹ to design novel interferometric
  gravitational wave detectors"
  (<https://mpl.mpg.de/news/article/ai-finds-new-ways-to-observe-the-most-extreme-events-in-the-universe>).
  The PRX abstract (arXiv:2312.04258, journal_ref "Phys. Rev. X 15, 021012 (2025)", published
  2025-04-11) does not use the name. It describes the "Gravitational Wave Detector Zoo" with
  "more than 50 superior solutions". *Relevance:* use "Urania" only with the press-release
  citation. The Zoo is a natural source of test designs.
* (added 2026-11-26) **Lanchares et al., IfoScout.** D. Lanchares, L. Mornas, L. Toffolatti,
  P. Vischia, "Co-design of ground-based gravitational wave detector networks",
  arXiv:2607.27254 (v1 2026-07-28, v2 2026-10-14). Abstract: "we optimize the internal detector
  parameters related to cavity stability … by means of differential programming (DP)". The
  model is a toy, with no field solver. *Relevance:* this is differentiable-programming
  co-design in the same community, at a much lower level of physical detail. It does not
  overlap.
* (added 2026-11-26) **Armezzani et al., esQueranto.** M. Armezzani, T. Jaouni, P. Lindgren,
  S. Arlt, M. Krenn, X. Gu, "esQueranto: Differentiable Structured Quantum Light for
  Automated Scientific Discovery", arXiv:2610.00750 (2026-09-30). Listing only. *Relevance:*
  the same lab building differentiable simulators for discovery in another optics domain. Cite
  at most in passing.
* (added 2026-11-26) **Searched, nothing found.** "GraviTune": no primary source anywhere.
  Treat it as non-existent unless a link turns up. Also searched: GitHub "differentiable
  interferometer", "interferometer simulator jax", "finesse jax", "optical cavity jax", and the
  arXiv abstract queries "JAX ∧ interferometer/cavity" and "interferometer ∧ differentiable".
  Differometor is the only public JAX interferometer field solver we found. No
  differentiable Optickle, SIS or FFT-optics JAX port of a GW interferometer exists on GitHub
  or arXiv as of today.

## Numerical building blocks

* KLU: Davis & Palamadai Natarajan, "Algorithm 907", ACM TOMS 37(3) (2010),
  doi:10.1145/1824801.1824814. It reuses the symbolic analysis across refactorisations with
  the same pattern, the circuit-simulation idea that difo's static-pattern LU shares.
* NICSLU: Chen, Wang, Yang, IEEE TCAD 32(2) 261–274 (2013), doi:10.1109/TCAD.2012.2217964:
  parallel sparse LU for circuit simulation with reuse of the symbolic phase.
* Accurate dot products: Ogita, Rump, Oishi, SIAM J. Sci. Comput. 26(6) 1955–1988 (2005),
  doi:10.1137/030601818.
* Iterative refinement: Carson & Higham, SIAM J. Sci. Comput. 40(2) A817–A847 (2018),
  doi:10.1137/17M1140819. Also cite Higham's *Accuracy and Stability of Numerical Algorithms*
  for componentwise error, after checking the edition.
* JAX: Bradbury et al., <http://github.com/jax-ml/jax> (README "Citing JAX", 2018).

* (added 2026-11-26) **Extra-precise iterative refinement.** J. Demmel, Y. Hida, W. Kahan,
  X. S. Li, S. Mukherjee, E. J. Riedy, "Error bounds from extra-precise iterative
  refinement", *ACM TOMS* 32(2) 325–351 (2006), doi:10.1145/1141885.1141894 (Crossref).
  *Relevance:* this is the closest numerical prior art for item (ii): refinement with residuals
  in extra precision, producing reliable *componentwise* error bounds (LAPACK `xGERFSX`). It
  must be cited, and our claim narrowed to applying it per solve inside a static-pattern
  sparse LU that sits in a differentiable simulator. The method itself is not ours.
* (added 2026-11-26) **XBLAS.** X. S. Li, J. W. Demmel, D. H. Bailey et al., "Design,
  implementation and testing of extended and mixed precision BLAS", *ACM TOMS* 28(2)
  152–205 (2002), doi:10.1145/567806.567808. *Relevance:* prior art for double-double
  residuals inside BLAS-level code.
* (added 2026-11-26) **Carson & Higham (2017).** E. Carson, N. J. Higham, "A new analysis of
  iterative refinement and its application to accurate solution of ill-conditioned sparse
  linear systems", *SIAM J. Sci. Comput.* 39(6) A2834–A2856 (2017),
  doi:10.1137/17M1122918. *Relevance:* refinement aimed specifically at ill-conditioned
  *sparse* systems. Cite it together with the 2018 paper already in the file.
* (added 2026-11-26) **Higham & Mary (2022).** N. J. Higham, T. Mary, "Mixed precision
  algorithms in numerical linear algebra", *Acta Numerica* 31, 347–414 (2022),
  doi:10.1017/S0962492922000022. *Relevance:* the standard survey for mixed and extra
  precision refinement. Higham's book is confirmed as the *second* edition, SIAM 2002,
  doi:10.1137/1.9780898718027.
* (added 2026-11-26) **No 2024–2026 work on componentwise refinement with double-double
  residuals.** arXiv title and abstract searches ("iterative refinement" ∧
  componentwise/double-double/compensated; author Carson; author Higham) found only
  mixed-precision work on least squares and GMRES-IR (e.g. Carson & Daužickaitė,
  arXiv:2405.18363, 2410.06319). None of it is on componentwise accuracy for complex sparse
  LU.
* (added 2026-11-26) **GPU sparse LU for circuits.** S. Peng, S. X.-D. Tan, "GLU3.0: Fast
  GPU-based Parallel Sparse LU Factorization for Circuit Simulation", *IEEE Design & Test*
  37(3) 78–90 (2020), doi:10.1109/MDAT.2020.2974910, arXiv:1908.00204. NVIDIA cuSOLVER docs:
  "cuSolverRf is deprecated and will be removed in a future major release. It is recommended
  migrating to … cuDSS"; cuSolverSp is likewise deprecated
  (<https://docs.nvidia.com/cuda/cusolver/index.html>). *Relevance:* this is the
  GPU-refactorisation lineage to contrast with our batched static-pattern LU. The deprecation
  matters for `jax.experimental.sparse.linalg.spsolve`, which is a QR solver on that stack (see
  below).
* (added 2026-11-26) **SuiteSparse.** The current release is v7.14.1 (2026-09-14) with KLU
  2.3.6 (GitHub releases, DrTimothyAldenDavis/SuiteSparse). *Relevance:* give the version for
  the KLU baselines.

## Sparse solvers and differentiable circuit simulators in JAX

* (added 2026-11-26) **klujax** (F. Laporte et al.), <https://github.com/flaport/klujax>,
  LGPL-2.1. PyPI release history runs 0.2.x (2024) to **0.5.3 (2026-11-06)**. README: "A
  sparse linear solver for JAX based on the efficient KLU algorithm"; "only available for CPU
  arrays with double precision". Since Feb–Mar 2026 (commits "added solve_with_symbol
  routines", 2026-02-10; "expose klu_refactor", 2026-03-09; released in 0.5.0, 2026-04-15) it
  provides `analyze` (symbolic, "depends only on the structure of the matrix"),
  `solve_with_symbol`, `factor`/`refactor`, `tsolve`, and `jit`/`vmap`. Source registers JVP
  rules ("`dx = A^-1 * (db - dA * x)` … reusing the symbolic factorization") and transpose
  rules, so `grad` through the solve is exact reverse mode. There is no iterative refinement
  and no GPU path. *Relevance:* **closest generic analogue.** It already offers
  KLU-with-reused-symbolic-analysis as a differentiable, vmappable JAX primitive. difo must
  not claim novelty for "reusable symbolic LU in JAX with exact gradients" as such.
* (added 2026-11-26) **SAX** (F. Laporte), <https://github.com/flaport/sax>, Apache-2.0,
  0.18.2 (2026-06-09): "S-parameter based frequency domain circuit simulations and
  optimizations using JAX". README: "KLU is the default circuit backend. Its solver package
  `klujax` is a required SAX dependency". *Relevance:* this is the structural twin of difo's
  problem. A network of S-matrices is solved as a sparse linear system per frequency, in JAX,
  with AD gradients, on CPU KLU. It has no refinement and no accuracy study. Photonic circuits
  rarely have the 1e-8–1e-15 dark-port dynamic range of GW interferometers.
* (added 2026-11-26) **Simphony** (BYU CamachoLab), <https://github.com/BYUCamachoLab/simphony>,
  MIT. PyPI 0.7.3 (2025-10-28) requires `sax<0.15.0` and `jax>=0.4.18`. Ploeg, Gunther,
  Camacho, *Comput. Sci. Eng.* 23, 65–74 (2021), doi:10.1109/MCSE.2020.3012099. *Relevance:*
  a photonic circuit simulator now built on SAX and JAX, so it inherits klujax. Same
  analogy as SAX.
* (added 2026-11-26) **Photontorch.** F. Laporte, J. Dambre, P. Bienstman, "Highly parallel
  simulation and optimization of photonic circuits in time and frequency domain based on the
  deep-learning framework PyTorch", *Sci. Rep.* 9, 5918 (2019),
  doi:10.1038/s41598-019-42408-2. Last PyPI release 0.4.1 (2021-02-13). *Relevance:* an early
  autograd and GPU-batched circuit simulator, now dormant.
* (added 2026-11-26) **jax.experimental.sparse.linalg.spsolve.** Docstring: "A sparse direct
  solver using QR factorization … Currently only the CUDA GPU backend is implemented, the CPU
  backend will fall back to scipy.sparse.linalg.spsolve. Neither the CPU nor the GPU
  implementation support batching with vmap." (JAX docs, latest; JAX 0.12.1, 2026-11-18).
  *Relevance:* this is why a JAX user cannot get batched, refactorising sparse LU from JAX
  itself, and the reason difo needs its own engine.
* (added 2026-11-26) **NVIDIA cuDSS.** PyPI `nvidia-cudss-cu12`: 0.6.0 2025-06-16,
  0.7.0 2025-10-01, 0.8.0 2026-06-02, **1.0.0 2026-10-22**. Release notes
  (<https://docs.nvidia.com/cuda/cudss/latest/release_notes.html>):
  * v0.6.0 "Enabled support for solving uniform batches (same sparsity pattern) of linear
    systems".
  * v0.8.0 "Introduced double-double type … CUDSS_R_64F_64F (now CUDSS_R_64F_MP2)".
  * v1.0.0 "Added support for iterative refinement for in-place solves" and "Added transpose
    and conjugate-transpose solves".

  The data-type docs describe CUDSS_R_64F_MP2 as "128-bit *real* double-double" and
  "experimental". The `CUDSS_CONFIG_IR_TOL` docs say refinement checks the *normwise*
  "relative residual norm … ||r||₂/||b||₂", and "for a uniform batch the convergence check is
  evaluated on a single system". *Relevance:* a vendor GPU solver now has same-pattern
  batching, refinement and a double-double type. Our differences must be stated precisely:
  per-system componentwise stopping, complex double-double (Dot2) residuals, a correctly
  rounded result, and adjoint integration. A cuDSS backend comparison is a likely reviewer
  request.
* (added 2026-11-26) **Spineax** (J. Viljoen), <https://github.com/johnviljoen/spineax>, MIT,
  PyPI 0.0.2–0.0.5 (July 2026). README: exposes "most features of cuDSS (as of 0.8.0) to JAX
  with zero-copy arrays and full FFI jit/vmap/grad integration", with a Lineax-based API.
  Cites Viljoen, Haffner, Peters, Tomizuka, Mehr, "Scaling Nonlinear Optimization: Many
  Problems One GPU", arXiv:2606.26341 (2026-06-24). *Relevance:* a differentiable, vmappable
  GPU sparse direct solver for JAX already exists (2026). difo's GPU batching claim must be
  about the interferometer engine, not about sparse solves in JAX.
* (added 2026-11-26) **Lineax.** J. Rader, T. Lyons, P. Kidger, "Lineax: unified linear
  solves and linear least-squares in JAX and Equinox", arXiv:2311.17283 (2023). Releases
  v0.1.0 2026-01-27 (adds LSMR, Normal) and v0.1.1 2026-05-01. Neither release adds a native
  sparse direct solver. *Relevance:* the general JAX linear-solve framework with
  implicit-function (adjoint) differentiation of solves. Cite it for "adjoint of a linear
  solve in JAX is standard".

## Prior CPC papers

Crossref searches restricted to Computer Physics Communications found no
gravitational-wave interferometer simulator. The nearest optics programs are Heurtel et al.,
CPC 291, 108848 (2023), doi:10.1016/j.cpc.2023.108848 (linear-optics simulation), and Mattar,
CPC 23, 1 (1981) (nonlinear Fabry–Pérot). This should be rechecked in ScienceDirect itself
before submission.

## Overlap risks from 2025–2026 work (added 2026-11-26)

1. **High: public third-party speed-up forks of differometor (GitHub forks created 20–22 Nov 2026 for the public START Hack Munich 2026 "Faster Physics" challenge set by Feyer, base repository <https://github.com/feyerlabs/start-hack-munich-2026>, created 2026-11-18; forks below).**
   Under MIT, these forks independently replace differometor's dense 751×751 JAX solve with
   host-side sparse LU and a hand-written adjoint that reuses the factors. They report
   first-run speedups of about 13× to about 300× over differometor on UIFO 3×3 and aLIGO
   workloads. Specific overlaps:
   * One fork factorises "all 101 systems … together with a single pivot sequence" in a C
     kernel, which is the static-pattern batched LU idea.
   * The same fork eliminates trivial unknowns ("200 of 751 unknowns").
   * Another fork adds "One step of iterative refinement" after finding "a plain sparse LU
     loses accuracy on some setups". It checks results against "mixed-precision iterative
     refinement (residuals in 80-bit extended precision)" and reports differometor errors on
     balanced-homodyne setups ("the original is 2.1e-6 off there and ours 5e-13").
   * A third fork reports "On an ill-conditioned test system (condition number 1e15), the
     original is 2e-5 away from the exact solution and this code 3e-11."

   These are not peer-reviewed and use normwise, not componentwise, refinement. Still, they
   are dated, public prior disclosures of sparse LU, adjoint reuse, refinement, measured
   accuracy loss in differometor, and speedups of 10–300× over it. *Action:* cite or
   acknowledge them as concurrent independent work, unless any are by the authors, in which
   case state that. Do not claim "first sparse/refined differentiable differometor
   replacement". The defensible novelty is componentwise Dot2 refinement to the correctly
   rounded result with a proof or measurement, the u/r error model, the Finesse
   reconciliation, the JAX/GPU engine, and the software package.
2. **High: klujax (0.5.0, Apr 2026) and SAX.** A KLU solver with reused symbolic analysis
   and `refactor`, exposed as a JAX primitive with exact JVP/transpose rules and vmap, and
   used as the default backend of a frequency-domain S-matrix circuit simulator. This removes
   any novelty for "symbolic-reuse sparse LU + exact adjoint gradients in JAX" in general. What
   it lacks: refinement, a GPU path, and an interferometer physics model.
3. **Medium: cuDSS 0.6–1.0 + Spineax.** Uniform-batch (same pattern) GPU sparse LU, built-in
   iterative refinement, an experimental real double-double type, transpose solves, and a
   JAX jit/vmap/grad binding. The GPU batching and "refinement on GPU" claims must be framed as
   per-system componentwise and complex, with correctly rounded output inside the simulator.
   Reviewers will ask for a comparison with cuDSS.
4. **Medium (numerical prior art): Demmel et al. 2006 / XBLAS / LAPACK xGERFSX.**
   Extra-precise refinement with componentwise error bounds is established. The novelty of
   (ii) is applying it, not the algorithm.
5. **Low–medium: Finesse 3.0.3 (2026-11-24).** No solver or autodiff change. It does
   document and fix an accuracy loss from large matrix entries (`h_scale`), and changes BHD
   LO phase and demod-detector outputs. Risk: reconciliation claims made against 3.0.2 may be
   challenged. *Action:* rerun the reconciliation on 3.0.3, or scope the claims explicitly to
   3.0.2.
6. **Low: ADAPT (arXiv:2610.30851), Ruiz-Gonzalez et al. (MLST 2026), dfbench.** These are
   users of a differentiable simulator or surrogates of Finesse. They make no solver claims and
   support the motivation.
7. **None found:** no differometor software paper, and no other JAX/GPU interferometer field
   solver on arXiv or GitHub. No Finesse autodiff or GPU work is visible in the changelog or
   docs. No "GraviTune".

## What is new, and what is not (revised 2026-11-26)

**Not new:**
* the physics model: Finesse's plane-wave, audio-sideband formalism, here in differometor's
  component code;
* sparse LU with a reused symbolic analysis, from circuit simulation (KLU, NICSLU, GLU). In
  JAX it is available with exact JVP/transpose rules and vmap in klujax, the backend of the
  S-matrix circuit simulator SAX;
* same-pattern batched GPU sparse LU with optional iterative refinement (cuDSS, with JAX
  bindings in Spineax);
* iterative refinement with extra-precise residuals and componentwise error bounds (Demmel
  et al. 2006; Carson & Higham 2017–2018);
* adjoint gradients of linear solves (Lineax, klujax);
* JAX differentiability of interferometer models (differometor).

Independent public forks of differometor (November 2026) have also replaced its dense solve
with sparse LU and a factor-reusing adjoint, and report large speedups and accuracy gains over
it.

**New, as far as these searches show:**
* All of the above combined in one documented interferometer simulator, with a precise
  accuracy claim. Every solve is refined *componentwise*, with double-double (Dot2) complex
  residuals, until it reaches the correctly rounded float64 solution. Vendor refinement checks
  a normwise residual on one representative system of a batch.
* An explanation and measurement of the reference simulator's dark-port error, ∝ u/r with
  r the ratio of dark-port to largest carrier amplitude, which the refinement removes.
* Exact adjoint gradients at 1–2.5 forward solves, independent of the parameter count.
* A native C++ kernel and a JAX engine (jit/vmap/GPU) that share one static-pattern LU across
  frequencies and designs.
* Reconciliation with Finesse 3 entry by entry, documenting four departures in differometor
  0.0.5.

The contribution is engineering and numerical accuracy, not a new physical model or a new
linear-algebra algorithm. Comparisons with Finesse cover only the plane-wave subset. Finesse
models far more: higher-order modes, RF and control loops.
