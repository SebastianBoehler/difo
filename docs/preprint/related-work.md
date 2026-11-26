# Related work

Links and bibliographic data were checked on 2026-11-26 (arXiv API, Crossref, GitHub, PyPI,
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

## Prior CPC papers

Crossref searches restricted to Computer Physics Communications found no
gravitational-wave interferometer simulator. The nearest optics programs are Heurtel et al.,
CPC 291, 108848 (2023), doi:10.1016/j.cpc.2023.108848 (linear-optics simulation), and Mattar,
CPC 23, 1 (1981) (nonlinear Fabry–Pérot). This should be rechecked in ScienceDirect itself
before submission.

## What is new, and what is not

**Not new:** the physics model (Finesse's plane-wave, audio-sideband formalism, here in
differometor's component code); sparse LU with a reused symbolic analysis (KLU, NICSLU,
circuit simulation); iterative refinement with compensated (Dot2) residuals; adjoint
gradients of linear systems; JAX differentiability of interferometer models (differometor).
**New, as far as these searches show:** the combination in one interferometer simulator. Every
solve is refined *componentwise* to the correctly rounded float64 solution, which removes a
measured accuracy loss of the reference differentiable simulator at dark ports (error ∝ u/r,
r = dark-port to largest carrier). Exact adjoint gradients cost 1–2.5 forward solves,
independent of the parameter count, so they beat finite differences in a sparse
simulator by two to three orders of magnitude. The model is reconciled with Finesse 3 entry by
entry, documenting four departures in differometor 0.0.5. The package runs without
JAX on a native kernel, and costs scale linearly on banded systems where the dense reference
scales as N²–N³. The claim is engineering and numerical accuracy, not a new physical model.
It holds only if the paper avoids overclaiming against Finesse, which models far more
(higher-order modes, RF, control loops) and is only compared on the plane-wave subset.
