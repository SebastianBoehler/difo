# GraviTune frequency bands (CPU parity, 2026-10-18)

The backend was first verified on dfbench's 50-point broadband grid (20–5000 Hz). This
note covers the 26 frequency grids of the
[GraviTune dataset](https://github.com/artificial-scientist-lab/GraviTune-Dataset)
(Klimesch & Krenn, EuroHPC EHPC-AIF-2025SC02-114): broadband, cosmology, supernova,
post_merger, narrow_post_merger, continuous_1..10 and the numeric ranges 4_8 … 4126_5500.
Each one is 50 points, `float32(logspace(lo, hi, 50))`. The grids and their provenance
(commit, files, blob SHAs) are in `src/differometor_fast/data/gravitune_grids.json`.

**Result.** All 26 bands are verified on size-3 UIFO with `sensitivity_qamplfreq_noise`:

* **19 bands with every engine** (`kind="root"` default, `"dense"`, `"auto"`). These are all
  bands whose lowest frequency is ≥ 20 Hz: broadband, supernova, post_merger,
  narrow_post_merger, continuous_2..10, 29_166, 166_954, 954_5500, 1379_2753, 2753_4126 and
  4126_5500.
* **7 bands with the dense fallback only** (`kind="dense"`; `"auto"` resolves to dense
  there). These are the bands that reach down to ≤ 10 Hz: cosmology (10–30), continuous_1
  (10–100), 4_8, 5_10, 5_29, 5_1379 and 6_1000. On these the registry rejects
  `kind="root"` unless you pass `allow_unverified=True`.

The registry is `differometor_fast.VERIFIED_CONFIGS`. The default configuration (dfbench
broadband grid) and its error messages are unchanged, and a test locks its outputs bit for
bit (`tests/test_baseline.py`).

## Protocol

This is `scripts/parity.py --grid gravitune:<band> --screen`, the broadband protocol on
another grid. Each implementation is compared with the refined reference (differometor
plus 3 float64 refinement steps per dense solve). Pass rule, the same as on broadband: loss
≤ 1e-12 and gradient ≤ 1e-9 relative, or within 10× the conditioning floor (the refined
reference's change under a 1-ulp input perturbation). Feasibility must be identical, every
value must be finite, and no topology may error.

Points per band:

* **Topologies with random and saturated points** (`rand0`, `rand1`, `edge0`): 1491006541,
  1428616627 (differometor's saturated-point finding) and 2140138500 (the weak topology).
  The 4 hardest bands (4_8, 5_10, 5_29, cosmology) also ran 42 and 2026 (non-homodyne).
* **15 real deep designs** from the Learn2Design challenge: the 6 designs of 2140138500
  plus the deepest design of 3 other topologies (8 on the 4 hardest bands). They were
  optimised on broadband, so on other bands they serve as physically extreme,
  near-resonant points rather than as optima. Their vectors are not shipped.
* **The health screen** (`health.screen`: 8 random and 8 saturated points) on every
  topology.

That is 18 points per band, or 29 on the 4 hardest bands: 512 points in all. Implementations:
the default engine, the dense fallback, plain differometor and the refined reference. Raw
rows are in `bands/parity_raw.jsonl.gz` and the per-band summary in
`bands/parity_summary.json` (`scripts/band_report.py`).

## Results per band

Maximum relative error against the refined reference over all points of the band. "Growth"
is the largest static-pivot growth max|L\U|/max|S| seen at any point.

| band | lo–hi (Hz) | root loss | root grad | dense loss | dense grad | growth | screen flagged | feasibility | verified kinds |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| broadband | 20–5000 | 1.1e-11 | 8.7e-09 | 1.2e-11 | 1.3e-08 | 6.9e9 | 0/6 | identical | root, dense, auto |
| supernova | 200–1000 | 7.7e-12 | 1.3e-08 | 1.2e-11 | 1.3e-08 | 1.5e9 | 0/6 | identical | root, dense, auto |
| post_merger | 800–3000 | 5.0e-12 | 9.8e-09 | 5.0e-12 | 1.2e-08 | 9.9e4 | 0/6 | identical | root, dense, auto |
| narrow_post_merger | 2500–3500 | 7.2e-12 | 1.8e-09 | 3.4e-12 | 1.3e-09 | 9.8e4 | 0/6 | identical | root, dense, auto |
| continuous_2 | 100–200 | 1.7e-11 | 4.9e-08 | 2.8e-12 | 5.4e-08 | 6.8e9 | 0/6 | identical | root, dense, auto |
| continuous_3 | 200–300 | 2.4e-11 | 8.3e-09 | 2.3e-11 | 4.7e-09 | 9.0e9 | 0/6 | identical | root, dense, auto |
| continuous_4 | 300–400 | 3.6e-12 | 9.7e-09 | 3.3e-12 | 1.2e-08 | 8.2e6 | 0/6 | identical | root, dense, auto |
| continuous_5 | 400–500 | 6.5e-12 | 7.6e-09 | 2.0e-11 | 9.2e-09 | 1.1e7 | 0/6 | identical | root, dense, auto |
| continuous_6 | 500–600 | 4.5e-11 | 7.3e-09 | 1.0e-11 | 6.4e-09 | 1.2e6 | 0/6 | identical | root, dense, auto |
| continuous_7 | 600–700 | 1.3e-11 | 1.6e-08 | 1.4e-11 | 1.5e-08 | 3.2e5 | 0/6 | identical | root, dense, auto |
| continuous_8 | 700–800 | 4.8e-12 | 5.4e-09 | 9.2e-12 | 5.1e-09 | 1.4e5 | 0/6 | identical | root, dense, auto |
| continuous_9 | 800–900 | 1.7e-12 | 1.5e-08 | 4.0e-12 | 1.4e-08 | 9.9e4 | 0/6 | identical | root, dense, auto |
| continuous_10 | 900–1000 | 9.5e-12 | 1.1e-08 | 5.9e-12 | 1.1e-08 | 9.8e4 | 0/6 | identical | root, dense, auto |
| 29_166 | 29–166 | 2.4e-11 | 2.2e-09 | 1.6e-11 | 2.7e-09 | 2.6e9 | 0/6 | identical | root, dense, auto |
| 166_954 | 166–954 | 9.2e-12 | 5.9e-09 | 1.0e-11 | 8.8e-09 | 3.1e9 | 0/6 | identical | root, dense, auto |
| 954_5500 | 954–5500 | 4.7e-12 | 9.7e-10 | 3.6e-12 | 1.8e-09 | 9.8e4 | 0/6 | identical | root, dense, auto |
| 1379_2753 | 1379–2753 | 8.9e-12 | 6.8e-10 | 1.1e-11 | 1.1e-09 | 9.8e4 | 0/6 | identical | root, dense, auto |
| 2753_4126 | 2753–4126 | 7.8e-13 | 5.0e-10 | 3.1e-12 | 5.0e-10 | 9.8e4 | 0/6 | identical | root, dense, auto |
| 4126_5500 | 4126–5500 | 7.5e-12 | 2.7e-10 | 5.3e-12 | 4.0e-10 | 9.8e4 | 0/6 | identical | root, dense, auto |
| cosmology | 10–30 | **4.1e-09** | **4.4e-08** | 3.4e-11 | 7.2e-09 | 2.6e10 | 0/13 | identical | dense |
| continuous_1 | 10–100 | **6.5e-09** | **3.2e-08** | 3.9e-10 | 2.8e-09 | 2.6e10 | 0/6 | identical | dense |
| 6_1000 | 6–1000 | **6.4e-03** | **1.0e-02** | 4.3e-11 | 1.6e-08 | 3.6e11 | 0/6 | identical | dense |
| 5_29 | 5–29 | **2.2e-02** | **1.7e+00** | 1.1e-11 | 5.0e-09 | 2.7e12 | 0/13 | identical | dense |
| 5_10 | 5–10 | **3.1e-02** | **1.6e+00** | 3.0e-11 | 5.1e-08 | 4.3e12 | 0/13 | identical | dense |
| 5_1379 | 5–1379 | **4.6e-01** | **2.2e+00** | 8.1e-11 | 6.2e-09 | 2.7e12 | 0/6 | identical | dense |
| 4_8 | 4–8 | **2.2e-02** | **1.4e+00** | 1.1e-10 | 9.7e-09 | 2.1e13 | 0/13 | identical | dense |

Bold marks a failure of the pass rule. Plain differometor was off by up to 3.5e-4 to
3.4e-3 in loss on every band, in each case at the saturated point `edge0` of 1428616627.
It never flipped feasibility here.

## Re-verification with the lean core (2026-10-24)

The core changes of [profile-2026-10-24.md](profile-2026-10-24.md) (one carrier solve for all
setups, exact sweep dependence, and on CPU the in-place level form and native complex indexing)
were re-checked on every band with the protocol above: the same topologies, points and designs,
the refined reference, the same pass rule. On the 7 dense-only bands only the dense fallback was
run (the root engine is not registered there). Plain differometor and the health screen were not
re-run; they do not gate.

| | bands | points | default engine (root bands) | dense fallback | result |
|---|---:|---:|---|---|---|
| CPU (M4 Max) | 26 | 512 | worst loss 3.2e-11, grad 4.4e-8 | worst loss 2.2e-10, grad 8.6e-8 | **PASS**, no point beyond 10× the floor, identical feasibility |
| A100 | 10 (7 dense-only, post_merger, supernova, 29_166) | 197 | worst loss 2.5e-11, grad 2.3e-8 | worst loss 1.5e-10, grad 5.9e-8 | **PASS**, same criteria |

Per band the errors sit at the level of the 2026-10-18 run (above), sometimes slightly lower,
sometimes slightly higher, as round-off differences do. This is also the first GPU parity on
the bands. Raw rows and per-band summaries: `bands/parity_lean_raw.jsonl.gz`,
`bands/parity_lean_summary.json` (CPU), `bands/parity_lean_gpu_raw.jsonl.gz`,
`bands/parity_lean_gpu_summary.json` (A100).

## The low-frequency failure

Every failure of the root engine happens at one point: the deep design `s2fe` of the
weak topology 2140138500 (`s2f` too on 4_8). At that design the static-pivot growth of the
sparse LU depends on the lowest frequency of the grid:

| lowest frequency (Hz) | 4 | 5 | 6 | 10 | 20 (broadband) | 29 | 100 | 166 | 200 | ≥ 800 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| growth at s2fe | 2.1e13 | 2.7e12–4.3e12 | 3.6e11 | 2.6e10 | 6.9e9 | 2.6e9 | 6.8e9 | 1.3e8 | 3.3e7 | ≈ 7e4 |
| root loss error | 2.2e-2 | 2.2e-2–4.6e-1 | 6.4e-3 | 4–7e-9 | 5.8e-12 | 1.7e-12 | 2.7e-13 | 1.3e-12 | ≤ 4.8e-13 | ≤ 3e-12 |

The root LU never re-pivots its sparse part, and its two core-refinement steps contract the
error by about eps × growth per step. That factor stays below 1e-6 up to growth ~1e10 and
stops converging past ~1e12. Below 10 Hz this design sits deeper in that regime than on
broadband. The **double-double truth** (`scripts/truth.py --grid`) at this point
(`bands/truth_s2fe.jsonl`) gives:

| s2fe on | differometor | refined reference | root engine | dense fallback |
|---|---|---|---|---|
| 4_8 | 2.7e-10 / 1.8e-8 | 8.3e-11 / 1.7e-9 | **2.2e-2 / 1.42** | 2.4e-11 / 8.0e-9 |
| cosmology | 1.3e-8 / 7.4e-7 | 1.5e-11 / 1.8e-9 | **4.0e-9 / 4.2e-8** | 1.5e-11 / 2.0e-9 |

The entries are loss / gradient relative errors. On cosmology the root engine is still
closer to the truth than plain differometor, but it misses the broadband tolerance, so the
band is not registered for it.

**The health screen does not catch this.** On 2140138500 its random and saturated points
reach a growth of at most 2.2e4 (3.3e6 over all screened topologies), well below the 1e8
gate, so `kind="auto"` would keep the root engine (0 of 13
topologies flagged on the low bands). The failure appears only at an optimised design,
which is where an optimizer ends up. That is why the 7 low bands are registered for
`"dense"` only, and why `"auto"` resolves to `"dense"` there without screening.

**Margin on the registered bands.** On broadband the same design reaches growth 6.9e9,
about 4× below the 2.6e10 at which the 10 Hz bands fail. continuous_2 and continuous_3
come close as well (6.8e9 and 9.0e9). These are the same margins as the original broadband
verification, which this note does not change. An optimizer that finds weaker points than
the 209 broadband designs could exceed them. See the follow-ups.

## Speed (CPU)

`scripts/bench.py --grid`, topology 1491006541, `jit(vmap(value_and_grad))` of the dfbench
objective in z space. Median of 5 runs, Apple M4 Max on an otherwise idle machine
(2026-10-19). Seconds per call (raw: `bands/bench_cpu.json`):

| grid | batch | differometor | root (default) | dense | root speed-up | dense speed-up |
|---|---:|---:|---:|---:|---:|---:|
| dfbench:broadband | 1 | 1.299 | 0.036 | 0.344 | 36× | 3.8× |
| dfbench:broadband | 4 | 10.79 | 0.115 | 0.907 | 94× | 11.9× |
| gravitune:29_166 | 1 | 1.272 | 0.036 | 0.229 | 35× | 5.6× |
| gravitune:29_166 | 4 | 12.78 | 0.121 | 0.901 | 106× | 14.2× |
| gravitune:post_merger | 1 | 1.323 | 0.038 | 0.229 | 35× | 5.8× |
| gravitune:post_merger | 4 | 9.027 | 0.149 | 0.936 | 60× | 9.6× |
| gravitune:4_8 | 1 | 1.296 | (not verified) 0.039 | 0.238 | – | 5.4× |
| gravitune:4_8 | 4 | 13.38 | (not verified) 0.128 | 0.917 | – | 14.6× |

As expected, speed does not depend on the band: the sparse pattern depends only on the
topology, and the 50 frequencies are independent rows. XLA temporary memory is the same on
every grid: differometor 4.5 GB (batch 1) and 17.4 GB (batch 4); root 0.17 / 0.68 GB; dense
0.51 / 2.03 GB. On the 7 dense-only bands the verified path is therefore about 5× (batch 1)
to 15× (batch 4) faster than differometor on CPU, and more accurate than it. On the other
bands the default engine is 35–106× faster. These are CPU numbers. The H100 figures in the
README were measured on broadband only.

## Caveats

* The 19 root bands ran a reduced protocol: 3 topologies × 3 points, the 6 weak-topology
  designs and 3 deep designs (18 points per band). The original broadband protocol ran 55
  topologies and 209 designs, on CPU and on an A100. The decisive point (`s2fe`) is in
  every band's set.
* The 2026-10-18 run was CPU only. The 2026-10-24 re-verification added A100 parity on 10 bands
  (the 7 dense-only bands, post_merger, supernova, 29_166); the other 16 root bands are
  CPU-verified only.
* The designs were optimised for broadband. Band-optimised designs, such as GraviTune's
  own runs, may reach other near-resonant regions.
* `fast_simulate` (the differometor-level drop-in) still checks only the sweep shape (1
  carrier row, 50 signal rows). It cannot see which grid built the arrays, so the
  registry applies to the dfbench integration (`make_eval_core`, `patch_uifo_problem`,
  `make_fast_problem`, `make_fast_objective`).

GPU parity for one band (each band is a separate job). On a dense-only
band, gate only the dense fallback (`--impls ref refin dense`), because the root engine is
known to fail there:

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/gpu_parity.py --grid gravitune:29_166 \
    --designs designs.jsonl --screen --out results_parity_gpu_29_166.jsonl
XLA_PYTHON_CLIENT_PREALLOCATE=false python scripts/gpu_parity.py --grid gravitune:4_8 \
    --impls ref refin dense --designs designs.jsonl --out results_parity_gpu_4_8.jsonl
```

## Follow-ups

* A runtime fallback for the root engine: compute the pivot growth (or the refinement
  residual) per evaluation and switch to the dense solve under `lax.cond`. With it the
  root engine could cover the low bands.
* More core-refinement steps, or mixed-precision residuals, on low bands. These need a
  growth/accuracy study first.
* 4×4 UIFO (some GraviTune campaigns use `uifo_size=4`), multi-band tunable objectives
  (`tunable_properties`, several `frequency_ranges` per file) and incoherent noise
  (`noise_model="incoherent"`) are out of scope here.
