# Spatial-mode parity with Finesse: verified scope

Scope here is **scalar, paraxial Finesse 3 higher-order modes**, not every
feature in Finesse or other packages in the [simulator table](simulator-comparison.md).
This is an experimental path. It is not automatically used by `difo.Setup`
or the carrier, sideband, and noise solvers.

| Capability | Status | What was actually verified |
| --- | --- | --- |
| HG field and free-space envelope | Available | Independent orthonormality and Gouy-phase tests |
| Centered mode mismatch | Matched cases | Complex Finesse Bayer–Helms matrices through order 16 on the recorded pair |
| Lateral shift and paraxial tilt | Available | Complex independent quadrature for both; Finesse for small tilt with opposite sign convention |
| Two-mirror resonances | Matched cases | Finesse scans for circular symmetric, asymmetric, near-concentric, and plano-concave geometries, with input mismatch |
| Manual off-diagonal round trip | Available | Solved a coupled linear operator and cross-checked with iterative round trips |
| Sampled amplitude, aperture, or phase screen | Available | Finesse complex matrix parity on a smooth amplitude + OPD screen; sharp edges require convergence checks |
| Segmented detector beats | Available | Weighted HG overlap and an analytic split-detector check; not automatic RF detection |
| Compiled HOM optical graph, automatic tracing, mirror/BS/lens port conventions | Missing | A first integration gate is a recycled interferometer with per-port amplitude parity |
| HOM sidebands/noise, locks, RF segmented detectors; vector/polarization models | Missing | Separate verification required; no checkbox implied |

## Measurements on an Apple M4 Max

Finesse 3.0.2, Python 3.12.13, NumPy 2.5.4. Warm median of seven
samples. Timings are local, not claims about all geometries or environments.

### One 1,001-point cavity scan

The model has a 1 m arm, two 2.5 m radius mirrors (99% R, 1% T),
and input waist-size/position mismatch. Both return circulating and
transmitted powers for all points. Finesse times `Model.run` on an
already-constructed model, including its generic simulation setup and scan.
difo setup + scan includes eigenmode preparation, projection, and evaluation.
The prepared difo path reuses fixed data and combines exactly degenerate Gouy
orders. These timings compare outputs of a specialized analytic solver and
a general solver, not the speed of the same network algorithm.

| Maximum order / modes | Finesse scan (ms) | difo setup + scan (ms) | difo prepared (ms) | difo prepared, ungrouped (ms) |
| --- | ---: | ---: | ---: | ---: |
| 0 / 1 | 4.46 | 0.024 | 0.008 | 0.007 |
| 4 / 15 | 18.36 | 0.066 | 0.027 | 0.071 |
| 8 / 45 | 149.25 | 0.090 | 0.038 | 0.180 |

Across these scans the maximum absolute difference was 1.18e-14 W
in transmission and 1.18e-12 W in circulating power. Order 8 reduced
45 basis modes to five excited Gouy groups. Raw: [JSON](profile/spatial-cavity-m4max.json).

### One smooth screen, 403 × 401 samples

Both project the same smooth Gaussian attenuation and linear path delay
onto the same HG modes at a waist. difo uses separable contractions;
the primary timing includes building the complex screen from OPD and
amplitude, not only the cached-screen path. Finite, discontinuous
apertures are not this case.

| Maximum order / modes | Finesse (ms) | difo encode + projection (ms) | difo pre-encoded (ms) |
| --- | ---: | ---: | ---: |
| 4 / 15 | 2.25 | 1.25 | 0.38 |
| 8 / 45 | 4.43 | 1.67 | 0.79 |

Maximum complex coefficient difference: 1.47e-14. Raw: [JSON](profile/spatial-maps-m4max.json).

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/bench_hom_cavity.py
python scripts/bench_hom_maps.py
```

References: [Finesse mode mismatch and cavity scans](https://finesse.ifosim.org/docs/latest/usage/homs/mismatches.html),
[Finesse HG coupling](https://finesse.ifosim.org/docs/latest/usage/higher_order_modes/coupling.html),
[Finesse maps](https://finesse.ifosim.org/docs/latest/usage/maps/basics.html),
[Finesse segmented detectors](https://finesse.ifosim.org/docs/latest/usage/higher_order_modes/segemented_photodiodes.html).
