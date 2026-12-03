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
| Directed optical graph, including explicit mode conversion on any link | Partial | Six complex carrier port fields on a dual-recycled Michelson; matched and mirror-map HOM cavities checked separately |
| Seeded thin-lens tracing | Matched cases | Independent x/y beam parameters and complex carrier fields at every plane in a Finesse lens train |
| General automatic tracing and component conventions | Missing | Requires basis propagation and reflection-frame conventions throughout the graph |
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

### Directed port networks

`difo.spatial_network` solves named-port carrier fields with one linear
system per scalar mode for diagonal links, or a block system for explicit
mode-mixing links. Ideal mirror and beam-splitter helpers use Finesse's
port ordering. Free-space segments accept an explicit gain or calculate the
mode-dependent Gouy phase from the supplied upstream beam parameter. For a
single scanned edge, a rank-one update reuses the initial factorization.
For coupled modes it solves a mode-sized update at each point, not the full
port-by-mode system.

The [Finesse introductory dual-recycled Michelson](https://finesse.ifosim.org/docs/latest/getting_started/a_first_finesse_example.html)
is the network reference, with its modulator removed and a single carrier.
The 1,001-point ETMX scan returns the same complex amplitudes at six ports:
the bright and dark outputs, both arm transmissions and both circulating
fields. Maximum field difference: **3.47e-13 sqrt(W)**. On an M4 Max,
Finesse 3.0.2 took **6.49 ms** (already-built model) and Difo took
**0.207 ms** including graph construction, factorization, and evaluation.
Median of seven runs with one numerical-library thread. This is roughly
31× for this particular carrier sweep, not for Finesse in general.
[Raw timings](profile/spatial-network-m4max.json).

A separate Finesse test uses a traced 1 m cavity with independent nonzero
HG00, HG20 and HG02 inputs and checks the complex circulating and transmitted
fields for each mode, not just total power. The source-plane Gouy phase is
explicitly taken into account. This verifies multi-mode transfer on a matched
cavity, not a traced, misaligned, full recycled interferometer.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/bench_hom_network.py
```

An astigmatic height map on the end mirror also converts HG00 into higher
modes *inside* the cavity. In the 1,001-point, 15-mode solve the six even
circulating-mode amplitudes matched Finesse 3.0.2 to **8.32e-13 sqrt(W)**.
On the same M4 Max Difo took **3.37 ms** including projection, construction,
factorization and scan, versus **23.35 ms** in Finesse with its model already
built. That is about 6.9× on this mapped-cavity workload. The map uses one
verified normal-incidence reflection convention; arbitrary clipping and
frame rotation need separate validation.
[Raw timings](profile/spatial-mapped-network-m4max.json).

```sh
python scripts/bench_hom_mapped_network.py
```

This network remains experimental. It does not import a `difo.Setup` graph,
infer a basis through arbitrary coupled cavities and lenses, automatically
translate arbitrary surface maps between port frames, account for odd-mode
reflection frame flips, calculate modulation sidebands or quantum noise in
the spatial basis, or solve vector/polarization models.


### Seeded thin-lens tracing

`difo.spatial_trace` traces x/y Gaussian q through an explicit train of
free-space segments and ideal lenses, including distinct astigmatic focal
lengths. It returns the beam parameters, mode phases and complex amplitudes
at every plane. Its forward links can be passed to `PortNetwork`.

Against Finesse 3.0.2, a train of three spaces, an astigmatic lens and an
ordinary lens matched both q parameters and all 15 complex mode amplitudes
at six planes. Maximum errors: **4.36e-16 m** in q and **4.62e-16 sqrt(W)**
in field. This benchmark uses seeded, continuously matched bases with the
fundamental Gouy phase factored out; it does not trace a branched or misaligned
interferometer. [Verification receipt](profile/spatial-trace-m4max.json).

```sh
python scripts/bench_hom_trace.py
```
