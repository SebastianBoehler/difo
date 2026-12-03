# Scalar spatial modes (experimental)

`difo.spatial` adds normalized paraxial Hermite–Gaussian mode evaluation,
free-space propagation in the moving basis, and complex coupling between
coaxial, co-propagating modes with mismatched waist size or position. The
x/y beam parameters can differ for aligned astigmatic axes. This module is
independent of the frequency-domain graph solve. It does not change any
existing scalar interferometer result or default.

```python
import numpy as np
from difo import spatial

order = 6   # static with JAX; includes all (nx, ny) with nx + ny <= order
q_in, q_out = 1 + 3j, 2 + 4j
a = np.zeros(len(spatial.modes(order)), dtype=complex)
a[0] = 1   # 1 W incident in the fundamental mode
K = spatial.coupling_matrix(q_in, q_out, order=order)
b = K @ a  # matrix axes are [output mode, input mode]
points = np.linspace(-2e-3, 2e-3, 301)
envelope = spatial.hg_field(points, 0, q_out + 0.6, b, order=order)
retained_power = np.sum(np.abs(b) ** 2)
```

All lengths, including the wavelength and complex beam parameter
`q = (z - z_waist) + i*z_R`, are in metres. Use positive wavelength and
positive `Im(q)`. Mode phase uses the `exp(+iωt)` convention; the returned
envelope omits the longitudinal plane-wave phase. Free-space advance adds
the distance to both q axes; no coefficient update is needed in this moving
basis. A finite projection can put power in orders outside the selected
basis: do not interpret this as absorption. Increase the order and check
convergence. The implementation accepts orders 0–32; the cross-tool timing
comparison below tests up to 16, not the full input domain.

NumPy is the default even when JAX happens to be imported. Pass JAX arrays to
use `jit`, `vmap` or differentiate. The requested order is a static shape.
Validation of traced parameter values is the caller's responsibility.

## Additional scalar tools

- `misaligned_coupling_matrix` adds a transverse translation and paraxial
  phase tilt at the projection plane. Tilt is in radians and has the opposite
  sign from the Finesse Bayer–Helms argument with this explicit phase-ramp
  convention. Validated for weak tilt and smooth Gaussian bases; not a
  wave-optical model of rotated surfaces.
- `spatial_cavity.FabryPerot` prepares an aligned two-mirror HG eigenbasis,
  using mirror radii positive when concave facing the cavity. It projects
  a mismatched HG00 drive and provides total or per-mode transmission and
  circulating power. Two astigmatic radius pairs are supported. Set
  `phase = 2*np.deg2rad(ETM_phi_deg)` for the tested Finesse convention.
  Detuning uses a relative phase with no TEM00 Gouy shift.
- `spatial_cavity.round_trip_solve` accepts a caller-built finite complex
  modal operator and drive, including off-diagonal coupling. This does
  not build or trace an optical network.
- `spatial_maps.project_screen` projects a sampled aperture/amplitude/phase
  mask onto the HG basis using separable product quadrature. Physical
  grid axes are in metres, data are indexed `[y, x]`. Use `screen_from_opd`
  for path delays; validate convergence for sharp apertures. `detector_matrix`
  and `detector_beat` provide weighted spatial DC or bilinear beat terms;
  they do not supply detector electronics or automatic RF demodulation.
  Sampled maps and beat helpers are NumPy-only.

See [spatial parity checklist](spatial-parity.md) for what is verified,
remaining model gaps, and cavity and map scorecards.

## Checks and CPU timings

The implementation uses a separable Gaussian moment integral and a
normalized generating-function recurrence. It is an independent
implementation, not a port of Finesse source code. The complex matrix is
cross-checked against the [Finesse 3 HG coupling reference](https://finesse.ifosim.org/docs/latest/usage/higher_order_modes/coupling.html),
including phase and mode order. Sampling and free propagation use the
[orthonormal HG convention](https://finesse.ifosim.org/docs/latest/usage/higher_order_modes/index.html).

Reproduce with both `difo` and Finesse 3.0.2 installed:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/bench_spatial.py
```

Apple M4 Max, Python 3.12.13, NumPy 2.5.4. Median of seven samples of 100
warm calls in one process, matching the same centered astigmatic pair.
Finesse uses `parallel=False`. This is a **coupling matrix microbenchmark**
for one pair, not a full interferometer, and is not a comparison against
multithreaded Finesse.

| Max order / modes | Original difo (µs) | Optimized difo (µs) | Finesse (µs) |
| --- | ---: | ---: | ---: |
| 0 / 1 | 48.51 | 3.49 | 17.69 |
| 4 / 15 | 90.20 | 46.02 | 40.85 |
| 8 / 45 | 137.24 | 81.59 | 253.80 |
| 12 / 91 | 209.70 | 145.65 | 1,160.21 |
| 16 / 153 | 329.05 | 255.96 | 3,783.95 |

The optimized path preallocates NumPy rows and avoids array-based checks for
literal/NumPy scalar q pairs. Order zero also skips polynomial assembly.
The largest complex coefficient error on these cases was 1.6e-15. Finesse
was still faster at order 4 on this workload.

For named-port scalar carrier networks and fast one-edge phase scans, see
[directed port networks](spatial-parity.md#directed-port-networks).

Aligned trains of spaces and thin lenses can be traced from a Gaussian seed
with `difo.spatial_trace`. See [lens tracing verification](spatial-parity.md#seeded-thin-lens-tracing).
