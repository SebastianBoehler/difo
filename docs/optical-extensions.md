# Experimental optical extensions

## Native sparse assembly

For concrete CPU designs, build directly into sparse storage with the same
arguments as `run_build_step`. The carrier, sideband and noise matrices store
positions and values. The native engine reads these directly.

```python
import numpy as np
import difo

setup, pairs = difo.setups.aligo()
freq = np.geomspace(20, 5000, 100)
arrays, ports, *_ = difo.run_sparse_build_step(setup, [("f", "frequency")], freq, pairs)
x = difo.initial_parameters(arrays).real
arrays.pop("optimized_parameters")
loss = difo.losses.MeanLogSensitivity(np.asarray(ports).ravel(), noise_detector=-1)
value, gradient = difo.value_and_grad(loss, x, arrays)
```

Use `run_build_step` for JAX tracing or direct dense matrix access. The native
sparse build requires a supported sweep and default solver options.

## Mechanical response

A suspension can be a free mass or a damped oscillator. Add the suspension
to a mirror, then target the suspension name with the suffix `_force`.

```python
setup = difo.Setup()
setup.add("laser", "L0", power=1)
setup.add("mirror", "M1", reflectivity=0.9)
setup.space("L0", "M1", length=1)
setup.add("oscillator", "sus", target="M1", mass=3, resonance=5, damping=0.2)
setup.add("frequency", "f")
setup.add("signal", "drive", target="sus_force", amplitude=1e-9, phase=30)
setup.add("detector", "D", target="M1", port="left", direction="out")
```

Mass is in kg, resonance in Hz, damping in inverse seconds, force in newtons
and drive phase in degrees. With angular frequency ω, the displacement per
force is 1 / [m (ω₀² − ω² + iγω)]. The mechanical rows use the simulator's
internal scaling. See `tests/test_mechanics.py` for the conversion.

## Coupled optical modes, radio frequencies and external noise

`PortNetwork` solves directed field equations. Each edge carries a scalar,
a vector of independent gains or a square complex matrix coupling modes.
Use Hermite–Gaussian coupling matrices from `difo.spatial` or finite harmonic
mixing matrices from `difo.rf`. Launch a vector with a single occupied mode.
The solver eliminates ports without self-feedback and factors the remaining
dense blocks. Large coupled feedback loops can still use substantial memory.

```python
from difo import rf
from difo.spatial_network import PortNetwork

order = 6
modulator = rf.phase_modulator(0.3, order)
network = PortNetwork([("in", "out", modulator)], {"in": np.eye(2 * order + 1)[order]})
sidebands = network.solve(["out"])[:, 0]
iq = rf.pdh_reflection(sidebands, np.linspace(-0.1, 0.1, 51), 0.25, r_in=0.9, r_end=0.99)
```

Install `difo[quantum]` for SciPy's Bessel coefficients. Modulation depth is a fixed
scalar. RF phases are radians and the harmonic axis runs from −order to +order.
Increase order to check truncation. The Pound–Drever–Hall helper models one
two-mirror cavity. These network calculations are separate from the audio
sidebands and quantum noise returned by `difo.simulate`.

```python
from difo import noise

network = PortNetwork([("a", "b", 0.5j), ("b", "a", 0.4)], {"a": 1.0})
gains = network.noise_transfer({"b": 1.0}, {"laser": {"a": 1.0}, "local": {"b": 1.0}})
parts, total = noise.budget(gains, {"laser": 4.0, "local": 1.0}, cross={("laser", "local"): 1j})
```

Supply power spectra per Hz. A cross spectrum is E[xᵢ conj(xⱼ)] per Hz.
The named terms include auto-power only. The total also includes correlations.
The readout is linear in the complex field. Supply physical source spectra externally.

## Gaussian optics and interchange

`difo.gaussian.GaussianState.vacuum(2).squeeze(0, 0.4, other_mode=1)`
prepares a two-mode squeezed state. Quadratures are ordered x then p with
unit vacuum variance. The state supports passive unitaries, displacement,
attenuation, homodyne and heterodyne moments, and ideal threshold detection.
NumPy validates physical covariance. Enforce constraints on traced JAX inputs.

With Finesse 3 installed, `difo.katscript.loads(text)` and
`difo.katscript.dumps(setup)` exchange static plane-wave lasers, mirrors,
beam splitters, spaces, power detectors and signal frequency. Export resolves
links at the current design. Names and formatting may change. Dynamic scripts,
axes, curvature and mechanical components are outside this subset.
