# Accuracy against Finesse 3

The components of this package follow [Finesse 3](https://finesse.ifosim.org), and its model
is Finesse's: every build is checked against Finesse 3.0.2 entry by entry. The setups, the
component functions and the builder come from differometor 0.0.5, which departs from Finesse
in four places. This page compares differometor 0.0.5, this package and Finesse on the same
setups, and lists every disagreement with its cause and size.

Finesse and differometor are not dependencies. To rerun anything here:

```bash
uv venv fin --python 3.12 && uv pip install --python fin/bin/python finesse ipython differometor differometor-fast
fin/bin/python scripts/finesse_suite.py --out results.json --markdown table.md   # all 34 cases, ~10 min
fin/bin/python -m pytest tests/test_finesse.py                                   # the same as tests
```

## How the comparison works

`differometor_fast.finesse_reference` translates a `Setup` into a `finesse.Model`
(`to_finesse`) and maps every unknown to a Finesse node:

| this package (and differometor) | Finesse |
|---|---|
| mirror / nothing ports `left, right` | `p1, p2` |
| beamsplitter / directional beamsplitter `left, top, right, bottom` | `p1, p2, p3, p4` |
| `loss`, `reflectivity`, `tuning` | `L = loss`, `R = (1-loss)·reflectivity`, `T = (1-loss)·(1-reflectivity)`, `phi = tuning` |
| field solution `E` (power `|E|²/2`) | internal field; an `ad` detector prints `E/√2` |
| lower sideband | stored conjugated in both |
| `signal` on a space / on a laser `amplitude` / `frequency` | `SignalGenerator` on `space.h` / `laser.amp` / `laser.frq` |
| `frequency` | `fsig.f` |
| `free_mass` on an optic (unknowns: force, displacement) | `FreeMass` on `optic.mech` (`F_z`, `z`) |
| `detector` | `pd` (carrier) and `pd1` at `fsig` without a phase (signal) |
| `qnoised` | `qnoised` |
| `qhd` (two photodiodes subtracted with a phase) | no detector: `w = M⁻ᴴ s`, `S = wᴴ N w` on Finesse's own signal matrix `M` and quantum-noise source matrix `N`, with `s = s₁ + e^{iφ} s₂` |

Three kinds of evidence, in increasing sharpness:

1. **Finesse's printed outputs** (`pd`, `pd1`, `qnoised`). Finesse's sparse solve carries its
   own rounding error: up to 2e-8 on the aLIGO laser-amplitude transfer and 2e-6 on Voyager's,
   so they are not a yardstick below that.
2. **Finesse's matrices solved in extended precision** (`reference(...)["exact"]`): the same
   quantities from Finesse's own carrier, signal and noise matrices with every solve refined on
   a double-double residual. All numbers in the table below are distances from these.
3. **Matrix entries** (`operator_deviations`): the assembled systems against Finesse's, entry
   by entry, after reordering. No solve, so no conditioning: a model difference of 1e-10 is as
   visible as one of 10 %.

`truth_simulate` (the dense solver with double-double refined solves) gives the exact solution
of a model; it separates a solver's rounding from a model difference.

## Disagreements, classified

### (c) Physics: where differometor 0.0.5 departs from Finesse

| # | What | Where it shows | Size |
|---|---|---|---|
| C1 | **Lower sideband evaluated at +f.** `surface` and the displacement-to-field couplings are evaluated at `+f` for both sidebands and conjugated; Finesse uses `-f` for the lower one. | Everything that cancels between the two sidebands: laser amplitude and frequency noise couplings, homodyne readouts. | Matrix entry: `2·tuning·f/f0` ≤ 2e-10. Outputs: aLIGO laser-amplitude → dark port **3e-4** at 5 kHz, laser-frequency 5e-6; Voyager laser-amplitude through the balanced homodyne **8e-2**; UIFO transfer functions 2e-10 … 5e-9; strain transfer and quantum noise of aLIGO/Voyager < 1e-9. |
| C2 | **Displacement-to-field coupling at the sideband frequency.** The reflection inside `corrected_optomechanical_phase_*` is taken at the signal frequency; Finesse takes the carrier's reflection (the shift happens at the mirror). | Radiation-pressure couplings. | Matrix entry: `2·n·cos(angle)·tuning·f/f0` ≤ 6e-11. Outputs after C1 is fixed: ≤ 3e-7 (Voyager laser-amplitude), ≤ 4e-11 elsewhere. |
| C3 | **Back surface of a tilted beamsplitter between two refractive indices.** `reflectivity_right` calls Snell's law with the two indices exchanged. | Any beamsplitter with `n_left ≠ n_right`, `alpha ≠ 0`, `tuning ≠ 0`. None of the stock setups (all indices 1). | Matrix entry 22 %; power 5 %, transfer function 4 %, quantum noise 3 % in the probe setup. |
| C4 | **No vacuum at open ports of `directional_beamsplitter` and `nothing`.** Only mirror and beamsplitter ports get vacuum; Finesse injects it at every unconnected input. | Quantum noise of any readout the port reaches. Voyager's two open isolator ports are dumped, so stock Voyager is unaffected (9e-11). | A `nothing` in front of a photodiode: noise **53 %** low. Voyager with the squeezer removed (the isolator's injection port open): noise **96 %** low, i.e. 25× too small. |

This package corrects all four (`differometor_fast.physics`; C3 in the component function
`reflectivity_right`, the others in the arrays the builder returns). Its matrix entries agree
with Finesse's to ≤ 7e-13 on 30 of the 34 cases and to 2e-10 on the four Voyager cases (the
remainder is Finesse's own float64 carrier inside its signal matrix), and no entry exists on
one side only.

### (b) Conventions: no error, but easy to trip over

* Finesse prints `E/√2` from an `ad` detector; differometor's solution vector is `E`.
* `pd1` must be created with `phase=None` to return the complex demodulated signal that
  `signal_detector` computes.
* Finesse stores the quantum-noise source matrix transposed with respect to its use; the
  difference only shows for a squeezer at an angle that is not a multiple of 90°.
* A balanced homodyne readout built from a physical beamsplitter and a local oscillator has no
  Finesse detector (`QuantumBHD` is an ideal one that ignores the local oscillator's noise on
  the signal carrier).
* the `reflectivity` parameter is normalized by `1 - loss`.

### (a) Numerical

| # | What | Size |
|---|---|---|
| N1 | differometor's unrefined dense solve | UIFO size 3: strain transfer 3e-8 … 1e-7, quantum noise up to 2e-10, sensitivity up to 8e-8; aLIGO laser-amplitude 8e-8; Voyager laser-amplitude 1e-5 |
| N2 | This package's engines | UIFO: ≤ 1e-13 (strain), ≤ 3e-12 (laser couplings); aLIGO laser-amplitude 5e-9; Voyager laser-amplitude 2e-7 … 9e-7 (a difference of two nearly equal photodiode signals); Michelson laser-frequency 4e-9 |
| N3 | Finesse's own sparse solve (printed outputs) | aLIGO laser-amplitude 2e-8; Voyager laser-amplitude 2e-6; Michelson laser-frequency 3e-9 |
| N4 | Quantities that vanish by symmetry | Voyager laser-frequency → balanced homodyne is ~1e-13 of the field scale: every code returns rounding noise (relative error O(1) and above). The same holds for the radiation-pressure force on the arm mirrors under a pure strain drive (cancels to 1e-15). These are not model differences. |

A refinement step whose residual is accumulated in double-double removes most of N2 (measured
with a prototype on the host engine: aLIGO laser-amplitude 5e-9 → 2e-12, aLIGO strain
sensitivity 7e-11 → 2e-15, Michelson laser-frequency 1e-9 → 5e-13, Voyager laser-amplitude
9e-7 → 4e-8); in NumPy it costs 3.5-5.6× per call, so it belongs in the native kernel.

## Results

Largest relative deviation from Finesse (its matrices solved in extended precision), as
**differometor 0.0.5 / this package**.
"Signal transfer" is the complex `pd1` output at each detector, "sensitivity" the
quantum-noise-limited `noise / |signal|` (homodyne difference where the setup has one).
The last columns are the entry-level comparison: the largest relative difference of a matrix
entry for differometor's build and for this package's, and the number of entries per frequency
that Finesse has and differometor lacks. Frequencies: 5-9 points, 1 Hz - 5 kHz
(UIFO: 20 Hz - 5 kHz). UIFO cases are dfbench topologies at a random design inside dfbench's
bounds.

| setup | unknowns | carrier power | signal transfer | quantum noise | sensitivity | matrix entries (differometor → this package) | entries missing in differometor |
|---|---|---|---|---|---|---|---|
| fabry_perot/strain | 25 | 4e-15 / 2e-15 | 2e-11 / 1e-14 | 3e-15 / 1e-15 | 2e-11 / 5e-15 | 4e-13 → 8e-16 | 0 |
| fabry_perot/laser-amplitude | 25 | 4e-15 / 2e-15 | 2e-13 / 2e-15 | 3e-15 / 1e-15 | 2e-13 / 2e-15 | 4e-13 → 8e-16 | 0 |
| fabry_perot/laser-frequency | 25 | 4e-15 / 2e-15 | 3e-12 / 1e-12 | 3e-15 / 1e-15 | 2e-12 / 1e-12 | 4e-13 → 8e-16 | 0 |
| michelson/strain | 42 | 3e-16 / 3e-16 | 1e-11 / 2e-16 | 4e-16 / 4e-16 | 5e-13 / 4e-16 | 1e-10 → 5e-16 | 0 |
| michelson/laser-amplitude | 41 | 3e-16 / 3e-16 | 2e-9 / 4e-15 | 3e-16 / 4e-16 | 2e-9 / 5e-16 | 1e-10 → 5e-16 | 0 |
| michelson/laser-frequency | 41 | 3e-16 / 3e-16 | 5e-7 / 3e-9 | 4e-16 / 4e-16 | 5e-7 / 4e-10 | 1e-10 → 5e-16 | 0 |
| recycled_michelson/strain | 68 | 4e-16 / 5e-16 | 3e-11 / 1e-14 | 2e-12 / 1e-14 | 3e-11 / 1e-14 | 1e-10 → 7e-13 | 0 |
| recycled_michelson/laser-amplitude | 67 | 4e-16 / 5e-16 | 9e-8 / 3e-13 | 2e-12 / 1e-14 | 9e-8 / 2e-13 | 1e-10 → 7e-13 | 0 |
| recycled_michelson/laser-frequency | 67 | 4e-16 / 5e-16 | 4e-7 / 9e-10 | 2e-12 / 1e-14 | 4e-7 / 2e-12 | 1e-10 → 7e-13 | 0 |
| aligo/strain | 82 | 9e-13 / 1e-12 | 2e-10 / 1e-12 | 4e-11 / 7e-11 | 4e-11 / 7e-11 | 1e-10 → 2e-13 | 0 |
| aligo/laser-amplitude | 81 | 9e-13 / 1e-12 | 3e-4 / 4e-9 | 2e-11 / 7e-11 | 3e-4 / 2e-9 | 1e-10 → 2e-13 | 0 |
| aligo/laser-frequency | 81 | 9e-13 / 1e-12 | 5e-6 / 2e-9 | 5e-11 / 7e-11 | 5e-6 / 2e-9 | 1e-10 → 2e-13 | 0 |
| voyager/strain | 161 | 1e-14 / 1e-14 | 1e-9 / 6e-13 | 9e-11 / 1e-12 | 2e-10 / 1e-12 | 2e-10 → 2e-10 | 4 |
| voyager/laser-amplitude | 156 | 1e-14 / 1e-14 | 1e-5 / 9e-7 | 9e-11 / 1e-12 | 8e-2 / 9e-7 | 2e-10 → 2e-10 | 4 |
| voyager/laser-frequency | 156 | 1e-14 / 1e-14 | 3e+3 / 1e+2 | 9e-11 / 1e-12 | 8e+2 / 2e+0 | 2e-10 → 2e-10 | 4 |
| uifo2-3/strain | 373 | 4e-14 / 3e-14 | 4e-9 / 1e-14 | 8e-12 / 1e-14 | 4e-9 / 1e-14 | 4e-10 → 3e-14 | 0 |
| uifo2-3/laser-amplitude | 342 | 4e-14 / 3e-14 | 2e-10 / 2e-14 | 9e-13 / 1e-14 | 2e-10 / 5e-15 | 4e-10 → 3e-14 | 0 |
| uifo2-3/laser-frequency | 342 | 4e-14 / 3e-14 | 5e-10 / 6e-14 | 9e-13 / 1e-14 | 4e-10 / 5e-14 | 4e-10 → 3e-14 | 0 |
| uifo2-11/strain | 393 | 9e-16 / 1e-15 | 3e-9 / 1e-15 | 1e-11 / 2e-16 | 2e-9 / 1e-15 | 4e-10 → 5e-15 | 0 |
| uifo2-11/laser-amplitude | 359 | 9e-16 / 1e-15 | 6e-10 / 1e-15 | 1e-12 / 2e-16 | 5e-10 / 6e-16 | 4e-10 → 5e-15 | 0 |
| uifo2-11/laser-frequency | 359 | 9e-16 / 1e-15 | 7e-10 / 8e-13 | 1e-12 / 2e-16 | 6e-10 / 1e-13 | 4e-10 → 5e-15 | 0 |
| uifo3-1491006541/strain | 765 | 1e-14 / 1e-14 | 1e-7 / 2e-14 | 2e-10 / 6e-15 | 8e-8 / 1e-14 | 4e-10 → 2e-14 | 0 |
| uifo3-1491006541/laser-amplitude | 696 | 1e-14 / 1e-14 | 3e-9 / 5e-14 | 7e-13 / 6e-15 | 5e-9 / 8e-14 | 4e-10 → 2e-14 | 0 |
| uifo3-1491006541/laser-frequency | 696 | 1e-14 / 1e-14 | 6e-10 / 1e-12 | 7e-13 / 6e-15 | 3e-10 / 4e-14 | 4e-10 → 2e-14 | 0 |
| uifo3-42/strain | 767 | 4e-15 / 3e-15 | 3e-8 / 3e-15 | 7e-13 / 3e-16 | 7e-9 / 4e-15 | 4e-10 → 6e-15 | 0 |
| uifo3-42/laser-amplitude | 701 | 4e-15 / 3e-15 | 1e-9 / 5e-15 | 6e-13 / 3e-16 | 1e-9 / 7e-15 | 4e-10 → 6e-15 | 0 |
| uifo3-42/laser-frequency | 701 | 4e-15 / 3e-15 | 4e-9 / 2e-12 | 6e-13 / 3e-16 | 3e-9 / 2e-13 | 4e-10 → 6e-15 | 0 |
| uifo3-7/strain | 771 | 5e-15 / 6e-15 | 4e-8 / 6e-14 | 1e-12 / 3e-15 | 5e-8 / 9e-15 | 4e-10 → 1e-14 | 0 |
| uifo3-7/laser-amplitude | 704 | 5e-15 / 6e-15 | 1e-9 / 4e-15 | 3e-13 / 3e-15 | 3e-9 / 6e-15 | 4e-10 → 1e-14 | 0 |
| uifo3-7/laser-frequency | 704 | 5e-15 / 6e-15 | 3e-9 / 5e-13 | 3e-13 / 3e-15 | 1e-8 / 1e-13 | 4e-10 → 1e-14 | 0 |
| probe-refractive/strain | 59 | 5e-2 / 2e-16 | 4e-2 / 7e-16 | 3e-2 / 3e-16 | 1e-2 / 4e-16 | 3e-1 → 8e-16 | 0 |
| probe-refractive/laser-amplitude | 58 | 5e-2 / 2e-16 | 4e-2 / 5e-16 | 3e-2 / 3e-16 | 1e-2 / 4e-16 | 3e-1 → 8e-16 | 0 |
| probe-open-nothing/strain | 31 | 9e-16 / 7e-16 | 1e-11 / 8e-16 | 5e-1 / 4e-16 | 5e-1 / 7e-16 | 3e-11 → 3e-16 | 2 |
| probe-voyager-no-squeezer/strain | 157 | 1e-14 / 1e-14 | 1e-9 / 6e-13 | 1e+0 / 1e-12 | 1e+0 / 5e-13 | 2e-10 → 2e-10 | 6 |

Reading the table:

* Carrier powers agree to 1e-12 or better everywhere, except, for differometor, behind the
  tilted beamsplitter (C3).
* Every well-conditioned quantity of this package agrees with Finesse to 1e-9 or better, most
  to 1e-12 … 1e-15.
* Where differometor's column is larger on a strain transfer function of a UIFO, the difference
  is its solver error (N1), not its model: this package's solver on differometor's model gives
  3e-10 … 5e-9 there.
* `voyager/laser-frequency` is N4: no code computes it.

## The model in this package

```python
import differometor_fast as dff

arrays, *meta = dff.run_build_step(setup, pairs, values)        # Finesse's model, always
problem = dff.make_uifo_problem(size=3, topology_seed=7)         # a dfbench problem on it

from differometor_fast import physics
physics.differences(setup)      # the open ports and the couplings that differ from differometor's build
```

C3 is corrected where it arises, in `components.reflectivity_right`. C1, C2 and C4 are added
to the arrays the builder returns (`physics.corrected`): a few extra parameters that hold
multiples of `f` (swept with `f`, and linked to it when `f` is optimized), one extra function
row per surface and per displacement coupling for the lower sideband, and one noise source per
open port. The arrays keep their names and layout, so every engine solves them unchanged: the
dense solver, the JAX engine under `jit`/`grad`/`vmap`, the host route, the native kernel.

Limit: C2 writes the carrier's reflection through the frequency the coupling is evaluated at,
`f / (1 + 2 n cos(angle))`, with the refractive index and the incidence angle the setup is
built with. If an optimizer or a sweep moves those two away from the built values (the pair
lists of `setups.voyager()` and `setups.aligo()` allow it), that entry is off by
`2·tuning·f/f0` times the change of `n cos(angle)`: below 6e-11 for a change of order one, and
zero while they stay where they were built.

### Cost

The model has more to evaluate than differometor's: one more function evaluation per surface
and per displacement coupling at every frequency, for the lower sideband (a size-3 UIFO goes
from 684 to 844 function rows; the systems and their sparsity do not change). Measured on an
M4 Max with 100 frequencies, the pair lists of the stock setups and a random UIFO of size 3, a
new design in every call, interleaved, medians (`differometor's arrays → this package's
arrays`, same engine):

| | Voyager | aLIGO | UIFO size 3 |
|---|---|---|---|
| build | 1.1 → 1.3 ms | 1.3 → 1.9 ms | 8.1 → 9.5 ms |
| concrete `simulate` call, host route, native kernel | 1.54 → 1.73 ms (+12 %) | 0.94 → 1.06 ms (+13 %) | 10.9 → 11.9 ms (+9 %) |
| concrete `simulate` call, host route, NumPy | 4.56 → 4.61 ms (+1 %) | 3.00 → 3.07 ms (+2 %) | 31.0 → 31.7 ms (+2 %) |
| `jit(value_and_grad)`, JAX engine | 4.53 → 4.62 ms (+2 %) | 3.49 → 3.63 ms (+4 %) | 22.8 → 23.3 ms (+2 %) |
| native kernel, reverse pass alone | 1.65 → 2.12 ms | 0.90 → 1.20 ms | 11.0 → 13.7 ms |

Two engine changes came with the model and more than pay for it in the native kernel: the
kernel evaluates and differentiates the sweep-independent instructions of a swept entry once
per design instead of once per frequency (`_native_src/entries.cpp`; outputs bit for bit the
same), and the host route passes a parameter row without imaginary parts as float64, so the
real component formulas run in real arithmetic. Before both, the kernel took 1.85 / 1.06 /
12.5 ms forward and 2.32 / 1.31 / 14.9 ms reverse on differometor's arrays; with the model it
now takes 1.74 / 0.95 / 11.5 ms and 2.12 / 1.20 / 13.6 ms.

On a UIFO the objective itself moves by ~1e-10 (no open ports, and the laser-noise terms are
small); the Voyager target sensitivities of a dfbench problem move by 1.8e-10.
