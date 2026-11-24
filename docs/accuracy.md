# Accuracy against Finesse 3

The components of this package follow [Finesse 3](https://finesse.ifosim.org), and its model
is Finesse's: every build is checked against Finesse 3.0.2 entry by entry. The setups, the
component functions and the builder come from differometor 0.0.5, which departs from Finesse
in four places. This page compares differometor 0.0.5, this package and Finesse on the same
setups, and lists every disagreement with its cause and size.

Finesse and differometor are not dependencies. To rerun anything here:

```bash
uv venv fin --python 3.12 && uv pip install --python fin/bin/python finesse ipython differometor difo
fin/bin/python scripts/finesse_suite.py --out results.json --markdown table.md   # all 34 cases, ~10 min
fin/bin/python -m pytest tests/test_finesse.py                                   # the same as tests
```

## How the comparison works

`difo.finesse_reference` translates a `Setup` into a `finesse.Model`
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

This package corrects all four (`difo.physics`; C3 in the component function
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
| N2 | This package's engines | Native kernel and NumPy engine: the correctly rounded solution of their own float64 systems (≤ 1e-15, often 0), wherever the problem allows it; see [the engine matrix](#solver-accuracy-of-every-engine). JAX engine: the carrier likewise, the signal within 2e-12 except at ill-conditioned points. |
| N3 | Finesse's own sparse solve (printed outputs) | aLIGO laser-amplitude 2e-8; Voyager laser-amplitude 2e-6; Michelson laser-frequency 3e-9 |
| N4 | Quantities that vanish by symmetry | Voyager laser-frequency → balanced homodyne is ~1e-13 of the field scale: every code returns rounding noise (relative error O(1) and above). The same holds for the radiation-pressure force on the arm mirrors under a pure strain drive (cancels to 1e-15). These are not model differences. |

Every solve in difo is refined on a residual accumulated in double-double until each component
of the solution has settled; [Solver accuracy of every engine](#solver-accuracy-of-every-engine)
has the method, the measured errors of each engine and their cost.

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
| fabry_perot/strain | 25 | 4e-15 / 5e-15 | 2e-11 / 2e-14 | 3e-15 / 2e-15 | 2e-11 / 8e-15 | 4e-13 → 8e-16 | 0 |
| fabry_perot/laser-amplitude | 25 | 4e-15 / 5e-15 | 2e-13 / 6e-15 | 3e-15 / 2e-15 | 2e-13 / 3e-15 | 4e-13 → 8e-16 | 0 |
| fabry_perot/laser-frequency | 25 | 4e-15 / 5e-15 | 3e-12 / 2e-12 | 3e-15 / 2e-15 | 2e-12 / 7e-13 | 4e-13 → 8e-16 | 0 |
| michelson/strain | 42 | 3e-16 / 3e-16 | 1e-11 / 2e-16 | 4e-16 / 4e-16 | 5e-13 / 3e-16 | 1e-10 → 5e-16 | 0 |
| michelson/laser-amplitude | 41 | 3e-16 / 3e-16 | 2e-9 / 4e-15 | 3e-16 / 3e-16 | 2e-9 / 5e-16 | 1e-10 → 5e-16 | 0 |
| michelson/laser-frequency | 41 | 3e-16 / 3e-16 | 5e-7 / 2e-9 | 4e-16 / 3e-16 | 5e-7 / 3e-11 | 1e-10 → 5e-16 | 0 |
| recycled_michelson/strain | 68 | 4e-16 / 5e-16 | 3e-11 / 1e-14 | 2e-12 / 1e-14 | 3e-11 / 1e-14 | 1e-10 → 7e-13 | 0 |
| recycled_michelson/laser-amplitude | 67 | 4e-16 / 5e-16 | 9e-8 / 5e-13 | 2e-12 / 1e-14 | 9e-8 / 1e-14 | 1e-10 → 7e-13 | 0 |
| recycled_michelson/laser-frequency | 67 | 4e-16 / 5e-16 | 4e-7 / 2e-9 | 2e-12 / 1e-14 | 4e-7 / 2e-12 | 1e-10 → 7e-13 | 0 |
| aligo/strain | 82 | 9e-13 / 9e-13 | 2e-10 / 3e-12 | 4e-11 / 3e-11 | 4e-11 / 3e-11 | 1e-10 → 2e-13 | 0 |
| aligo/laser-amplitude | 81 | 9e-13 / 9e-13 | 3e-4 / 3e-9 | 2e-11 / 3e-11 | 3e-4 / 3e-9 | 1e-10 → 2e-13 | 0 |
| aligo/laser-frequency | 81 | 9e-13 / 9e-13 | 5e-6 / 9e-10 | 5e-11 / 3e-11 | 5e-6 / 3e-10 | 1e-10 → 2e-13 | 0 |
| voyager/strain | 161 | 0 / 1e-14 | 1e-9 / 6e-13 | 9e-11 / 1e-12 | 2e-10 / 1e-12 | 2e-10 → 2e-10 | 4 |
| voyager/laser-amplitude | 156 | 0 / 1e-14 | 1e-5 / 1e-6 | 9e-11 / 1e-12 | 8e-2 / 1e-6 | 2e-10 → 2e-10 | 4 |
| voyager/laser-frequency | 156 | 0 / 1e-14 | 3e3 / 1e2 | 9e-11 / 1e-12 | 8e2 / 2e0 | 2e-10 → 2e-10 | 4 |
| uifo2-3/strain | 373 | 2e-14 / 7e-15 | 1e-8 / 3e-14 | 2e-12 / 4e-15 | 3e-9 / 2e-14 | 4e-10 → 3e-14 | 0 |
| uifo2-3/laser-amplitude | 342 | 2e-14 / 7e-15 | 2e-10 / 7e-15 | 9e-13 / 4e-15 | 2e-10 / 5e-15 | 4e-10 → 3e-14 | 0 |
| uifo2-3/laser-frequency | 342 | 2e-14 / 7e-15 | 5e-10 / 6e-13 | 9e-13 / 4e-15 | 4e-10 / 3e-14 | 4e-10 → 3e-14 | 0 |
| uifo2-11/strain | 393 | 1e-15 / 9e-16 | 2e-9 / 2e-15 | 3e-12 / 2e-16 | 1e-9 / 1e-15 | 4e-10 → 5e-15 | 0 |
| uifo2-11/laser-amplitude | 359 | 1e-15 / 9e-16 | 6e-10 / 1e-15 | 1e-12 / 2e-16 | 5e-10 / 9e-16 | 4e-10 → 5e-15 | 0 |
| uifo2-11/laser-frequency | 359 | 1e-15 / 9e-16 | 7e-10 / 6e-13 | 1e-12 / 2e-16 | 6e-10 / 8e-14 | 4e-10 → 5e-15 | 0 |
| uifo3-1491006541/strain | 765 | 6e-16 / 1e-14 | 2e-7 / 2e-14 | 1e-11 / 5e-15 | 5e-8 / 1e-14 | 4e-10 → 2e-14 | 0 |
| uifo3-1491006541/laser-amplitude | 696 | 6e-16 / 1e-14 | 3e-9 / 5e-14 | 7e-13 / 5e-15 | 5e-9 / 9e-14 | 4e-10 → 2e-14 | 0 |
| uifo3-1491006541/laser-frequency | 696 | 6e-16 / 1e-14 | 6e-10 / 1e-12 | 7e-13 / 5e-15 | 3e-10 / 7e-14 | 4e-10 → 2e-14 | 0 |
| uifo3-42/strain | 767 | 6e-15 / 3e-16 | 2e-8 / 2e-15 | 7e-13 / 3e-16 | 5e-9 / 2e-15 | 4e-10 → 6e-15 | 0 |
| uifo3-42/laser-amplitude | 701 | 6e-15 / 3e-16 | 1e-9 / 4e-15 | 6e-13 / 3e-16 | 1e-9 / 5e-15 | 4e-10 → 6e-15 | 0 |
| uifo3-42/laser-frequency | 701 | 6e-15 / 3e-16 | 4e-9 / 2e-12 | 6e-13 / 3e-16 | 3e-9 / 1e-13 | 4e-10 → 6e-15 | 0 |
| uifo3-7/strain | 771 | 1e-15 / 9e-15 | 1e-7 / 4e-14 | 3e-12 / 3e-15 | 5e-8 / 7e-15 | 4e-10 → 1e-14 | 0 |
| uifo3-7/laser-amplitude | 704 | 1e-15 / 9e-15 | 1e-9 / 6e-15 | 3e-13 / 3e-15 | 3e-9 / 7e-15 | 4e-10 → 1e-14 | 0 |
| uifo3-7/laser-frequency | 704 | 1e-15 / 9e-15 | 3e-9 / 3e-13 | 3e-13 / 3e-15 | 1e-8 / 2e-12 | 4e-10 → 1e-14 | 0 |
| probe-refractive/strain | 59 | 5e-2 / 0 | 4e-2 / 5e-16 | 3e-2 / 3e-16 | 1e-2 / 4e-16 | 3e-1 → 8e-16 | 0 |
| probe-refractive/laser-amplitude | 58 | 5e-2 / 0 | 4e-2 / 4e-16 | 3e-2 / 3e-16 | 1e-2 / 2e-16 | 3e-1 → 8e-16 | 0 |
| probe-open-nothing/strain | 31 | 9e-16 / 2e-16 | 1e-11 / 4e-16 | 5e-1 / 3e-16 | 5e-1 / 5e-16 | 3e-11 → 3e-16 | 2 |
| probe-voyager-no-squeezer/strain | 157 | 0 / 1e-14 | 1e-9 / 6e-13 | 1e0 / 1e-12 | 1e0 / 5e-13 | 2e-10 → 2e-10 | 6 |

Reading the table:

* Carrier powers agree to 1e-12 or better everywhere, except, for differometor, behind the
  tilted beamsplitter (C3).
* Every well-conditioned quantity of this package agrees with Finesse to 1e-9 or better, most
  to 1e-12 … 1e-15.
* Where differometor's column is larger on a strain transfer function of a UIFO, the difference
  is its solver error (N1), not its model: this package's solver on differometor's model gives
  3e-10 … 5e-9 there.
* `voyager/laser-frequency` is N4: no code computes it.

## Solver accuracy of every engine

How far each engine is from the exact solution of the systems it assembles, for every case,
quantity and grid: the native C++ kernel (the default for concrete calls, and under `jit`/`grad`
on CPU through host callbacks), the NumPy engine (what runs without the compiled kernel), and
the JAX engine of `difo[jax]` (GPU, `configure(profile="jax")`, higher-order derivatives).

**The truth.** `scripts/accuracy_truth.py` takes the NumPy engine's own assembly (the same
component formulas, so the same float64 matrices), solves every system with SciPy's SuperLU,
and refines it on a residual accumulated in double-double, carrying the solution as an
unevaluated sum `hi + lo` until no component moves by more than a unit roundoff: the correctly
rounded solution of the stored float64 system. The noise sums are exact (`math.fsum` of exact
products) and the reverse pass is solved the same way, which gives the truth gradient of the
mean log sensitivity. Quantities: detector power, demodulated signal at each detector,
quantum noise, quantum-noise-limited sensitivity (the balanced homodyne's difference of two
photodiodes where the setup has one), each the largest relative error over the sweep; the
gradient normwise. `scripts/accuracy_matrix.py` runs it (`--points 9 100 1000`).

**What the engines do.** Every solve is refined on a double-double residual (Ogita, Rump and
Oishi's Dot2: each product split exactly by TwoProduct, the sums by TwoSum) with the solution
carried as `hi + lo`, and stops adaptively: once no component moves by more than a unit
roundoff, or once the next correction, predicted from the rate of convergence
(`change² / previous change`, the first solve counting as a change of one), would not; also
when a small correction shrinks by less than half (no further progress), or after ten steps.
A well-conditioned solve takes one compensated step, as before; a dark port or a resonance
takes two or three. The change is measured componentwise, so a dark port, a field far below
the largest one, is resolved as well as a bright one; that is what the readouts at dark ports
need. The native kernel does this in `SparseLU::solve` for the carrier, signal, noise and
adjoint solves, the NumPy engine in `_compensated.refine`, and the JAX engine for its carrier
(`_compensated_jax`). The native kernel also contracts the quantum noise in double-double, and
`losses.MeanLogSensitivity` sums a balanced readout's four products in double-double instead
of subtracting two rounded photodiode signals. The transmission of a surface is written
`-i √T e^{iδ}` instead of `-√T e^{i(π/2 + δ)}`, so an untuned transmission is exactly imaginary.

**How accurate a float64 answer can be.** Some outputs are ill-conditioned with respect to
their inputs: moving every optimized value by one unit in the last place moves the Voyager
laser-amplitude sensitivity by 2e-6 and the signal at Voyager's 0° tuning resonance by 5e-5
(table below). Two equally valid float64 evaluations of the same model (NumPy's libm and XLA's
sine and cosine round some entries differently) differ by about as much. No float64 code,
Finesse included, determines these outputs more precisely than that; an error below the
conditioning means the result is as accurate as its inputs allow. Elsewhere the engines are
compared with the truth to the last bit.

Largest relative error over 9, 100 and 1000 frequencies, **main before → this version**
(Voyager tuning sweep: 9, 100 and 1000 tuning values; extra cases: 9 frequencies):

#### Native kernel (the default)

| case | power | signal | noise | sensitivity | gradient |
|---|---:|---:|---:|---:|---:|
| aLIGO, strain | 9e-13 → **0** | 4e-12 → **1e-15** | 3e-11 → **3e-15** | 3e-11 → **3e-15** | 3e-10 → **2e-15** |
| Voyager, strain | 3e-16 → **0** | 1e-12 → **5e-16** | 3e-12 → **3e-15** | 3e-12 → **3e-15** | 1e-10 → **2e-14** |
| Fabry–Pérot | 7e-16 → **0** | 3e-14 → **1e-14** | 1e-15 → **2e-16** | 2e-14 → **8e-15** | 6e-15 → **8e-15** |
| Michelson | 3e-16 → **0** | 6e-16 → **1e-17** | 5e-16 → **3e-16** | 5e-16 → **3e-16** | 1e-14 → **1e-15** |
| aLIGO, laser amplitude | 9e-13 → **0** | 2e-8 → **3e-14** | 3e-11 → **3e-15** | 2e-8 → **1e-14** | 1e-9 → **2e-12** |
| Voyager, laser amplitude | 3e-16 → **0** | 2e-6 → **3e-16** | 3e-12 → **3e-15** | 2e-6 → **3e-15** | 3e-8 → **1e-11** |
| UIFO 2×2 | 2e-16 → **0** | 4e-15 → **6e-16** | 4e-16 → **1e-16** | 3e-15 → **5e-16** | 6e-15 → **5e-15** |
| UIFO 3×3 | 2e-15 → **0** | 6e-15 → **9e-16** | 1e-15 → **4e-16** | 5e-15 → **8e-16** | 3e-15 → **2e-15** |
| UIFO 4×4 | 8e-16 → **0** | 5e-15 → **6e-16** | 6e-16 → **2e-16** | 4e-15 → **6e-16** | 5e-15 → **3e-15** |
| Voyager, BS tuning 0…1° | 2e-11 → **0** | 3e-3 → **2e-6** | 1e-9 → **4e-15** | 2e-5 → **2e-7** | 2e-5 → **3e-8** |
| Voyager at 0° tuning (0, 1e-3, 0.25°) | 1e-11 → **0** | 3e-3 → **2e-6** | 2e-11 → **3e-15** | 2e-5 → **2e-7** | 2e-5 → **3e-8** |
| weak UIFO 3×3, 4–8 Hz | 4e-16 → **0** | 2e-15 → **0** | 4e-16 → **2e-16** | 2e-15 → **3e-16** | 8e-16 → **5e-16** |
| UIFO 3×3, saturated design | 0 → **0** | 7e-15 → **2e-16** | 2e-16 → **0** | 6e-15 → **2e-16** | 3e-15 → **2e-15** |

#### NumPy engine (no compiled kernel)

| case | power | signal | noise | sensitivity | gradient |
|---|---:|---:|---:|---:|---:|
| aLIGO, strain | 1e-12 → **0** | 2e-12 → **0** | 7e-11 → **2e-16** | 7e-11 → **3e-16** | 7e-10 → **4e-16** |
| Voyager, strain | 3e-16 → **0** | 1e-12 → **0** | 3e-12 → **2e-16** | 3e-12 → **4e-16** | 1e-10 → **8e-16** |
| Fabry–Pérot | 1e-15 → **0** | 3e-14 → **0** | 1e-15 → **2e-16** | 3e-14 → **4e-16** | 2e-15 → **7e-16** |
| Michelson | 3e-16 → **0** | 5e-16 → **0** | 4e-16 → **1e-16** | 4e-16 → **3e-16** | 3e-14 → **1e-15** |
| aLIGO, laser amplitude | 1e-12 → **0** | 1e-8 → **0** | 7e-11 → **2e-16** | 1e-8 → **3e-16** | 1e-9 → **5e-17** |
| Voyager, laser amplitude | 3e-16 → **0** | 1e-6 → **0** | 3e-12 → **2e-16** | 1e-6 → **3e-16** | 1e-7 → **4e-22** |
| UIFO 2×2 | 7e-16 → **0** | 3e-15 → **0** | 5e-16 → **1e-16** | 3e-15 → **2e-16** | 1e-15 → **4e-16** |
| UIFO 3×3 | 3e-16 → **0** | 6e-15 → **0** | 9e-16 → **2e-16** | 4e-15 → **3e-16** | 3e-15 → **3e-16** |
| UIFO 4×4 | 8e-16 → **0** | 5e-15 → **0** | 6e-16 → **2e-16** | 5e-15 → **3e-16** | 3e-15 → **1e-15** |
| weak UIFO 3×3, 4–8 Hz | 1e-15 → **0** | 3e-15 → **0** | 7e-16 → **2e-16** | 2e-15 → **3e-16** | 1e-15 → **4e-18** |
| UIFO 3×3, saturated design | 7e-16 → **0** | 5e-15 → **0** | 4e-16 → **2e-16** | 2e-15 → **3e-16** | 6e-15 → **2e-28** |

#### JAX engine (`difo[jax]`: GPU, `profile="jax"`, higher-order derivatives)

| case | power | signal | noise | sensitivity | gradient |
|---|---:|---:|---:|---:|---:|
| aLIGO, strain | 1e-12 → **0** | 3e-12 → **2e-15** | 7e-11 → **4e-15** | 7e-11 → **3e-15** | 7e-10 → **2e-15** |
| Voyager, strain | 1e-14 → **1e-14** | 2e-12 → **1e-12** | 4e-12 → **1e-12** | 3e-12 → **2e-14** | 1e-10 → **8e-14** |
| Fabry–Pérot | 7e-16 → **0** | 2e-14 → **1e-14** | 1e-15 → **2e-16** | 2e-14 → **8e-15** | 3e-15 → **2e-15** |
| Michelson | 3e-16 → **0** | 5e-16 → **5e-16** | 4e-16 → **1e-16** | 5e-16 → **5e-16** | 9e-14 → **2e-15** |
| aLIGO, laser amplitude | 1e-12 → **0** | 1e-8 → **1e-11** | 7e-11 → **4e-15** | 1e-8 → **9e-12** | 1e-9 → **2e-12** |
| Voyager, laser amplitude | 1e-14 → **1e-14** | 8e-7 → **2e-9** | 3e-12 → **1e-12** | 9e-7 → **5e-7** | 5e-7 → **4e-7** |
| UIFO 2×2 | 5e-15 → **4e-15** | 7e-15 → **5e-15** | 3e-15 → **3e-15** | 5e-15 → **2e-15** | 4e-15 → **3e-15** |
| UIFO 3×3 | 5e-15 → **7e-15** | 3e-14 → **3e-14** | 3e-15 → **4e-15** | 3e-14 → **3e-14** | 2e-14 → **2e-14** |
| UIFO 4×4 | 1e-15 → **3e-16** | 4e-15 → **2e-15** | 1e-15 → **6e-16** | 4e-15 → **2e-15** | 2e-15 → **1e-15** |
| Voyager, BS tuning 0…1° | 2e-11 → **6e-15** | 2e-3 → **2e-6** | 8e-10 → **3e-14** | 6e-6 → **2e-7** | 1e-5 → **5e-7** |
| Voyager at 0° tuning (0, 1e-3, 0.25°) | 1e-11 → **4e-16** | 2e-3 → **2e-6** | 4e-11 → **1e-14** | 6e-6 → **2e-7** | 1e-5 → **5e-7** |
| weak UIFO 3×3, 4–8 Hz | 2e-15 → **1e-15** | 5e-15 → **4e-15** | 1e-15 → **7e-16** | 4e-15 → **3e-15** | 4e-15 → **5e-15** |
| UIFO 3×3, saturated design | 4e-16 → **7e-16** | 1e-14 → **8e-15** | 7e-16 → **4e-16** | 1e-14 → **8e-15** | 5e-15 → **3e-15** |

#### Conditioning: largest change when every input moves by one ulp

| case | power | signal | noise | sensitivity | gradient |
|---|---:|---:|---:|---:|---:|
| aLIGO, strain | 2e-10 | 1e-10 | 3e-10 | 1e-10 | 1e-9 |
| Voyager, strain | 7e-14 | 7e-12 | 1e-11 | 1e-11 | 4e-10 |
| Fabry–Pérot | 2e-14 | 3e-14 | 1e-14 | 2e-14 | 3e-14 |
| Michelson | 3e-14 | 1e-14 | 1e-14 | 7e-16 | 2e-13 |
| aLIGO, laser amplitude | 2e-10 | 7e-9 | 3e-10 | 7e-9 | 6e-9 |
| Voyager, laser amplitude | 7e-14 | 3e-8 | 1e-11 | 2e-6 | 2e-6 |
| UIFO 2×2 | 1e-14 | 2e-14 | 7e-15 | 2e-14 | 2e-14 |
| UIFO 3×3 | 2e-14 | 1e-13 | 1e-14 | 1e-13 | 1e-13 |
| UIFO 4×4 | 2e-14 | 3e-14 | 1e-14 | 2e-14 | 3e-14 |
| Voyager, BS tuning 0…1° | 9e-12 | 5e-5 | 2e-10 | 5e-6 | 6e-6 |
| Voyager at 0° tuning (0, 1e-3, 0.25°) | 9e-12 | 5e-5 | 8e-12 | 5e-6 | 6e-6 |
| weak UIFO 3×3, 4–8 Hz | 2e-14 | 3e-14 | 1e-14 | 3e-14 | 2e-14 |
| UIFO 3×3, saturated design | 2e-5 | 2e-5 | 9e-6 | 1e-5 | 2e-5 |

Reading the tables:

* The NumPy engine assembles exactly the truth's systems and returns their correctly rounded
  solution: 0 or one rounding of an output (≤ 1e-15) everywhere.
* The native kernel evaluates the same formulas in C++ and rounds a few entries differently:
  1e-14 or better on every quantity, except the gradients of the laser-amplitude cases
  (≤ 1e-11) and Voyager's 0° tuning resonance (signal 2e-6, conditioning 5e-5), all inside
  their conditioning. At the resonance the native result equals the truth built from the JAX
  engine's assembly to 2e-12: the two truths differ there, not the solvers.
* The JAX engine evaluates the formulas with XLA, whose sine and cosine round some entries
  differently again; its remaining differences are the size of the difference between the two
  assemblies' truths (Voyager laser amplitude 5e-7, carrier power 1e-14; UIFO 3×3 3e-14).
* main lost up to 3e-3 of the signal at the Voyager resonance, 2e-6 on the Voyager
  laser-amplitude signal, 1e-8 on aLIGO's, and up to 1e-12 on carrier powers at dark ports
  (all three engines).

### Against differometor 0.0.5 and Finesse 3.0.2

The same comparison as [the benchmark](benchmarks.md#accuracy) (each tool's default path, its
own environment; truth: Finesse's matrices solved in extended precision, the yardstick that
treats all three alike), at 9 and 100 frequencies, after these changes:

9 frequencies (difo before: main as the benchmark published it):

| case | quantity | difo before | **difo** | differometor 0.0.5 | Finesse 3.0.2 |
|---|---|---:|---:|---:|---:|
| aLIGO, strain | power | 9e-13 | **0** | 9e-13 | 4e-13 |
| aLIGO, strain | signal | 1e-12 | **2e-13** | 2e-10 | 1e-10 |
| aLIGO, strain | noise | 3e-11 | **4e-13** | 7e-11 | 1e-10 |
| aLIGO, strain | sensitivity | 3e-11 | **2e-13** | 7e-11 | 2e-12 |
| Voyager, strain | power | 3e-16 | **0** | 0 | 3e-16 |
| Voyager, strain | signal | 6e-13 | **9e-13** | 1e-9 | 2e-9 |
| Voyager, strain | noise | 1e-12 | **1e-12** | 9e-11 | — |
| Voyager, strain | sensitivity | 1e-12 | **1e-12** | 2e-10 | — |
| Fabry–Pérot | power | 7e-16 | **0** | 3e-16 | 1e-15 |
| Fabry–Pérot | signal | 2e-14 | **1e-14** | 2e-11 | 2e-14 |
| Fabry–Pérot | noise | 6e-16 | **2e-16** | 6e-16 | 1e-15 |
| Fabry–Pérot | sensitivity | 1e-14 | **8e-15** | 2e-11 | 8e-15 |
| Michelson | power | 3e-16 | **0** | 3e-16 | 0 |
| Michelson | signal | 3e-16 | **2e-16** | 1e-11 | 3e-16 |
| Michelson | noise | 4e-16 | **1e-16** | 4e-16 | 4e-16 |
| Michelson | sensitivity | 4e-16 | **3e-16** | 5e-13 | 3e-16 |
| aLIGO, laser amplitude | power | 9e-13 | **0** | 9e-13 | 4e-13 |
| aLIGO, laser amplitude | signal | 2e-9 | **2e-11** | 3e-4 | 2e-5 |
| aLIGO, laser amplitude | noise | 3e-11 | **4e-13** | 3e-11 | 1e-11 |
| aLIGO, laser amplitude | sensitivity | 2e-9 | **2e-11** | 3e-4 | 2e-5 |
| Voyager, laser amplitude | power | 3e-16 | **0** | 0 | 3e-16 |
| Voyager, laser amplitude | signal | 7e-8 | **6e-11** | 1e-5 | 1e-6 |
| Voyager, laser amplitude | noise | 1e-12 | **1e-12** | 9e-11 | — |
| Voyager, laser amplitude | sensitivity | 3e-7 | **3e-7** | 8e-2 | — |
| UIFO 2×2 | power | 1e-16 | **0** | 2e-15 | 9e-16 |
| UIFO 2×2 | signal | 3e-15 | **2e-15** | 2e-9 | 2e-14 |
| UIFO 2×2 | noise | 3e-16 | **1e-16** | 4e-11 | 6e-16 |
| UIFO 2×2 | sensitivity | 1e-15 | **1e-15** | 7e-10 | 2e-14 |
| UIFO 3×3 | power | 5e-16 | **0** | 3e-15 | 9e-16 |
| UIFO 3×3 | signal | 8e-15 | **4e-15** | 7e-8 | 8e-5 |
| UIFO 3×3 | noise | 6e-16 | **4e-16** | 5e-10 | 1e-5 |
| UIFO 3×3 | sensitivity | 8e-15 | **4e-15** | 2e-8 | 9e-5 |
| UIFO 4×4 | power | 1e-15 | **0** | 2e-15 | 1e-15 |
| UIFO 4×4 | signal | 7e-15 | **5e-15** | 1e-9 | 1e-6 |
| UIFO 4×4 | noise | 8e-16 | **2e-16** | 7e-12 | 2e-9 |
| UIFO 4×4 | sensitivity | 6e-15 | **3e-15** | 7e-10 | 5e-7 |

100 frequencies:

| case | quantity | difo before | **difo** | differometor 0.0.5 | Finesse 3.0.2 |
|---|---|---:|---:|---:|---:|
| aLIGO, strain | power | — | **0** | 9e-13 | 4e-13 |
| aLIGO, strain | signal | — | **2e-13** | 2e-10 | 1e-10 |
| aLIGO, strain | noise | — | **4e-13** | 1e-10 | 1e-10 |
| aLIGO, strain | sensitivity | — | **2e-13** | 1e-10 | 2e-12 |
| Voyager, strain | power | — | **0** | 0 | 3e-16 |
| Voyager, strain | signal | — | **9e-13** | 1e-9 | 2e-9 |
| Voyager, strain | noise | — | **1e-12** | 9e-11 | — |
| Voyager, strain | sensitivity | — | **1e-12** | 2e-10 | — |
| Fabry–Pérot | power | — | **0** | 3e-16 | 1e-15 |
| Fabry–Pérot | signal | — | **1e-14** | 2e-11 | 3e-14 |
| Fabry–Pérot | noise | — | **2e-16** | 1e-15 | 2e-15 |
| Fabry–Pérot | sensitivity | — | **1e-14** | 2e-11 | 1e-14 |
| Michelson | power | — | **0** | 3e-16 | 0 |
| Michelson | signal | — | **2e-16** | 1e-11 | 5e-16 |
| Michelson | noise | — | **3e-16** | 8e-16 | 4e-16 |
| Michelson | sensitivity | — | **4e-16** | 5e-13 | 5e-16 |
| aLIGO, laser amplitude | power | — | **0** | 9e-13 | 4e-13 |
| aLIGO, laser amplitude | signal | — | **6e-11** | 3e-4 | 1e-4 |
| aLIGO, laser amplitude | noise | — | **4e-13** | 6e-11 | 2e-10 |
| aLIGO, laser amplitude | sensitivity | — | **3e-11** | 3e-4 | 5e-5 |
| Voyager, laser amplitude | power | — | **0** | 0 | 3e-16 |
| Voyager, laser amplitude | signal | — | **6e-11** | 2e-5 | 1e-6 |
| Voyager, laser amplitude | noise | — | **1e-12** | 9e-11 | — |
| Voyager, laser amplitude | sensitivity | — | **9e-7** | 8e-2 | — |
| UIFO 2×2 | power | — | **0** | 2e-15 | 9e-16 |
| UIFO 2×2 | signal | — | **3e-15** | 3e-9 | 3e-14 |
| UIFO 2×2 | noise | — | **3e-16** | 1e-10 | 1e-15 |
| UIFO 2×2 | sensitivity | — | **2e-15** | 2e-9 | 2e-14 |
| UIFO 3×3 | power | — | **0** | 3e-15 | 9e-16 |
| UIFO 3×3 | signal | — | **7e-15** | 7e-8 | 8e-5 |
| UIFO 3×3 | noise | — | **6e-16** | 8e-10 | 2e-5 |
| UIFO 3×3 | sensitivity | — | **7e-15** | 3e-8 | 9e-5 |
| UIFO 4×4 | power | — | **0** | 2e-15 | 1e-15 |
| UIFO 4×4 | signal | — | **5e-15** | 2e-9 | 1e-6 |
| UIFO 4×4 | noise | — | **2e-16** | 5e-12 | 2e-9 |
| UIFO 4×4 | sensitivity | — | **4e-15** | 1e-9 | 9e-7 |

difo is the most accurate of the three on every quantity of every case at both grids, except
for four ties at an exact 0 (a carrier power that every code returns correctly rounded) and the
Michelson sensitivity at 9 frequencies, where difo and Finesse are both one unit in the last
place off at one frequency (2.6014e-16 against 2.6008e-16). Against Finesse's matrices, ~1e-15
is the floor: difo's model agrees with Finesse's entry by entry to about that, not bit for bit.

Gradient of the mean log sensitivity at 9 frequencies (normwise relative error): difo against
the truth above; differometor's `jax.grad` against its own pipeline with every solve and adjoint
solve refined in double-double (its solver's error on its own model); Finesse, which has no
gradient, by forward differences with a relative step of 1e-6 (as the benchmark times them)
against difo's truth:

| case | difo native | difo NumPy | difo JAX | differometor 0.0.5 (jax.grad) | Finesse 3.0.2 (forward differences) |
|---|---:|---:|---:|---:|---:|
| Fabry–Pérot | 1e-15 | 0 | 2e-15 | 3e-15 | 6e-5 |
| Michelson | 4e-16 | 2e-16 | 3e-16 | 1e-13 | 2e-4 |
| aLIGO, strain | 7e-16 | 2e-16 | 2e-15 | 2e-10 | 7e-1 |
| aLIGO, laser amplitude | 3e-13 | 4e-21 | 2e-13 | 2e-8 | 1e+0 |
| Voyager, strain | 9e-16 | 8e-16 | 7e-14 | 1e-10 | — |
| Voyager, laser amplitude | 1e-11 | 4e-22 | 4e-7 | 6e-7 | — |
| UIFO 2×2 | 4e-16 | 2e-17 | 3e-15 | 2e-10 | 2e-6 |
| UIFO 3×3 | 3e-16 | 7e-17 | 2e-14 | 5e-9 | 2e+1 |
| UIFO 4×4 | 5e-16 | 4e-16 | 5e-16 | 2e-10 | 7e-1 |

Finesse's column is the finite-difference step, not its solver: a relative step of 1e-6 on a
4 km arm moves its phase by thousands of radians. It has no value for Voyager, whose balanced homodyne
sensitivity Finesse does not print. difo's JAX engine on the Voyager laser amplitude is the
JAX assembly's rounding again (conditioning 2e-6).

### Cost

Paired fresh processes, warm medians of 3 rounds, Apple M4 Max, under the shared benchmark lock
(`scripts/accuracy_cost.py`). Native kernel against the same kernel with one compensated
refinement step per solve and plain noise sums (`t3/native-beats-jax` at `1208e07`, the
kernel this work starts from):

| case | eager 100 f | gradient 100 f | eager 1000 f | gradient 1000 f | batch of 32, gradient |
|---|---:|---:|---:|---:|---:|
| aLIGO, strain | 0.41 → 0.43 ms (+5 %) | 0.78 → 0.81 ms (+3 %) | 2.35 → 2.54 ms (+8 %) | 5.24 → 5.80 ms (+11 %) | 12.12 → 12.77 ms (+5 %) |
| Voyager, strain | 0.64 → 0.72 ms (+14 %) | 1.32 → 1.48 ms (+12 %) | 4.02 → 5.11 ms (+27 %) | 9.19 → 11.04 ms (+20 %) | 20.61 → 21.77 ms (+6 %) |
| Voyager, laser amplitude | 0.63 → 0.70 ms (+11 %) | 1.21 → 1.41 ms (+17 %) | 3.80 → 4.90 ms (+29 %) | 8.40 → 10.21 ms (+22 %) | 19.33 → 17.38 ms (-10 %) |
| UIFO 3×3 | 3.59 → 3.66 ms (+2 %) | 8.34 → 8.44 ms (+1 %) | 25.82 → 25.64 ms (-1 %) | 60.17 → 61.70 ms (+3 %) | 103.99 → 106.33 ms (+2 %) |
| UIFO 4×4 | 6.13 → 6.09 ms (-1 %) | 13.89 → 13.93 ms (+0 %) | 43.75 → 44.62 ms (+2 %) | 100.98 → 102.52 ms (+2 %) | 181.21 → 179.29 ms (-1 %) |

Voyager pays most: its dark ports take two compensated steps where one sufficed for the old
stopping rule. The UIFO topologies converge in one step and pay nothing measurable. The JAX
engine's compensated carrier costs nothing measurable; refining its full signal system costs
1.6× (aLIGO) to 2.4× (Voyager, UIFO 3×3) on `jit(value_and_grad)` at 100 frequencies
(`set_simulate_options(core_refine=1)` keeps the previous float64 schedule). The NumPy engine,
which runs only without the compiled kernel, takes 2.2× (aLIGO, UIFO 3×3) to 3.3× (Voyager)
longer: a double-double residual is about five times a triangular solve in NumPy.

### Tests

`tests/test_accuracy.py` pins all of it without Finesse or SciPy: the recorded truth of eleven
cases (`tests/data/accuracy_truth.json`, written by `scripts/accuracy_matrix.py --record`), each
engine within ten times its recorded error on the recording platform and within the case's
conditioning elsewhere, and the NumPy engine against a live truth (with SciPy). On main, 30 of
its 36 cases fail.

## The model in this package

```python
import difo

arrays, *meta = difo.run_build_step(setup, pairs, values)        # Finesse's model, always
problem = difo.make_uifo_problem(size=3, topology_seed=7)         # a dfbench problem on it

from difo import physics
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
