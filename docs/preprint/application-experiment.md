# Application experiment (Q4): does simulator speed matter in a public design task?

Only public material: difo's copy of differometor 0.0.5's `setups.aligo()` (MIT) and textbook
physics (signal recycling, Buonanno & Chen 2001). No challenge setups, objectives or data.

## Question and decision-changing check

*Does a faster, exactly differentiable simulator change what a designer can do, or only how
long they wait?* The check that changes the paper's claim: at matched optimizer, starts and
stopping rule, do the tools reach the **same optimum**? If yes, the claim is wall-clock and
reach (more bands, starts and parameters per hour). If finite differences reach worse optima
or fewer starts converge, gradient exactness is also a quality claim.

## Task

Retune Advanced LIGO's signal-recycling cavity for a target band. Minimise the mean
natural-log quantum-noise-limited strain sensitivity
`mean_f ln(S_qn(f)^½ / |H(f)|)` over a log grid of 100 frequencies in the band. The default
band is 1–4 kHz, the neutron-star post-merger band. The detector is `setups.aligo()`:
125 W, DC readout through a 1.25e-4° differential end-mirror offset, 10 dB squeezing.

| parameter | stock | bounds |
|---|---:|---|
| SRM reflectivity | 0.80 | 0.50 – 0.99 |
| SRM tuning (deg) | −90 (tuned RSE) | −180 – 0 (one full period) |
| squeezing angle (deg) | 90 | 0 – 180 |
| PRM reflectivity | 0.97 | 0.90 – 0.99 |
| ITMX, ITMY reflectivity (optional) | 0.986 | 0.980 – 0.995 |

**Protocol (identical for every tool):** SciPy L-BFGS-B in the unit box (`ftol 1e-12`,
`gtol 1e-9`, `maxiter 200`), 32 starts drawn with seed 0 and start 0 set to stock aLIGO. Each
tool runs in its own process and the clock starts before import. Only the source of value
and gradient differs:

* **difo**: native adjoint (`difo.value_and_grad`, 1 call per gradient);
* **differometor 0.0.5**: `jax.jit(jax.value_and_grad(...))`, compile time included;
* **difo-FD**: difo values with forward differences (step 1e-6 in the unit box,
  N + 1 calls per gradient). This is what a non-differentiable simulator gives the same
  optimizer. **Finesse 3 FD** is projected as calls × 10.2 ms (Finesse's measured warm aLIGO
  evaluation, 100 f, `docs/benchmarks.md`). It was not run here.

Script: [`scripts/app_detuned_sr.py`](../../scripts/app_detuned_sr.py) (`--all`, `--fix-itm`,
`--band`, `--starts`, `--check`). Raw output: `docs/preprint/data/app_detuned_sr_*.json`
(every start's trace: wall time, best-so-far, simulator calls).

## Pilot results (Apple M4 Max CPU, 2026-11-26, shared machine, load 5–10, one run)

| run | tool | total wall | time to best + 1e-3 | simulator calls | best | starts within 1e-3 |
|---|---|---:|---:|---:|---:|---:|
| 6 params | difo | **3.3 s** | 0.11 s | 3,859 | −54.71907 | 13/32 |
| 6 params | differometor 0.0.5 | 60.4 s | 4.95 s (3.0 s compile) | 3,822 | −54.71907 | 12/32 |
| 6 params | difo-FD | 27.6 s | 6.0 s | 28,105 | −54.71906 | 4/32 |
| 6 params | Finesse FD (projected) | ≈ 287 s | n/a | 28,105 | n/a | n/a |
| 4 params (ITMs fixed) | difo | **1.3 s** | 0.04 s | 1,569 | −54.63293 | 6/32 |
| 4 params | differometor 0.0.5 | 24.7 s | 3.5 s | 1,541 | −54.63293 | 6/32 |
| 4 params | difo-FD | 9.0 s | 0.2 s | 9,275 | −54.63292 | 6/32 |
| 4 params | Finesse FD (projected) | ≈ 95 s | n/a | 9,275 | n/a | n/a |

Stock aLIGO scores −54.39136 in all three tools (difo and differometor agree to 1e-13).
The gain of 0.33 (6 params) or 0.24 (4 params) in mean ln sensitivity is a 28 % or 21 % lower
geometric-mean strain ASD over 1–4 kHz.

**What the optimum is.** Tuned RSE stays optimal: the SRM tuning returns to −90.000°.
The SRM reflectivity rises from 0.80 to 0.93 (4 params) or 0.98 (6 params), the squeezing
angle stays at 90°, and the PRM moves to 0.977 or 0.938. With the ITMs free, both go to
their upper bound of 0.995. That is a bound-driven direction (higher arm finesse), which is
why the 4-parameter run is the cleaner one. Narrow bands (2.0–2.5 kHz and 0.5–0.7 kHz,
difo, 32 starts) also stay at −90°: under this model and these bounds, detuning is not
selected. The fixed DC-readout quadrature is a likely reason; see the next steps.

**Reading.**
* At matched protocol the exact-gradient tools reach the same optimum to 1e-6. difo is
  18–19× faster than differometor in wall clock and roughly 70–90× faster than projected
  Finesse finite differences.
* Finite differences cost N + 1 calls per gradient: 7.3× more calls at 6 parameters. With 6
  parameters they also converged from fewer starts (4/32 against 13/32 within 1e-3), which
  indicates gradient error on top of the cost.
* At 1–60 s per run nothing here forces the faster tool. **The pilot shows the cost ratio. It
  does not show that speed changes the outcome.** That needs the scaled design below.

## Scaled design for the paper (runnable, CPU)

1. **Band sweep (tunable-detector envelope).** 24 one-octave bands log-spaced from 30 Hz to
   4 kHz × 64 starts × 4 parameters (SRM R, SRM tuning, squeezing angle, PRM R). Add the SRC
   length and the **readout quadrature** (the DC offset via `etmx`/`etmy` tuning, tied
   differentially, or a homodyne LO phase) so that detuned configurations are reachable.
   Output: the optimized ASD per band and its envelope, a figure physicists recognise.
   Cost from the pilot's per-start medians (0.042 s difo, 0.67 s differometor, 0.27 s difo-FD;
   about 290 calls per FD start): **difo ≈ 1 min, differometor ≈ 17 min, Finesse FD ≈ 4.6 h
   projected** for 1,536 starts. Running Finesse FD on 2–3 bands confirms the projection.
2. **Dimension.** Voyager's 74-parameter pair list (bounds ±20 % around nominal for
   reflectivities and lengths, a full period for tunings) on its 10 Hz–5 kHz band, 16
   starts. FD cost per gradient grows to 75 calls. Expected: difo minutes, Finesse FD a
   day. Run Finesse FD on 1 start to measure.
3. **Batched multistart.** All 64 starts advance in lockstep through `difo.value_and_grad`
   on a batch of designs (native batching) and, on a GPU, through `jit(vmap(...))`. Report
   designs per second and time-to-envelope.
4. **Validation of optima.** Re-evaluate every optimum in Finesse 3 through
   `difo.finesse_reference.to_finesse` (agreement ≤ 1e-9 expected). Check arm power and the
   optical-spring stability of detuned optima. Those checks are not in the model; flag
   unstable designs rather than hide them.
5. **Fair FD.** Per-parameter absolute steps, forward and central. Finesse multistarts are
   parallelised over processes, as in the benchmark's pool, so its wall clock is not
   inflated by serial execution.

**Metrics.** Per band: best value, time to within 1e-3 of the best known value, fraction of
starts reaching it, simulator calls. Per tool: total CPU-hours to the envelope. Report the
median and range over 3 seeds of the start draw.

**Compute estimate.** Item 1 for difo and differometor: < 30 min on this Mac. Finesse FD on
3 bands: ~30 min. Item 2: difo < 15 min, differometor ~1–2 h, Finesse FD one start ~1–2 h.
Items 1–2 fit into one working day on this machine, without cluster time.

## Next steps that change the claim

* If detuned optima appear once the readout quadrature is free, the figure becomes the
  classic "broadband vs narrowband" trade-off computed in seconds. That is the strongest
  public application.
* If FD multistarts keep reaching fewer optima as the dimension grows, report it as a
  quality result, with step-size sensitivity, not only as cost.

## Scaled band sweep (run 2026-11-26)

Script: difo-public `scripts/app_band_sweep.py` (report: `app_band_sweep_report.py`). Raw
output and the full per-band table: [`data/app-band-sweep/`](data/app-band-sweep/)
(`report.md`, one JSON per tool and variant with every start). Protocol as in the pilot
(L-BFGS-B in the unit box, `ftol 1e-12`, `gtol 1e-9`, `maxiter 200`, 100 log-spaced
frequencies per band), 24 one-octave bands from 30–60 Hz to 2–4 kHz, 64 starts per band
drawn with `default_rng([0, band])`. Two variants:

* **dc**: stock aLIGO (DC readout); SRM reflectivity and tuning, squeezing angle, PRM (4 params).
* **bhd**: aLIGO whose dark port goes through a directional beamsplitter to a 50/50 balanced
  homodyne with a 10 mW local oscillator; the LO phase (readout quadrature) is a fifth
  parameter; no end-mirror DC offset. At LO phase 90° and the stock design it reproduces the DC
  readout's score (−54.39136 on 1–4 kHz). Adjoint gradients checked against central
  differences at the stock design and three random designs (agreement to 1e-8 relative or
  better, except 6e-5 on one coordinate at the truncation level).

**Timing caveat.** The Mac ran at one-minute load 9–135 during these runs (another local
experiment); wall times below are recorded but are **not for the paper**. The quiet rerun is
step 5 of `scripts/run_quiet_benchmarks.sh`. Simulator-call counts do not depend on load.

| variant | tool | wall (loaded) | simulator calls | bands at the global best (1e-3) |
|---|---|---:|---:|---:|
| dc | difo | 200 s | 68,770 | 24/24 |
| dc | differometor 0.0.6 | 2,349 s | 71,494 | 24/24 |
| dc | difo-FD | 591 s | 419,140 | 24/24 |
| dc | Finesse FD (**projection**: calls × 10.2 ms) | ≈ 4,300 s | 419,140 | n/a |
| bhd | difo | 433 s | 120,932 | 24/24 |
| bhd | differometor 0.0.6 | 3,997 s | 122,362 | 24/24 |
| bhd | difo-FD | 1,528 s | 825,168 | 24/24 |
| bhd | Finesse FD (**projection**) | ≈ 8,400 s | 825,168 | n/a |

The projection uses Finesse 3.0.2's warm aLIGO evaluation (10.2 ms, 100 f, `docs/benchmarks.md`);
Finesse 3.0.3 on this loaded machine measured 9.0 ms minimum and 19.7 ms median. Finesse
does not run BHD in this comparison, so the bhd projection reuses the DC per-call cost.

**Findings.**
* **Detuned signal recycling is selected below ~400 Hz.** In both variants the optimum leaves
  tuned RSE (SRM tuning −90°) by +7° to +23° in the bands from 30 Hz to ~200 Hz, falls
  smoothly to < 0.1° by ~400–800 Hz, and is tuned above ~800 Hz. The pilot's 1–4 kHz band
  sits in the tuned region, which is why it saw no detuning. With the readout quadrature
  free (bhd), the LO phase leaves the DC-readout value of ±90° below ~300 Hz.
* **The readout quadrature pays at low frequency.** bhd beats dc by 0.08–0.18 in mean ln
  sensitivity at 30–104 Hz (8–16 % lower geometric-mean ASD), ties at 62–150 Hz (both reach
  the same optimum), gains 0.09–0.11 again at 90–215 Hz and 0.06 → 0.01 from 129 to 373 Hz,
  and matches dc above ~400 Hz.
* **Same optima for every tool.** All three gradient sources reach the global best in all
  48 band-variant cells; the fraction of starts that do is similar (forward differences are
  not worse at 4–5 parameters, unlike the pilot's 6-parameter 4/32 vs 13/32).
* **Cost.** Exact gradients need 6–7× fewer simulator calls than forward differences.
  difo's wall clock was 9–12× below differometor's and 20× below the Finesse FD projection
  (loaded machine; ratios to be confirmed on the quiet run).
* **Several optima sit on bounds** (SRM reflectivity 0.5 below 60 Hz and 130–310 Hz, PRM 0.9
  below 105 Hz). That is the model trading arm power against radiation-pressure noise; the
  bounds, not physics, set those values.

**Still missing before the figure goes in the paper:** optical-spring stability and arm power
of the detuned optima (not in the model; flag unstable designs), Finesse re-evaluation of the
dc optima (`finesse_reference.reference`), quiet-machine timing, and repeats over three
start seeds. Speed does not yet decide feasibility at this size: difo needs minutes and
differometor about an hour. The gap matters at Voyager's 74 parameters (item 2 of the
scaled design), where forward differences cost 75 calls per gradient.
