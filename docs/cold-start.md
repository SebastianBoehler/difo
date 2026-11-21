# CPU cold-start profile

The `cold` profile prioritizes the first result on CPU. It runs sparse LU levels in
NumPy through a JAX host callback and uses an algebraic incidence-angle projection for
three optical component functions. The engine still computes forward and reverse-mode
derivatives through the same implicit linear solves.

## Enable the profile

```python
import differometor_fast as df

df.configure(profile="cold")
# Build the setup and call df.simulate as usual.
```

Call `configure` before the first JAX device query or computation. To select the profile
at import time, set `DIFFEROMETOR_FAST_PROFILE=cold`. For a CPU-only process on a machine
with accelerator plugins, also set `JAX_PLATFORMS=cpu` before importing JAX.

- The profile adds `--xla_backend_optimization_level=0` to `XLA_FLAGS`. JAXlib 0.9 and
  0.10 also get `--xla_cpu_use_fusion_emitters=false`. A process that can run on at most
  two CPUs also gets `--xla_cpu_parallel_codegen_split_count=1`, because splitting each
  program into 32 LLVM modules only adds compile time without parallel workers. Explicit
  flags take precedence.
  XLA settings apply across the process. A mixed or accelerator platform selection
  leaves these compiler settings alone.
- The profile enables synchronous CPU dispatch before backend initialization. It avoids
  a one-core deadlock when Python compiles a new program while a host callback runs.
  The callbacks also support nested `vmap`. If callback batching or synchronous CPU
  dispatch is unavailable, the profile uses the JAX sparse LU level loop on CPU.
  GPU and TPU use their existing level modes. An explicit `set_level_mode` takes
  precedence over the profile.
- If JAX has already initialized a backend, `configure` warns and skips the flags. The
  callback-free loop is used unless the package had already configured synchronous
  CPU dispatch. `configure(profile="default")` selects the default solver for future
  traces. Previously traced functions and process-wide XLA and dispatch settings retain
  their configuration. Use a fresh process to compare profiles.

The cold profile also evaluates each component function once on whole input columns
instead of under `vmap(vmap(...))`. Only functions whose scalar program contains
elementwise operations, small array literals and indexing qualify. They run with a
private copy of their module's functions, in which `standardize_output` stacks arrays.
Differometor's modules are not changed. A function that fails on columns uses `vmap`. On
the public UIFO fixture this shortens forward tracing by about 0.07 s and forward
compilation by about 0.1 s, and the outputs are identical bit for bit.

Under the cold profile, the public `run_build_step` runs Differometor's builder and
component functions with NumPy in place of `jax.numpy`. Eager JAX compiled 64 one-operation
programs for the public UIFO build (0.37–0.45 s); the NumPy build takes about 0.05 s. The
result still holds JAX arrays. The public UIFO fixture builds bit for bit. On Voyager, NumPy
rounds a few matrix entries one ulp differently, and `simulate` recomputes those entries,
so the outputs are identical. The swap of the two modules' `jnp` is process-wide while it
lasts, so other threads must not call Differometor's component functions during a cold
build. If the NumPy build raises, the JAX build runs instead. Differometor imports Plotly in
its package initializer. A lazy Plotly import (about 0.03 s) needs an upstream change and
remains in the standalone challenge patch. [`scripts/challenge_patch.py`](../scripts/challenge_patch.py)

## Official START Hack benchmark

Medians of three fresh processes per variant, interleaved on logical CPU 2. The runner
used Linux arm64 in Docker on an Apple M4 Max, JAX 0.9.0.1, float64, one numerical
thread, `--xla_cpu_multi_thread_eigen=false`, and the persistent compilation cache off.
The public 3×3 UIFO fixture evaluates 101 frequencies and differentiates 193 parameters.

| Phase | `c44f739` | Default | Cold |
|---|---:|---:|---:|
| Setup (s) | 0.955 | 0.909 | 0.862 |
| Trace, lower and compile (s) | 17.858 | 17.820 | 2.335 |
| Forward (s) | 0.0574 | 0.0635 | 0.1451 |
| Sensitivity (s) | 0.00058 | 0.00062 | 0.00047 |
| Gradient (s) | 0.0326 | 0.0329 | 0.1553 |
| **First-run total (s)** | **18.938** | **18.826** | **3.491** |
| Warm evaluation (ms) | 69.6 | 69.7 | 281.3 |

Setup includes imports, backend initialization, input parsing and building the setup.
First-run total includes host transfer. The report takes each phase median independently.
Cold was 5.39× faster on the first evaluation and took 4.04× as long per warm evaluation.
The forward, sensitivity and gradient programs had the same StableHLO hashes under
default and `c44f739`. All saved default arrays matched that baseline bit for bit.

The official sensitivity and finite-difference gradient checks passed in all nine
processes. Maximum absolute log-sensitivity error against the public reference was
`5.374238e-6` for default and `5.374242e-6` for cold. The official limit is `1e-5`.
Between cold and default, maximum pointwise relative sensitivity error was `5.34e-10`
and relative gradient L2 error was `5.71e-10`. The incidence-angle component values
and projection derivatives were also checked separately at `1e-12` relative tolerance.
When only the projection changed within the cold profile, the official fixture's
carrier, signal, noise, sensitivity and powers matched bit for bit. The gradient
difference had relative L2 error `2.86e-24` and maximum absolute error `1.76e-19`.

The earlier stock solver, measured before the forward refinement loop and 32-row dense
root, took 27.75 s for its first run and 68.0 ms warm. These are the maximum differences
from its saved outputs across the three current processes for each profile.

| Output and relative error metric | Default vs stock | Cold vs stock |
|---|---:|---:|
| Carrier (L2) | 0 | `2.04e-16` |
| Signal (L2) | `3.08e-10` | `2.53e-10` |
| Noise (L2) | `1.61e-10` | `2.28e-10` |
| Power (L2) | 0 | `2.33e-16` |
| Sensitivity (maximum pointwise) | `6.13e-10` | `4.34e-10` |
| Gradient (L2) | `1.02e-9` | `1.59e-9` |

The adapter closes over the setup arrays so the fast engine can read its concrete index
arrays. It calls the public drop-in API and retains the official timers and validator.
Use an unmodified challenge checkout. [`scripts/benchmark_challenge.py`](../scripts/benchmark_challenge.py)

```bash
for profile in default cold; do
  for repeat in 1 2 3; do
    taskset -c 2 env DIFFEROMETOR_FAST_PROFILE="$profile" PYTHONHASHSEED=0 \
      XLA_FLAGS=--xla_cpu_multi_thread_eigen=false PYTHONPATH=src \
      python scripts/benchmark_challenge.py /path/to/start-hack-munich-2026 \
      --cpus 1 --repeats 3 --output "results_${profile}_${repeat}.json" \
      --save-arrays "results_${profile}_${repeat}.npz"
  done
done
```
