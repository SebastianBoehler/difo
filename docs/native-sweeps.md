# Native CPU sweeps, 12 December 2026

We compared the native C++ kernel at [6267518](https://github.com/SebastianBoehler/difo/commit/6267518707f27eb722cfa68a950ce94c5d18cbbc)
with [2d13506](https://github.com/SebastianBoehler/difo/commit/2d13506fc6942ba9ef7d212b7fcbac942ea818dd).
The [README](../README.md#native-cpu-speedups) reports the ratio of the two median wall times.
The [raw samples](profile/native-sweep-2026-12-12.json) give wall time and process CPU time
in milliseconds for each call.

## What changed

The kernel groups components that execute the same instructions and computes the reverse
pass only for outputs used by the model. Streamed gradients reuse the current frequency's
component values. The sparse solver skips multiplication by one.

Workers now claim independent designs as they finish. A forward call can split a single
sweep across up to five workers. This reduces elapsed time but can increase total CPU use.
For example, the optimized aLIGO forward call took 341 µs of wall time and consumed
979 µs of CPU time across workers.

## Measurement

The run used an Apple M4 Max, Python 3.13.2, NumPy 2.4.3 and the default CPU thread limit.
Other jobs shared the machine. We built the kernels with [build_native.py](../scripts/build_native.py)
and loaded them into separate native contexts in one Python process. We rotated the order
of the baseline, an intermediate build and the final build, reversing the order on alternate
iterations. The samples include the baseline and final build only.

We used the aLIGO and Voyager strain setups from [compare_cases.py](../scripts/compare_cases.py),
each with 100 frequencies from 5 Hz to 5 kHz. We generated four batches of 128 designs with
`designs` and seeds 12 through 15. After one warm-up per build and workload, we timed
180 single calls cycling through the first batch and 30 batch calls cycling through all four.

| Workload | Timed call |
|---|---|
| Forward | `difo.simulate` returning carrier, signal and noise |
| Value and gradient | `difo.value_and_grad` with `MeanLogSensitivity` |
| Batch forward and loss | `difo.simulate_batch` followed by `MeanLogSensitivity.value` |
| Batch value and gradient | `difo.value_and_grad` with the same loss across the batch |

## Numerical checks

We checked exact array equality between the baseline and final builds for all ten cases in
`compare_cases.CASES`. Each case used 103 sweep points and 11 designs, with both real
parameters and a complex perturbation. Checks covered single and batched optical outputs,
losses, gradients and vector-Jacobian products. The separate [accuracy tests](../tests/test_accuracy.py)
compare against extended-precision reference results.

The [three-tool comparison](benchmarks.md) used a different benchmark protocol and an earlier
difo wheel. These native timings do not measure changes to JAX, CUDA or competing simulators.
