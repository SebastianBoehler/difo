# Quiet-node CPU run (job 3177671)

One exclusive node (2x Intel Xeon Gold 5220, 36 cores, 3.9 GHz max, Linux 4.18), Slurm job 3177671,
started 2026-11-29T19:35Z; every measured process pinned with `taskset` to one hardware thread per
physical core of the allocation (32 cores, both sockets). Node load before the first measurement:
0.00. Source: difo-public commit 9c84978 (tarball sha256 c88a56de...7845e7); runner
`../../cluster/run_quiet_node.sh`, batch script `../../cluster/job.sbatch`, controller
`../../cluster/submit.sh`. Versions: Python 3.12.12, differometor 0.0.6, Finesse 3.0.3 (`freeze.txt`).
`steps.jsonl` records the one-, five- and fifteen-minute load before and after every step.

* `fd_<case>.json` (`scripts/fd_baseline.py`): central-difference step sweep per parameter class,
  tuned and rule-of-thumb errors, held-out designs, and timings over seven repetitions.
  **`time_difo_value` is invalid in these files**: it repeats the identical input, which difo serves
  from its result cache (fixed in difo-public e5288a2). The per-evaluation cost follows from
  `time_difo_central_fd` / (2 P), which uses distinct inputs. The adjoint and Finesse timings are
  unaffected. Finesse's Voyager loss is a surrogate (its recipe has no balanced-homodyne output;
  `finesse_vs_difo_loss` = 1.9e-3), so only its Voyager timing is meaningful.
* `chain_<tool>_rep<k>.jsonl` (`scripts/scaling_chain.py`): five fresh processes per tool, each the
  median of seven calls per size.
* `band_<tool>_<variant>_s<seed>.json` (`scripts/app_band_sweep.py`): seed 0 timed (one run at a time);
  seeds 1 and 2 run in parallel afterwards, so their times are not measurements.
* `compare/`, `compare-raw/`: the three-tool comparison (`scripts/compare.py`), with the accuracy pass
  at 100 frequencies.

**Outcome.** The job ended at its 36 h limit (Slurm TIMEOUT, 2026-12-01T07:36Z) during the final,
untimed seed step, which is superseded by job 3178347. `compare.py run` completed every cell; 8
sessions failed (differometor batches above the 24 GiB cap; see `compare-raw`). differometor's
homodyne band sweep (seed 0) was stopped after five bands in 9.5 h (step exit 143; its 32 XLA
threads oversubscribe, see job 3180934 for one thread). The load averages recorded between steps on
this exclusive node are the decaying averages of the benchmark's own preceding processes.
`compare-accuracy` truths (`.npz`) are not kept (`compare/accuracy.json` holds the result).
`SHA256SUMS` was written off-cluster after transfer.
