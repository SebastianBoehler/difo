# Follow-up on the quiet node (job 3180934): differometor on one thread

Same exclusive node as job 3177671 (galvani-cn060, Xeon Gold 5220), started 2026-12-01T07:36Z after
it; every process pinned to one core with OMP/OpenBLAS/MKL/XLA intra-op threads = 1. Runner
`../../cluster/run_followup.sh`, source difo-public 9c84978. The load average recorded at the first
step (87) is the decaying average of job 3177671's processes, which Slurm had just terminated; it
falls to 1.0 within the first steps.

* `chain_differometor_1t_rep{1..5}.jsonl`: complete (five fresh processes, 538-542 s each).
* `band_differometor_{dc,bhd}_s0_1t.json`: still running when this copy was taken
  (2026-12-01 ~09:00Z); pull them from the run folder once the job has finished.
