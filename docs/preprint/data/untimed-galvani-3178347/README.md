# Untimed companion run (job 3178347)

Shared node galvani-cn057 (24 CPUs, one idle V100 allocated), 2026-11-30, 8 h 57 min, COMPLETED 0:0.
Runner `../../cluster/run_untimed.sh`, source difo-public 9c84978, Finesse 3.0.3, differometor 0.0.6.
Nothing here is a timing.

* `accuracy.json`, `prepare.json`: `compare.py accuracy --accuracy-points 100` (every tool against
  Finesse 3.0.3's matrices solved in extended precision); the source of the paper's accuracy table.
* `band_<tool>_<variant>_s{1,2}.json`: band sweep from start seeds 1 and 2, twelve processes in
  parallel with two threads each (OMP/DIFO_NATIVE/XLA intra-op = 2).
