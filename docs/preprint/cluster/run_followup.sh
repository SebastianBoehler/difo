#!/bin/bash
# Follow-up on the quiet node: differometor with one thread (its JAX CPU backend oversubscribes with
# 32), timed and pinned as in run_quiet_node.sh: the cavity chain (five fresh processes) and the
# band sweep, start seed 0, DC and homodyne. Reuses the environment of the quiet run when present.
set -euo pipefail
umask 077
RUN=$DIFO_RUN; OUT=$RUN/out; SRC=$RUN/src
mkdir -p "$OUT" "$SRC"
tar xzf "$DIFO_SRC" -C "$SRC"
export PATH="$DIFO_BASE/bin:$PATH" UV_CACHE_DIR="$RUN/uv-cache" UV_PYTHON_INSTALL_DIR="$DIFO_BASE/uv-python"
export JAX_PLATFORMS=cpu MPLBACKEND=Agg PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DIFO_NATIVE_THREADS=1 \
  XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
CORES=$(python3 - <<'PY'
import os
seen, keep = set(), []
for cpu in sorted(os.sched_getaffinity(0)):
    sib = open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read().strip()
    if sib not in seen:
        seen.add(sib); keep.append(cpu)
print(keep[0])
PY
)
PIN=(taskset -c "$CORES")
load() { cut -d' ' -f1-3 /proc/loadavg; }
step() { local name=$1; shift; local t0 l0 rc=0; t0=$(date +%s); l0=$(load)
  echo "[$(date -u +%FT%TZ)] start $name (load $l0)" >>"$OUT/log.txt"; "$@" || rc=$?
  printf '{"step":"%s","start_load":"%s","end_load":"%s","seconds":%d,"exit":%d}\n' "$name" "$l0" "$(load)" "$(($(date +%s)-t0))" "$rc" >>"$OUT/steps.jsonl"; }
{ echo "slurm_job=$SLURM_JOB_ID node=$SLURMD_NODENAME pinned_core=$CORES load=$(load)"; lscpu | grep "Model name"; } >"$OUT/machine.txt"
cd "$SRC"
uv python install 3.12 >/dev/null 2>&1
PYD=$(uv python find 3.12)
TOOLS=$RUN/tools
uv venv -q --python "$PYD" "$TOOLS"
uv pip install -q --python "$TOOLS/bin/python" "$SRC[jax]" differometor==0.0.6 finesse==3.0.3 scipy ipython
PY=$TOOLS/bin/python
uv pip freeze --python "$PY" >"$OUT/freeze.txt"
for rep in 1 2 3 4 5; do
  step "chain-differometor-1t-$rep" "${PIN[@]}" "$PY" scripts/scaling_chain.py --tool differometor \
    --sizes 1 2 4 8 16 32 64 128 --points 100 --reps 7 >"$OUT/chain_differometor_1t_rep$rep.jsonl"
done
for variant in dc bhd; do
  step "band-differometor-$variant-s0-1t" "${PIN[@]}" "$PY" scripts/app_band_sweep.py --tool differometor \
    --variant "$variant" --seed 0 --out "$OUT/band_differometor_${variant}_s0_1t.json"
done
echo "load_at_end=$(load)" >>"$OUT/machine.txt"
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
echo "[$(date -u +%FT%TZ)] done" >>"$OUT/log.txt"
