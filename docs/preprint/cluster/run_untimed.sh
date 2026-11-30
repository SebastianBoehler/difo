#!/bin/bash
# Untimed part of the difo preprint cluster work: the accuracy pass of compare.py at 100
# frequencies and the band sweep with start seeds 1 and 2 (difo, difo-fd, differometor; dc and bhd).
# Nothing here is a timing; it runs on a shared node. Inputs as in run_quiet_node.sh.
set -euo pipefail
umask 077
RUN=$DIFO_RUN; OUT=$RUN/out; SRC=$RUN/src
mkdir -p "$OUT" "$SRC"
tar xzf "$DIFO_SRC" -C "$SRC"
export PATH="$DIFO_BASE/bin:$PATH" UV_CACHE_DIR="$RUN/uv-cache" UV_PYTHON_INSTALL_DIR="$DIFO_BASE/uv-python"
export JAX_PLATFORMS=cpu DIFO_BENCH_LOCK="$RUN/bench.lock" DIFO_BENCH_DIFFEROMETOR=0.0.6 DIFO_BENCH_FINESSE=3.0.3 MPLBACKEND=Agg
step() { local name=$1; shift; local t0 rc=0; t0=$(date +%s); echo "[$(date -u +%FT%TZ)] start $name" >>"$OUT/log.txt"
  "$@" || rc=$?; printf '{"step":"%s","seconds":%d,"exit":%d}\n' "$name" "$(($(date +%s)-t0))" "$rc" >>"$OUT/steps.jsonl"; }
{ echo "slurm_job=$SLURM_JOB_ID node=$SLURMD_NODENAME cpus=${SLURM_CPUS_PER_TASK:-?}"; lscpu | grep "Model name"; } >"$OUT/machine.txt"
cd "$SRC"
uv python install 3.12 >/dev/null 2>&1
PYD=$(uv python find 3.12)
TOOLS=$RUN/tools
uv venv -q --python "$PYD" "$TOOLS"
uv pip install -q --python "$TOOLS/bin/python" "$SRC[jax]" differometor==0.0.6 finesse==3.0.3 scipy ipython
PY=$TOOLS/bin/python
step envs "$PY" scripts/compare.py envs --root "$RUN/compare" --difo "$SRC" --fresh
for env in "$RUN"/compare/envs/* "$TOOLS"; do echo "== $env"; uv pip freeze --python "$env/bin/python"; done >"$OUT/freeze.txt"
step prepare "$PY" scripts/compare.py prepare --root "$RUN/compare"
# Band seeds first (long), two threads per run so the twelve runs share the allocation.
JOBS=()
for seed in 1 2; do for variant in dc bhd; do for tool in difo difo-fd differometor; do JOBS+=("$tool $variant $seed"); done; done; done
export OMP_NUM_THREADS=2 DIFO_NATIVE_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=2"
printf '%s\n' "${JOBS[@]}" | step band-seeds xargs -P 12 -L 1 bash -c \
  '"$0" scripts/app_band_sweep.py --tool "$1" --variant "$2" --seed "$3" --out "'"$OUT"'/band_$1_$2_s$3.json"' "$PY" &
SEEDS=$!
unset OMP_NUM_THREADS DIFO_NATIVE_THREADS XLA_FLAGS
step compare-accuracy "$PY" scripts/compare.py accuracy --root "$RUN/compare" --accuracy-points 100 --no-lock
cp -R "$RUN/compare/accuracy" "$OUT/compare-accuracy" 2>/dev/null || true
wait $SEEDS
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
echo "[$(date -u +%FT%TZ)] done" >>"$OUT/log.txt"
