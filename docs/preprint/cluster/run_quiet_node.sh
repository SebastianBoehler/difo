#!/bin/bash
# Quiet-node CPU measurements for the difo preprint (public setups only).
# Runs inside one exclusive Slurm allocation (job.sbatch). Inputs from the environment:
#   DIFO_RUN   private run folder (created 0700 by the controller)
#   DIFO_SRC   tarball of the difo-public commit under test
#   DIFO_BASE  folder holding bin/uv and the uv-managed Python
# Every measured process is pinned to one hardware thread per physical core of the allocation.
set -euo pipefail
umask 077
RUN=$DIFO_RUN
OUT=$RUN/out
SRC=$RUN/src
mkdir -p "$OUT" "$SRC"
tar xzf "$DIFO_SRC" -C "$SRC"
export PATH="$DIFO_BASE/bin:$PATH" UV_CACHE_DIR="$RUN/uv-cache" UV_PYTHON_INSTALL_DIR="$DIFO_BASE/uv-python"
export JAX_PLATFORMS=cpu DIFO_BENCH_LOCK="$RUN/bench.lock" DIFO_BENCH_DIFFEROMETOR=0.0.6 DIFO_BENCH_FINESSE=3.0.3
export MPLBACKEND=Agg PYTHONHASHSEED=0

# One hardware thread per physical core of the allocation.
CORES=$(python3 - <<'EOF'
import os
seen, keep = set(), []
for cpu in sorted(os.sched_getaffinity(0)):
    with open(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") as h:
        sib = h.read().strip()
    if sib not in seen:
        seen.add(sib)
        keep.append(cpu)
print(",".join(map(str, keep)))
EOF
)
PIN=(taskset -c "$CORES")
load() { cut -d' ' -f1-3 /proc/loadavg; }
step() {  # step NAME command...: time it and record the node load before and after
  local name=$1; shift
  local t0 l0; t0=$(date +%s.%N); l0=$(load)
  echo "[$(date -u +%FT%TZ)] start $name (load $l0)" >>"$OUT/log.txt"
  local rc=0
  "$@" || rc=$?
  printf '{"step":"%s","start_load":"%s","end_load":"%s","seconds":%.1f,"exit":%d}\n' \
    "$name" "$l0" "$(load)" "$(awk -v a="$(date +%s.%N)" -v b="$t0" "BEGIN{print a-b}")" "$rc" >>"$OUT/steps.jsonl"
  return 0
}

# Machine identity.
{
  echo "slurm_job=$SLURM_JOB_ID node=$SLURMD_NODENAME cpus_on_node=${SLURM_CPUS_ON_NODE:-?}"
  echo "pinned_cores=$CORES"
  echo "load=$(load)"
  uname -a
  lscpu
  numactl -H 2>/dev/null || true
  grep -m1 MHz /proc/cpuinfo || true
  cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor 2>/dev/null || echo "governor: n/a"
  ldd --version | head -1
  gcc --version | head -1
  uv --version
} >"$OUT/machine.txt" 2>&1

cd "$SRC"
uv python install 3.12 >"$OUT/uv-python.txt" 2>&1
PYD=$(uv python find 3.12)
# A combined environment for the drivers and the single-process scripts, then compare.py's
# four (difo, difo-jax, differometor, finesse) plus its tools environment.
TOOLS=$RUN/tools
uv venv -q --python "$PYD" "$TOOLS"
uv pip install -q --python "$TOOLS/bin/python" "$SRC[jax]" differometor==0.0.6 finesse==3.0.3 scipy ipython
PY=$TOOLS/bin/python
"$PY" -c "from difo import _native; assert _native.available(), 'native kernel missing'"
step envs "$PY" scripts/compare.py envs --root "$RUN/compare" --difo "$SRC" --fresh
cp "$RUN/compare/envs.json" "$OUT/compare-envs.json" 2>/dev/null || true
for env in "$RUN"/compare/envs/* "$TOOLS"; do
  echo "== $env"; uv pip freeze --python "$env/bin/python"
done >"$OUT/freeze.txt"
step prepare "$PY" scripts/compare.py prepare --root "$RUN/compare"

# 1. Tuned finite differences against the adjoint (aLIGO, Voyager, a fresh-seed UIFO grid).
STEPS=$("$PY" -c "import numpy as np; print(' '.join(f'{s:.3g}' for s in np.logspace(-15, 0, 31)))")
for case in aligo voyager uifo3-147374465; do
  step "fd-$case" "${PIN[@]}" "$PY" scripts/fd_baseline.py --case "$case" --steps $STEPS --designs 4 --reps 7 \
    --finesse "$RUN/compare/recipes" >"$OUT/fd_$case.json"
done

# 2. Cavity chain, five fresh processes per tool.
for rep in 1 2 3 4 5; do
  for tool in difo differometor finesse; do
    step "chain-$tool-$rep" "${PIN[@]}" "$PY" scripts/scaling_chain.py --tool "$tool" \
      --sizes 1 2 4 8 16 32 64 128 --points 100 --reps 7 >"$OUT/chain_${tool}_rep$rep.jsonl"
  done
done

# 3. Band sweep, start seed 0, one run at a time (timed).
for variant in dc bhd; do
  for tool in difo difo-fd differometor; do
    step "band-$tool-$variant-s0" "${PIN[@]}" "$PY" scripts/app_band_sweep.py --tool "$tool" --variant "$variant" \
      --seed 0 --out "$OUT/band_${tool}_${variant}_s0.json"
  done
done

# 4. Three-tool comparison (timings), then the accuracy pass at 100 frequencies.
step compare-run "${PIN[@]}" "$PY" scripts/compare.py run --root "$RUN/compare" --reps 5 --batch-reps 5 \
  --points 100 1000 --budget 2
step compare-accuracy "${PIN[@]}" "$PY" scripts/compare.py accuracy --root "$RUN/compare" --accuracy-points 100
step compare-report "$PY" scripts/compare.py report --root "$RUN/compare" --out "$OUT/compare"
cp -R "$RUN/compare/raw" "$OUT/compare-raw"
cp -R "$RUN/compare/accuracy" "$OUT/compare-accuracy" 2>/dev/null || true

# 5. Band sweep, start seeds 1 and 2 (not timed; parallel).
JOBS=()
for seed in 1 2; do
  for variant in dc bhd; do
    for tool in difo difo-fd differometor; do
      JOBS+=("$tool $variant $seed")
    done
  done
done
printf '%s\n' "${JOBS[@]}" | step band-seeds xargs -P 12 -L 1 bash -c \
  '"$0" scripts/app_band_sweep.py --tool "$1" --variant "$2" --seed "$3" --out "'"$OUT"'/band_$1_$2_s$3.json"' "$PY"

echo "load_at_end=$(load)" >>"$OUT/machine.txt"
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS)
echo "[$(date -u +%FT%TZ)] done" >>"$OUT/log.txt"
