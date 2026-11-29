#!/bin/bash
# Quiet Apple-silicon timings for the difo preprint: the same steps as the cluster job
# (../cluster/run_quiet_node.sh), on this Mac, while nothing else runs.
#
#   docs/preprint/mac/run_idle_mac.sh [--force]
#
# Before starting: plug in power, quit every app (browsers, IDEs, Docker, agents, Spotlight
# indexing), keep the lid open. The script refuses to start when the one-minute load average
# is above 1.0 (override with --force, recorded). It keeps the Mac awake (caffeinate), records
# the load average before and after every step, and writes everything to
# docs/preprint/data/quiet-mac-<UTC stamp>/. Expected duration: 10-14 h.
# Source under test: the difo-public checkout next to this repository (its HEAD commit).
set -euo pipefail
umask 077
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRIVATE="$(cd "$HERE/../../.." && pwd)"
SRC="${DIFO_PUBLIC:-$(cd "$PRIVATE/../difo-public" && pwd)}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$PRIVATE/docs/preprint/data/quiet-mac-$STAMP"
RUN="${TMPDIR:-/tmp}/difo-quiet-mac-$STAMP"
FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1
load1() { sysctl -n vm.loadavg | awk '{print $2}'; }
loads() { sysctl -n vm.loadavg | tr -d '{}' | xargs; }
if [ "$FORCE" = 0 ] && awk -v l="$(load1)" 'BEGIN { exit !(l > 1.0) }'; then
  echo "one-minute load is $(load1): close other work and retry, or pass --force" >&2
  exit 1
fi
command -v uv >/dev/null || { echo "needs uv" >&2; exit 1; }
[ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ] || { echo "difo-public has uncommitted changes" >&2; exit 1; }
mkdir -p "$OUT" "$RUN"
export JAX_PLATFORMS=cpu DIFO_BENCH_LOCK="$RUN/bench.lock" DIFO_BENCH_DIFFEROMETOR=0.0.6 DIFO_BENCH_FINESSE=3.0.3
export MPLBACKEND=Agg PYTHONHASHSEED=0

step() {  # step NAME command...
  local name=$1; shift
  local t0 l0 rc=0; t0=$(date +%s); l0=$(loads)
  echo "[$(date -u +%FT%TZ)] start $name (load $l0)" | tee -a "$OUT/log.txt"
  "$@" || rc=$?
  printf '{"step":"%s","start_load":"%s","end_load":"%s","seconds":%d,"exit":%d}\n' \
    "$name" "$l0" "$(loads)" "$(($(date +%s) - t0))" "$rc" >>"$OUT/steps.jsonl"
}

{
  echo "stamp=$STAMP force=$FORCE"
  echo "difo_public_commit=$(git -C "$SRC" rev-parse HEAD)"
  echo "load_at_start=$(loads)"
  sysctl -n machdep.cpu.brand_string
  echo "perf_cores=$(sysctl -n hw.perflevel0.physicalcpu) eff_cores=$(sysctl -n hw.perflevel1.physicalcpu) memory=$(sysctl -n hw.memsize)"
  sw_vers
  pmset -g batt | head -2
  uv --version
} >"$OUT/machine.txt" 2>&1

# Keep the Mac awake for the whole run.
caffeinate -dimsu -w $$ &

cd "$SRC"
TOOLS=$RUN/tools
uv venv -q --python 3.12 "$TOOLS"
uv pip install -q --python "$TOOLS/bin/python" "$SRC[jax]" differometor==0.0.6 finesse==3.0.3 scipy ipython
PY=$TOOLS/bin/python
"$PY" -c "from difo import _native; assert _native.available(), 'native kernel missing'"
step envs "$PY" scripts/compare.py envs --root "$RUN/compare" --difo "$SRC" --fresh
for env in "$RUN"/compare/envs/* "$TOOLS"; do echo "== $env"; uv pip freeze --python "$env/bin/python"; done >"$OUT/freeze.txt"
step prepare "$PY" scripts/compare.py prepare --root "$RUN/compare"

STEPS=$("$PY" -c "import numpy as np; print(' '.join(f'{s:.3g}' for s in np.logspace(-15, 0, 31)))")
for case in aligo voyager uifo3-147374465; do
  step "fd-$case" "$PY" scripts/fd_baseline.py --case "$case" --steps $STEPS --designs 4 --reps 7 \
    --finesse "$RUN/compare/recipes" >"$OUT/fd_$case.json"
done
for rep in 1 2 3 4 5; do
  for tool in difo differometor finesse; do
    step "chain-$tool-$rep" "$PY" scripts/scaling_chain.py --tool "$tool" --sizes 1 2 4 8 16 32 64 128 \
      --points 100 --reps 7 >"$OUT/chain_${tool}_rep$rep.jsonl"
  done
done
for variant in dc bhd; do
  for tool in difo difo-fd differometor; do
    step "band-$tool-$variant-s0" "$PY" scripts/app_band_sweep.py --tool "$tool" --variant "$variant" --seed 0 \
      --out "$OUT/band_${tool}_${variant}_s0.json"
  done
done
step compare-run "$PY" scripts/compare.py run --root "$RUN/compare" --reps 5 --batch-reps 5 --points 100 1000 --budget 2
step compare-report "$PY" scripts/compare.py report --root "$RUN/compare" --out "$OUT/compare"
cp -R "$RUN/compare/raw" "$OUT/compare-raw"
echo "load_at_end=$(loads)" >>"$OUT/machine.txt"
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 shasum -a 256 >SHA256SUMS)
echo "done: $OUT  (commit it: git add docs/preprint/data/quiet-mac-$STAMP)"
