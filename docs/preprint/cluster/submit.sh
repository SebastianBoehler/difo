#!/bin/bash
# submit.sh TASK SRC_TARBALL : held-submit controller for the difo quiet-node job on Galvani
# (ops contract docs/operations/mlcloud.md: lock, nonce, no-clobber ledger, hash-checked stdin
# bytes, --hold, scontrol verification of every frozen field, release of that exact job only).
set -euo pipefail
umask 077
BASE=/mnt/lustre/work/gehler/gfh527/difo-preprint
CTRL=/mnt/lustre/work/gehler/gfh527/.learn2design/slurm-controller/difo-preprint
ACCOUNT=gehler PARTITION=v100-galvani QOS=normal CLUSTER=galvani
TASK=$1 SRC=$2
[[ "$TASK" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad task"; exit 2; }
mkdir -p -m 700 "$CTRL" "$CTRL/ledger" "$BASE/logs" "$BASE/runs"
exec 9>"$CTRL/lock-$TASK"; flock -n 9 || { echo "locked $TASK"; exit 3; }
LEDGER=$CTRL/ledger/$TASK.json
RUN=$BASE/runs/$TASK
[ -e "$LEDGER" ] && { echo "ledger exists for $TASK"; exit 4; }
[ -e "$RUN" ] && { echo "run folder exists for $TASK"; exit 4; }
LIVE=$(scontrol show config | awk -F= '/^ClusterName/{gsub(/ /,"",$2); print $2}')
[ "$LIVE" = "$CLUSTER" ] || { echo "not $CLUSTER"; exit 5; }
NONCE=$(python3 -c 'import uuid;print(uuid.uuid4().hex[:12])')
squeue -u "$USER" -h -o "%k" | grep -q -- "$NONCE" && exit 6
SCRIPT=$(cat "$BASE/cluster/${DIFO_SBATCH:-job.sbatch}")
SHA=$(printf '%s\n' "$SCRIPT" | sha256sum | cut -c1-64)
SRCSHA=$(sha256sum "$SRC" | cut -c1-64)
RUNNER_SHA=$(sha256sum "$BASE/cluster/${DIFO_RUNNER:-run_quiet_node.sh}" | cut -c1-64)
mkdir -m 700 "$RUN"
REPLY=$(printf '%s\n' "$SCRIPT" | sbatch --hold --parsable --job-name="difo-quiet-$TASK" --account="$ACCOUNT" \
  --partition="$PARTITION" --qos="$QOS" --comment="$NONCE" \
  --export=ALL,DIFO_RUN="$RUN",DIFO_SRC="$SRC",DIFO_BASE="$BASE")
JOB=${REPLY%%;*}
[[ "$JOB" =~ ^[0-9]+$ ]] || { echo "unexpected sbatch reply: $REPLY"; exit 7; }
set -o noclobber
printf '{"task":"%s","nonce":"%s","job_id":"%s","cluster":"%s","user":"%s","account":"%s","partition":"%s","qos":"%s","script_sha256":"%s","runner_sha256":"%s","source":"%s","source_sha256":"%s","run":"%s","submitted_utc":"%s"}\n' \
  "$TASK" "$NONCE" "$JOB" "$CLUSTER" "$USER" "$ACCOUNT" "$PARTITION" "$QOS" "$SHA" "$RUNNER_SHA" "$SRC" "$SRCSHA" "$RUN" \
  "$(date -u +%FT%TZ)" >"$LEDGER"
set +o noclobber
grep -q "\"job_id\":\"$JOB\"" "$LEDGER" || { echo "ledger readback failed"; exit 8; }
INFO=$(scontrol show job "$JOB")
ok=1
for want in "UserId=$USER(" "Account=$ACCOUNT" "Partition=$PARTITION" "QOS=$QOS" "Comment=$NONCE" "JobState=PENDING" "Reason=JobHeldUser"; do
  grep -qF -- "$want" <<<"$INFO" || { echo "verify failed: $want"; ok=0; }
done
if [ "$ok" != 1 ]; then
  printf '{"job_id":"%s","action":"rollback"}\n' "$JOB" >"$CTRL/ledger/$TASK.rollback.json"
  scancel "$JOB"
  exit 9
fi
scontrol release "$JOB"
echo "$TASK $JOB"
