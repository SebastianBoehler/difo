#!/bin/bash
#SBATCH --account=gehler
#SBATCH --partition=v100-galvani
#SBATCH --qos=normal
#SBATCH --dependency=afterany:3177671
#SBATCH --nodelist=galvani-cn060
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=0-20:00:00
#SBATCH --output=/mnt/lustre/work/gehler/gfh527/difo-preprint/logs/%x-%j.out
#SBATCH --error=/mnt/lustre/work/gehler/gfh527/difo-preprint/logs/%x-%j.err
# difo preprint: quiet-node follow-up, differometor on one thread (whole node, exclusive).
# Versioned in differometor-fast docs/preprint/cluster/. Variables come from submit.sh.
set -euo pipefail
umask 077
exec bash "$DIFO_BASE/cluster/run_followup.sh"
