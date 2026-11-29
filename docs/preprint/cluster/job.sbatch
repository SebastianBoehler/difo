#!/bin/bash
#SBATCH --account=gehler
#SBATCH --partition=v100-galvani
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --gres=gpu:1
#SBATCH --mem=0
#SBATCH --time=1-12:00:00
#SBATCH --output=/mnt/lustre/work/gehler/gfh527/difo-preprint/logs/%x-%j.out
#SBATCH --error=/mnt/lustre/work/gehler/gfh527/difo-preprint/logs/%x-%j.err
# difo preprint: quiet-node CPU measurements (whole node, exclusive; the GPUs stay idle).
# Versioned in differometor-fast docs/preprint/cluster/. Variables come from submit.sh.
set -euo pipefail
umask 077
exec bash "$DIFO_BASE/cluster/run_quiet_node.sh"
