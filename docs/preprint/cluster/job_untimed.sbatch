#!/bin/bash
#SBATCH --account=gehler
#SBATCH --partition=v100-galvani
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=/mnt/lustre/work/gehler/gfh527/difo-preprint/logs/%x-%j.out
#SBATCH --error=/mnt/lustre/work/gehler/gfh527/difo-preprint/logs/%x-%j.err
# difo preprint: untimed accuracy pass and band-sweep seeds (shared node; the GPU stays idle).
# Versioned in differometor-fast docs/preprint/cluster/. Variables come from submit.sh.
set -euo pipefail
umask 077
exec bash "$DIFO_BASE/cluster/run_untimed.sh"
