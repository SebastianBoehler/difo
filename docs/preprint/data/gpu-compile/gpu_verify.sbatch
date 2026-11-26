#!/bin/bash
# Check of the bench_matrix --platform fix on the GPU, and first-call totals with
# XLA autotuning off (--xla_gpu_autotune_level=0): difo and differometor, jit, public setups.
#SBATCH --job-name=difo-verify
#SBATCH --account=aifac_p02_1675
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=115G
#SBATCH --time=00:20:00
#SBATCH --output=/leonardo_work/AIFAC_P02_1675/l2d/runs/difo-compile/%x-%j.out
set -euo pipefail
umask 077
L=/leonardo_work/AIFAC_P02_1675/l2d
module load python/3.11.7
. $L/venv/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 DIFO_DEVICE=gpu
unset JAX_PLATFORMS
S=$L/src/difo-public
O=$L/runs/difo-compile/$SLURM_JOB_ID
mkdir -p $O
cd $S/scripts
SET="aligo voyager uifo:3:147374465@50"
python bench_matrix.py --platform cuda --variants differometor difo=$S/src --setups $SET --workloads jit --reps 10 --out $O/default.json > $O/default.log 2>&1
XLA_FLAGS=--xla_gpu_autotune_level=0 python bench_matrix.py --platform cuda --variants differometor difo=$S/src --setups $SET --workloads jit --reps 10 --out $O/autotune0.json > $O/autotune0.log 2>&1
# without --platform and without JAX_PLATFORMS: inherits, so JAX picks the GPU; backend recorded
python bench_matrix.py --variants difo=$S/src --setups aligo --workloads jit --reps 3 --out $O/inherit.json > $O/inherit.log 2>&1
