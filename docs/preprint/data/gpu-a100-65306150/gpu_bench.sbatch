#!/bin/bash
# Public GPU benchmark (A100 64 GB, Leonardo Booster): difo vs differometor through the public API,
# scripts/bench_matrix.py, jit and vmap workloads, public setups only. One GPU per invocation.
#SBATCH --job-name=difo-gpu
#SBATCH --account=aifac_p02_1675
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=480G
#SBATCH --time=00:30:00
#SBATCH --output=/leonardo_work/AIFAC_P02_1675/l2d/runs/difo-gpu/%x-%j.out
set -euo pipefail
umask 077
L=/leonardo_work/AIFAC_P02_1675/l2d
module load python/3.11.7
. $L/venv/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 DIFO_DEVICE=gpu JAX_PLATFORMS=cuda
S=$L/src/difo-public
O=$L/runs/difo-gpu/$SLURM_JOB_ID
mkdir -p $O
cd $S/scripts
SET="aligo voyager uifo:3:147374465@50 uifo:3:751635400@50"
nvidia-smi -L > $O/gpus.txt
python -c "import jax,differometor;print(jax.__version__, jax.devices(), jax.default_backend())" > $O/env.txt 2>&1
run() { srun --exclusive --ntasks=1 --gres=gpu:1 --cpus-per-task=8 --mem=115G --input=none --output=$O/$1.log \
  python bench_matrix.py --workloads jit vmap --reps 10 --timeout 600 --out $O/$1.json "${@:2}" & }
run b8   --variants differometor difo=$S/src --setups $SET --batch 8
run b32  --variants differometor difo=$S/src --setups $SET --batch 32
run b128 --variants differometor difo=$S/src --setups $SET --batch 128
run hi   --variants differometor difo=$S/src --setups aligo@1000 voyager@1000 --batch 32
wait
