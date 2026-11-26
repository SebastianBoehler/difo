#!/bin/bash
# GPU first-call profile (A100 64 GB, Leonardo Booster): where difo's and differometor's first
# jitted call spends its time (trace / lower / XLA compile / run), program size, and cheap
# options (XLA autotune level, compilation parallelism, persistent cache, refinement off).
# scripts/compile_profile.py, public setups only. One GPU and 8 CPUs per step.
#SBATCH --job-name=difo-compile
#SBATCH --account=aifac_p02_1675
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=480G
#SBATCH --time=00:25:00
#SBATCH --output=/leonardo_work/AIFAC_P02_1675/l2d/runs/difo-compile/%x-%j.out
set -euo pipefail
umask 077
L=/leonardo_work/AIFAC_P02_1675/l2d
module load python/3.11.7
. $L/venv/bin/activate
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 DIFO_DEVICE=gpu JAX_PLATFORMS=cuda
S=$L/src/difo-public
export PYTHONPATH=$S/src
O=$L/runs/difo-compile/$SLURM_JOB_ID
mkdir -p $O
cd $S/scripts
nvidia-smi -L > $O/gpus.txt
python -c "import jax,differometor;print(jax.__version__, jax.devices(), jax.default_backend())" > $O/env.txt 2>&1
U=uifo:3:147374465@50
# cell OUT LABEL [XLA_FLAGS] -- compile_profile args ; every cell is its own process
cell() { local out=$1 label=$2 flags=$3; shift 3
  XLA_FLAGS="$flags" timeout 900 python compile_profile.py --label "$label" "$@" >> $O/$out.raw 2>> $O/$out.err || echo "FAIL $label" >> $O/$out.err; }
step() { srun --exclusive --ntasks=1 --gres=gpu:1 --cpus-per-task=8 --mem=115G --input=none \
  --output=$O/$1.log bash -c "$(declare -f cell); O=$O U=$U; $2" & }
step g0 'cell g0 default "" --tool difo --setup aligo
cell g0 autotune0 "--xla_gpu_autotune_level=0" --tool difo --setup aligo
cell g0 default "" --tool difo --setup voyager
cell g0 default "" --tool difo --setup $U
cell g0 cache-cold "" --tool difo --setup aligo --cache $O/cache-g0
cell g0 cache-warm "" --tool difo --setup aligo --cache $O/cache-g0'
step g1 'cell g1 default "" --tool differometor --setup aligo
cell g1 autotune0 "--xla_gpu_autotune_level=0" --tool differometor --setup aligo
cell g1 default "" --tool differometor --setup voyager
cell g1 default "" --tool differometor --setup $U
cell g1 cache-cold "" --tool differometor --setup aligo --cache $O/cache-g1
cell g1 cache-warm "" --tool differometor --setup aligo --cache $O/cache-g1'
step g2 'cell g2 parallelism1 "--xla_gpu_force_compilation_parallelism=1" --tool difo --setup aligo
cell g2 parallelism8 "--xla_gpu_force_compilation_parallelism=8" --tool difo --setup aligo
cell g2 no-refine "" --tool difo --setup aligo --core-refine 0 --carrier-refine 0
cell g2 core-refine1 "" --tool difo --setup aligo --core-refine 1
cell g2 dense "" --tool difo --setup aligo --kind dense'
step g3 'cell g3 default "" --tool difo --setup aligo --workload vmap --batch 32
cell g3 default "" --tool differometor --setup aligo --workload vmap --batch 32
cell g3 default "" --tool difo --setup $U --workload vmap --batch 32
cell g3 default "" --tool differometor --setup $U --workload vmap --batch 32
cell g3 cache-cold "" --tool difo --setup $U --workload vmap --batch 32 --cache $O/cache-g3
cell g3 cache-warm "" --tool difo --setup $U --workload vmap --batch 32 --cache $O/cache-g3'
wait
for f in $O/*.raw; do grep "^ROW " $f | cut -c5- > ${f%.raw}.jsonl || true; done
rm -rf $O/cache-g*
