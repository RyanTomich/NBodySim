#!/bin/bash
#SBATCH --job-name=nbody-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --threads-per-core=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export LC_ALL=C OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close
unset GOMP_CPU_AFFINITY
exec srun --exact --nodes=1 --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:?Missing Slurm CPU allocation}" \
    --distribution=block:block --cpu-bind=verbose,cores --mem-bind=local --cpu-freq=Performance \
    python3 -u bench/evaluate.py run "$@"
