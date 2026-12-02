#!/bin/bash
#SBATCH --job-name=nbody-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --threads-per-core=1

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export LC_ALL=C OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close
# Keep the allocation's physical-core request, but do not reapply it to the step.
# Engaging can reject that inherited step constraint despite an available allocation.
unset GOMP_CPU_AFFINITY SLURM_THREADS_PER_CORE
printf '%s allocation job=%s host=%s cpus=%s memory_mb=%s binding=threads,omp-cores/close\n' "$(date -u +%FT%TZ)" "$SLURM_JOB_ID" "$(hostname)" "$SLURM_CPUS_PER_TASK" "$SLURM_MEM_PER_NODE"
hostname
lscpu
lscpu -e=CPU,CORE,SOCKET,NODE
exec srun --immediate=60 --mem="${SLURM_MEM_PER_NODE:?Missing allocated memory}" --exact --nodes=1 --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --distribution=block:block --cpu-bind=verbose,threads --mem-bind=local --cpu-freq=Performance \
    python3 -u bench/engaging.py worker "$1" "$SLURM_ARRAY_TASK_ID"
