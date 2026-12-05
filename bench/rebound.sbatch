#!/bin/bash
#SBATCH --job-name=rebound-distribution
#SBATCH --array=0-4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --threads-per-core=1
#SBATCH --mem=4G
#SBATCH --time=12:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export LC_ALL=C OMP_DYNAMIC=FALSE OMP_PLACES=cores OMP_PROC_BIND=close
# Keep the allocation's physical-core request, but do not reapply it to the step.
# Engaging can reject that inherited step constraint despite an available allocation.
unset GOMP_CPU_AFFINITY SLURM_THREADS_PER_CORE
printf '%s allocation job=%s host=%s cpus=%s memory_mb=%s binding=cores/close\n' "$(date -u +%FT%TZ)" "$SLURM_JOB_ID" "$(hostname)" "$SLURM_CPUS_PER_TASK" "$SLURM_MEM_PER_NODE"
inputs=(pbbs_plummer/n4096 pbbs_shell/n4096 pbbs_kuzmin/n4096 galaxy_merger/n4096 spiral_merger/n4096)
input=${inputs[${SLURM_ARRAY_TASK_ID:?Missing array index}]}
exec srun --immediate=60 --mem="${SLURM_MEM_PER_NODE:?Missing allocated memory}" --exact --nodes=1 --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --distribution=block:block --cpu-bind=verbose,cores --mem-bind=local --cpu-freq=Performance \
    python3 -u bench/rebound.py run "$input" "$@" --threads "$SLURM_CPUS_PER_TASK"
