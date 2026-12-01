#!/usr/bin/env bash
# Submit one independent job per experiment/input, using the current build environment.
set -euo pipefail
usage() {
    echo "Usage: bash bench/submit_evaluation.sh force|scaling|all --data ROOT [--time LIMIT] [--partition NAME]"
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
case ${1:-} in
    all) experiments=(force scaling) ;;
    force|scaling) experiments=("$1") ;;
    *) usage >&2; exit 2 ;;
esac
shift
data=''
options=()
while (( $# )); do
    case $1 in
        --data) data=${2:?Missing data directory}; shift 2 ;;
        --time|--partition) options+=("$1=${2:?Missing Slurm option value}"); shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done
[[ -n $data ]] || { usage >&2; exit 2; }
for binary in build/distribution_bench build/nbody_force; do
    [[ -x $binary && -f $binary.build.txt ]] && grep -qx OPENMP=1 "$binary.build.txt" || {
        echo "Build $binary with OPENMP=1 before submitting." >&2; exit 1;
    }
done
for experiment in "${experiments[@]}"; do
    cores=8
    if [[ $experiment == scaling ]]; then cores=16; fi
    inputs=$(python3 bench/evaluate.py list "$experiment")
    while IFS= read -r input; do
        id=$(sbatch --parsable --cpus-per-task="$cores" ${options[@]+"${options[@]}"} \
            bench/evaluate.sbatch "$experiment" "$input" --data "$data")
        printf '%s %s %s\n' "$id" "$experiment" "$input"
    done <<< "$inputs"
done
