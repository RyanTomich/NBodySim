#!/usr/bin/env bash
# Submit one independent job per experiment/input, using the current build environment.
set -euo pipefail
usage() {
    echo "Usage: bash bench/submit_evaluation.sh comparison|force|distribution|all [--data ROOT] [--time LIMIT] [--partition NAME]"
    echo "Each job requests 4 GiB and 1 hour, or 4 hours for 100,000-body comparisons. --time can extend these limits."
    echo "Repeat the same command to submit unfinished inputs. Completed results are under ROOT/<evaluation-id>/."
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
case ${1:-} in
    all) experiments=(force comparison distribution) ;;
    scaling) experiments=(comparison) ;;
    force|comparison|distribution) experiments=("$1") ;;
    *) usage >&2; exit 2 ;;
esac
shift
data=results/evaluation
options=()
requested_time=
while (( $# )); do
    case $1 in
        --data) data=${2:?Missing data directory}; shift 2 ;;
        --time) requested_time=${2:?Missing Slurm time limit}; shift 2 ;;
        --partition) options+=("$1=${2:?Missing Slurm partition}"); shift 2 ;;
        *) usage >&2; exit 2 ;;
    esac
done
# Compare numeric Slurm limits in minutes. Pass special values through to sbatch.
requested_minutes=0
if [[ -n $requested_time ]]; then
    requested_minutes=$(awk -v limit="$requested_time" 'BEGIN {
        if (limit !~ /^([0-9]+-)?[0-9]+(:[0-9]+)?(:[0-9]+)?$/) { print 0; exit }
        if (split(limit, day, "-") == 2) {
            split(day[2], t, ":")
            minutes = day[1] * 1440 + t[1] * 60 + t[2] + t[3] / 60
        } else {
            fields = split(limit, t, ":")
            minutes = fields == 3 ? t[1] * 60 + t[2] + t[3] / 60 : t[1] + t[2] / 60
        }
        printf "%.0f\n", int(minutes) + (minutes > int(minutes))
    }')
fi
for binary in build/distribution_bench build/nbody_force; do
    [[ -x $binary && -f $binary.build.txt ]] && grep -qx OPENMP=1 "$binary.build.txt" || {
        echo "Build $binary with OPENMP=1 before submitting." >&2; exit 1;
    }
done
python3 -c 'import sys; assert sys.version_info >= (3, 8), "Python 3.8+ required"'
[[ $(gcc -dumpversion | cut -d. -f1) -ge 14 ]] || { echo "Load GCC 14+ before submission." >&2; exit 1; }
fingerprint=$(python3 bench/evaluate.py id)
echo "Evaluation root: $data/$fingerprint"
for experiment in "${experiments[@]}"; do
    inputs=$(python3 bench/evaluate.py list "$experiment" --for-submission "$data/$fingerprint")
    [[ -n $inputs ]] || continue
    active=$(squeue --noheader --user="$(id -un)" --format='%j' --states=PENDING,RUNNING,CONFIGURING,COMPLETING,SUSPENDED)
    while IFS=$'\t' read -r input cores job_name; do
        if grep -Fxq -- "$job_name" <<< "$active"; then
            echo "Already queued or running: $experiment $input"
            continue
        fi
        minutes=60
        if [[ $experiment == comparison && $input == */n100000 ]]; then minutes=240; fi
        limit=$minutes
        if [[ -n $requested_time ]] && (( requested_minutes == 0 || requested_minutes >= minutes )); then
            limit=$requested_time
        fi
        id=$(sbatch --parsable --job-name="$job_name" --cpus-per-task="$cores" --mem=4G --time="$limit" ${options[@]+"${options[@]}"} \
            bench/evaluate.sbatch "$experiment" "$input" --data "$data" --expect-id "$fingerprint")
        printf '%s %s %s\n' "$id" "$experiment" "$input"
    done <<< "$inputs"
done
