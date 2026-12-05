#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for threads in 4 8 16; do
    sbatch "$@" --cpus-per-task="$threads" bench/rebound.sbatch
done
