#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 bench/launch_timesteps.py "$@"
