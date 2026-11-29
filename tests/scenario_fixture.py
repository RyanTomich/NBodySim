"""Generate deterministic input files for simulation tests."""

from pathlib import Path
import subprocess
import sys


def write_uniform_scenario(path, *, bodies=1000, max_acceleration=2):
    generator = Path(__file__).resolve().parents[1] / "gen-scenario/gen_uniform_scenario.py"
    subprocess.run(
        [sys.executable, str(generator), "--n", str(bodies), "--L", "10",
         "--w-min", "1", "--w-max", "100", "--v-max", "3",
         "--a-max", str(max_acceleration), "--seed", "42", "--output", str(path)],
        check=True, stdout=subprocess.DEVNULL,
    )
