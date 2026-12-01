import csv
import json
import math
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "bench/run_distributions.sh"
BINARY = ROOT / "build/distribution_bench"
INPUTS = ROOT / "gen-scenario/inputs"


class DistributionSuiteTests(unittest.TestCase):
    def test_discovers_saved_inputs(self):
        listed = subprocess.check_output([RUNNER, "--list"], cwd=ROOT, text=True)
        expected = {
            str(path) for path in INPUTS.glob("*/*.txt")
            if path.parent.name not in {"generated", "rebuilt"}
        }
        self.assertEqual(len(expected), 88)
        self.assertCountEqual(listed.splitlines(), expected)

    def test_source_solvers_on_saved_input(self):
        source = INPUTS / "pbbs_cube/n256.txt"
        with tempfile.TemporaryDirectory() as workdir:
            output = Path(workdir) / "run"
            subprocess.run(
                [RUNNER, source], cwd=workdir, check=True, capture_output=True,
                env={**os.environ, "BENCH_BIN": str(BINARY), "OUTPUT_DIR": str(output),
                     "THREADS": "1", "SAMPLES": "2", "STEPS": "2", "WARMUPS": "0",
                     "THETA": "0", "DT": "1e-5", "EPS": "0.002"},
            )
            self.assertEqual((output / "status.txt").read_text().strip(), "ok")
            self.assertEqual(json.loads((output / "build-info.json").read_text())["engine"], "mero")
            self.assertEqual((output / "bench").read_bytes(), BINARY.read_bytes())
            with (output / "summary.tsv").open() as summary:
                rows = list(csv.DictReader(summary, delimiter="\t"))
            self.assertEqual([row["solver"] for row in rows], ["n2", "barnes-hut", "fmm"])
            case = Path(rows[0]["output"]).parent
            self.assertEqual((case / "input.txt").read_bytes(), source.read_bytes())
            self.assertEqual((case / "source.json").read_bytes(),
                             source.with_suffix(".source.json").read_bytes())
            for row in rows:
                folder = Path(row["output"])
                self.assertEqual(row["input"], str(source))
                self.assertEqual(row["status"], "ok")
                self.assertEqual(len((folder / "samples.csv").read_text().splitlines()), 3)
                count, *bodies = (folder / "final.txt").read_text().splitlines()
                self.assertEqual(int(count), len(bodies))
                for body in bodies:
                    values = [float(value) for value in body.split()]
                    self.assertEqual(len(values), 10)
                    self.assertTrue(all(map(math.isfinite, values)))
            self.assertLess(float(rows[1]["velocity_rms_vs_n2"]), 1e-12)


if __name__ == "__main__":
    unittest.main()
