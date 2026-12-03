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
        self.assertEqual(len(expected), 98)
        self.assertCountEqual(listed.splitlines(), expected)

    def test_unsoftened_force_with_distinct_particles(self):
        binary = ROOT / "build/nbody_force"
        with tempfile.TemporaryDirectory() as workdir:
            input_path = Path(workdir) / "input.txt"
            input_path.write_text("2\n2 0 0 0 0 0 0 0 0 0\n4 2 0 0 0 0 0 0 0 0\n")
            output = Path(workdir) / "force.csv"
            for method in ("direct", "barnes-hut", "fmm"):
                with self.subTest(method=method):
                    subprocess.run(
                        [binary, input_path, output, method, "0"],
                        check=True, capture_output=True,
                        env={**os.environ, "OMP_NUM_THREADS": "1"},
                    )
                    with output.open() as stream:
                        self.assertEqual([list(map(float, row)) for row in csv.reader(stream)],
                                         [[1, 0, 0], [-0.5, 0, 0]])

    def test_softened_force(self):
        binary = ROOT / "build/nbody_force"
        with tempfile.TemporaryDirectory() as workdir:
            input_path = Path(workdir) / "input.txt"
            input_path.write_text("2\n2 0 0 0 0 0 0 0 0 0\n4 2 0 0 0 0 0 0 0 0\n")
            output = Path(workdir) / "force.csv"
            for method in ("direct", "barnes-hut"):
                with self.subTest(method=method):
                    subprocess.run(
                        [binary, input_path, output, method, "0", "0.5"],
                        check=True, capture_output=True,
                        env={**os.environ, "OMP_NUM_THREADS": "1"},
                    )
                    with output.open() as stream:
                        left, right = [list(map(float, row)) for row in csv.reader(stream)]
                    self.assertAlmostEqual(left[0], 8 / (4 + 0.25) ** 1.5, delta=1e-14)
                    self.assertAlmostEqual(right[0], -4 / (4 + 0.25) ** 1.5, delta=1e-14)
                    self.assertEqual(left[1:] + right[1:], [0, 0, 0, 0])

    def test_unsoftened_tree_trajectories_exclude_self(self):
        source = ROOT / "tests/data/two_body.txt"
        with tempfile.TemporaryDirectory() as workdir:
            output = Path(workdir) / "final.txt"
            states = []
            for method in ("n2", "barnes-hut", "fmm"):
                flags = ["0.3"] if method == "barnes-hut" else []
                subprocess.run(
                    [BINARY, source, "0.001", "8", "2", "0", "timing", output,
                     method, "0", *flags],
                    env={**os.environ, "OMP_NUM_THREADS": "1"},
                    capture_output=True, check=True,
                )
                states.append([float(value) for value in output.read_text().split()])
            for actual in states[1:]:
                for value, expected in zip(actual, states[0]):
                    self.assertAlmostEqual(value, expected, delta=1e-12)

    def test_global_direct_partial_block_on_multiple_threads(self):
        # Unequal masses exercise both ends of a pair; 65 leaves one source in the last block.
        rows = (INPUTS / "synthetic_unequal_masses/n256_seed42.txt").read_text().splitlines()[1:66]
        with tempfile.TemporaryDirectory() as workdir:
            source = Path(workdir) / "input.txt"
            source.write_text("65\n" + "\n".join(rows) + "\n")
            states = []
            for method, threads, flags in (("barnes-hut", 1, ["0"]), ("n2", 1, []), ("n2", 4, [])):
                output = Path(workdir) / f"{method}-{threads}.txt"
                subprocess.run([BINARY, source, "1e-5", "3", "2", "0", "timing", output,
                                method, "0.002", *flags], check=True, capture_output=True,
                               env={**os.environ, "OMP_NUM_THREADS": str(threads), "OMP_DYNAMIC": "FALSE"})
                states.append([float(x) for x in output.read_text().split()])
            for actual in states[1:]:
                self.assertEqual(len(actual), len(states[0]))
                for value, expected in zip(actual, states[0]):
                    self.assertTrue(math.isclose(value, expected, rel_tol=1e-11, abs_tol=1e-12))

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
