"""Final-state marginal CDF comparisons, independent of particle identity."""

import csv
from importlib.util import find_spec
import json
import math
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
import run as runner
sys.path.insert(0, str(ROOT / "figures"))
import plot


def state(values):
    return [[float(i + 1), value, value, value, 0, 0, 0, value, value, value]
            for i, value in enumerate(values)]


class DistributionTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("matplotlib"), "rendering requires Matplotlib")
    def test_paired_run_writes_six_distances_and_only_timing_plots(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            case = folder / "run/0001-example"
            settings = {"status": "ok", "integrator": "leapfrog", "steps": 50, "dt": 0.01}
            for name, solver in (("timing", "barnes-hut"), ("reference", "n2")):
                directory = case / name
                directory.mkdir(parents=True)
                (directory / "status.json").write_text(json.dumps({**settings, "solver": solver}))
                values = list(range(100))
                if name == "timing":
                    values[:10] = [-1] * 10  # The largest CDF gap is in the lower tail.
                (directory / "final.txt").write_text("100\n" + "\n".join(
                    " ".join(map(str, row)) for row in state(values)))
            (case / "input.txt").write_bytes((case / "reference/final.txt").read_bytes())
            (case / "timing/samples.csv").write_text("sample,seconds\n1,1\n2,2\n")
            with patch.object(plot, "OUTPUT", folder), patch("builtins.print"):
                self.assertEqual(plot.main([str(case.parent)]), 0)
                with (folder / "distribution-errors.csv").open() as source:
                    rows = list(csv.DictReader(source))
                self.assertEqual([r["component"] for r in rows], ["x", "y", "z", "ax", "ay", "az"])
                for row in rows:
                    self.assertEqual(float(row["ks_distance"]), 0.1)
                    self.assertEqual((row["bodies"], row["steps"], row["dt"], row["integrator"]),
                                     ("100", "50", "0.01", "leapfrog"))
                    self.assertNotIn("figure", row)
                    self.assertFalse(any("rms" in key or "absolute" in key for key in row))
                self.assertEqual({p.name for p in folder.glob("*.png")}, {"runtime.png", "speedup.png"})

    def test_explicit_pair_reports_all_distances_without_matplotlib(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            actual, reference = folder / "actual.txt", folder / "direct.txt"
            for path, values in ((actual, [-1] * 10 + list(range(10, 100))), (reference, range(100))):
                path.write_text("100\n" + "\n".join(" ".join(map(str, row)) for row in state(values)))
            with patch.object(plot, "OUTPUT", folder), patch.dict(sys.modules, {"matplotlib": None}), \
                    patch("builtins.print"):
                self.assertEqual(plot.main(["--compare-states", str(actual), str(reference),
                                            "--cdf-central-fraction", "0.8"]), 0)
            with (folder / "distribution-errors.csv").open() as source:
                rows = list(csv.DictReader(source))
            self.assertEqual([r["component"] for r in rows], ["x", "y", "z", "ax", "ay", "az"])
            self.assertEqual([float(r["ks_distance"]) for r in rows], [0.1] * 6)
            self.assertNotIn("figure", rows[0])
            self.assertEqual(list(folder.glob("*.png")), [])

    def test_sweep_pairs_use_direct_reference_for_each_body_count(self):
        rows = [{"bodies": n, "solver": solver, "threads": t, "steps": 20, "dt": 0.01}
                for n, solver, t in [(1000, "n2", 4), (1000, "n2", 1), (1000, "fmm", 4),
                                     (5000, "n2", 8), (5000, "barnes-hut", 4), (20000, "fmm", 8)]]
        status = {"suite": "parallel-sweep", "settings": {"integrator": "leapfrog"}}
        pairs = list(plot.sweep_state_pairs(Path("run"), status, rows))
        self.assertEqual([pair.reference for pair in pairs],
                         [Path("run/1000/n2-1threads/final.txt"), Path("run/5000/n2-8threads/final.txt")])
        self.assertEqual([pair.report for pair in pairs], ["parallel-sweep-distribution-errors"] * 2)

    def test_known_distances_and_ties(self):
        for a, b, expected in (([1, 1, 2], [1, 1, 2], 0),
                               ([0, 0], [1, 1], 1),
                               ([0, 0, 1, 2], [0, 1, 1, 3], 0.25),
                               ([0], [0], 0), ([0], [1], 1)):
            with self.subTest(a=a, b=b):
                rows = runner.distribution_errors(state(a), state(b))
                self.assertEqual(len(rows), 6)
                self.assertEqual([row["ks_distance"] for row in rows], [expected] * 6)

    def test_order_and_mass_do_not_weight_particle_distributions(self):
        reference = state([0, 1, 2])
        actual = list(reversed(reference))
        actual = [[row[0] * 100] + row[1:] for row in actual]
        self.assertEqual(runner.distribution_summary(runner.distribution_errors(actual, reference)),
                         {"position_ks_max": 0, "acceleration_ks_max": 0})

    def test_components_are_independent_and_velocity_is_unused(self):
        reference = state([0, 0])
        for field, component, column in runner.DISTRIBUTION_COMPONENTS:
            actual = [row[:] for row in reference]
            actual[0][column] = 1
            actual[0][4:7] = [100, 200, 300]
            rows = runner.distribution_errors(actual, reference)
            self.assertEqual([(row["component"], row["ks_distance"]) for row in rows],
                             [(name, 0.5 if name == component else 0)
                              for _, name, _ in runner.DISTRIBUTION_COMPONENTS])
            summary = runner.distribution_summary(rows)
            self.assertEqual(summary[field + "_ks_max"], 0.5)
            self.assertEqual(sum(summary.values()), 0.5)

    def test_matches_independent_cdf_counts(self):
        rng = random.Random(42)
        for n in (1, 2, 7, 32):
            for _ in range(20):
                a, b = [[rng.randrange(-4, 5) for _ in range(n)] for _ in range(2)]
                expected = max(abs(sum(x <= v for x in a) - sum(x <= v for x in b))
                               for v in set(a + b)) / n
                self.assertEqual(runner.distribution_errors(state(a), state(b))[0]["ks_distance"], expected)
                self.assertEqual(runner.distribution_errors(state(b), state(a))[0]["ks_distance"], expected)

    def test_rejects_empty_mismatched_malformed_and_nonfinite_states(self):
        for a, b in (([], []), (state([1]), state([1, 2])),
                     ([[1, 2]], state([1])), (state([math.nan]), state([1])),
                     (state([math.inf]), state([1])), ([[0] + [0] * 9], state([1]))):
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                runner.distribution_errors(a, b)


if __name__ == "__main__":
    unittest.main()
