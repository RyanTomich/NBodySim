"""Matched-accuracy selection, archived references and optional native adapters."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import rebound as rb


class ReboundTests(unittest.TestCase):
    def test_comparison_inputs(self):
        self.assertEqual(rb.INPUTS, ["pbbs_cube/n4096", "pbbs_plummer/n4096",
                                     "pbbs_cube/n10000", "pbbs_plummer/n10000"])

    def test_screen_includes_budget_boundary_and_times_passing_settings(self):
        def measure(step, angle):
            return dict(step=step, theta=angle, seconds=1 / step, error=rb.BUDGET)
        rows, best = rb.screen(measure, .01, .6)
        self.assertEqual(len(rows), 2)
        self.assertEqual(best["step"], .02)

    def test_failed_screen_has_four_pilots(self):
        calls = []
        def measure(step, angle):
            calls.append((step, angle))
            return dict(seconds=1, error=.05)
        _, best = rb.screen(measure, .04, .6)
        self.assertIsNone(best)
        self.assertEqual(calls, [(.04, .6), (.02, .6), (.01, .6), (.01, .3)])

    def test_summary_suppresses_only_unqualified_pairs(self):
        calls = {m: 0 for m in rb.METHODS}
        def measure(method, step, theta):
            calls[method] += 1
            # Miss on one measured run only. A fast but ineligible pilot for the
            # other methods must not become their finalist.
            error = .02 if calls[method] == 2 or (method == "global" and calls[method] == 5) else .009
            return dict(method=method, step=step, theta=theta, seconds=calls[method], error=error)
        samples, methods = rb.comparison(measure, 1 / 256, .01, .5)
        self.assertEqual(len(samples), 18)
        self.assertEqual([r["method"] for r in samples if r["round"] == 1],
                         ["global", "per_particle", "rebound"])
        row = rb.table_row("case", methods)
        self.assertEqual(row["rebound_seconds"], 5)
        self.assertEqual(row["global_status"], "budget missed")
        self.assertIsNone(row["rebound_over_global"])
        self.assertEqual(row["rebound_over_per_particle"], 1)

    def test_reference_reuse_and_rejection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "pbbs_cube/n4096"
            folder = root / "input" / name
            folder.mkdir(parents=True)
            state = "2\n1 -1 0 0 0 0 0 0 0 0\n1 1 0 0 0 0 0 0 0 0\n"
            fine = folder / "ref-16384.txt"
            fine.write_text(state)
            (folder / "ref-8192.txt").write_text(state)
            bodies = rb.read_state(fine)
            settings = dict(input=name, input_sha256="abc", horizon=1, eps=.002, recenter=False)
            (folder / "settings.json").write_text(json.dumps(settings))
            (folder / "summary.json").write_text(json.dumps(dict(reference=fine.name,
                                                                 refinement=[dict(steps=8192)])))
            with patch.object(rb.ts, "reference", side_effect=AssertionError("regenerated reference")):
                rows, info = rb.get_reference([root], root, name, fine, "abc", bodies, rb.ts.geometry(bodies))
                self.assertEqual(info["refinement_error"], 0)
                self.assertEqual(rows, [r[1:7] for r in bodies])
                self.assertEqual(info["endpoints"]["16384"]["sha256"], rb.digest(fine))
                with self.assertRaisesRegex(ValueError, "Incompatible reference"):
                    rb.archived_endpoint([root], name, 16384, "wrong", bodies)

    @unittest.skipUnless(rb.ADAPTER.is_file() and rb.LIBRARY.is_file(), "optional REBOUND adapter")
    def test_native_endpoints_for_equal_mass_particles(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "pair.txt"
            source.write_text("2\n1 -1 0 0 0 .5 0 0 0 0\n1 1 0 0 0 -.5 0 0 0 0\n")
            bodies = rb.read_state(source)
            _, truth, _ = rb.ts.reference(folder, source, bodies, 256)
            for method in rb.METHODS:
                step = .01 if method == "per_particle" else 1 / 128
                row = rb.sample(source, bodies, truth, rb.ts.geometry(bodies), 8, method, step, .5)
                self.assertGreater(row["seconds"], 0)
                self.assertLess(row["error"], rb.BUDGET)


if __name__ == "__main__":
    unittest.main()
