"""Numerical, resumption, report, and single-input dispatch contracts."""
import contextlib
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
import launch_timesteps as launcher
import plot
import timesteps as ts


class TimestepTests(unittest.TestCase):
    def test_central_errors_and_selection(self):
        bodies = [[1, -2, 0, 0], [2, 0, 0, 0], [1, 4, 0, 0]]
        radius, core = ts.geometry(bodies)
        self.assertEqual((radius, core), (0.5, [1]))
        truth = [b[1:] for b in bodies]
        actual = [(-1, 0, 0), *truth[1:]]
        errors = ts.endpoint_errors(actual, truth, radius, core)
        self.assertAlmostEqual(errors["error"], (4 / 3)**.5)
        self.assertEqual(errors["core_rms"], 0)
        self.assertAlmostEqual(errors["p99"], 1.96)
        rows = [dict(solver="fmm", policy="dynamic", passes=ok, seconds=t, step=h, error=e)
                for ok, t, h, e in [(True, 2, .04, .0008), (True, 3, .01, .0002), (False, 1, .02, .002)]]
        picks = ts.winners(rows, {"barnes-hut": "unmatched force accuracy"}, ts.Design())
        self.assertEqual(picks[-1]["step"], .04)
        self.assertTrue(picks[-1]["coarsest"])
        self.assertEqual(picks[2]["status"], "unmatched force accuracy")

    def test_reference_cap(self):
        bodies = [[1, -1, 0, 0], [1, 1, 0, 0]]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for steps in (2, 4):
                (folder / f"ref-{steps}.txt").write_text(f"2\n1 {steps} 0 0 0 0 0 0 0 0\n1 1 0 0 0 0 0 0 0 0\n")
            final, truth, history = ts.reference(folder, None, bodies, ts.geometry(bodies),
                                                  ts.Design(ref_start=2, ref_limit=4))
            self.assertIsNone(final)
            self.assertIsNone(truth)
            self.assertEqual(len(history), 2)

    def test_real_drivers_checkpoint_and_scale(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            catalog = root / "catalog"
            name = "pbbs_cube/n256"
            source = catalog / (name + ".txt")
            source.parent.mkdir(parents=True)
            # A dilute cloud keeps this short reference smooth through T=1.
            bodies = ts.read_state(ts.CATALOG / (name + ".txt"))
            with source.open("w") as f:
                print(len(bodies), file=f)
                for b in bodies:
                    print(b[0], *(10 * x for x in b[1:4]), *b[4:], file=f)
            design = ts.Design(ref_start=32, ref_limit=256, fixed=(1 / 32,), dynamic=(.005,),
                               threads=1, teams=(1, 2), samples=2, budget=.01)
            host = {"host": "local", "available_physical_cores": 2}
            with patch.object(ts, "CATALOG", catalog):
                result = ts.run_input(root, name, "input", design, host)
                self.assertIsNotNone(result["reference"])
                self.assertEqual(len(result["measurements"]), 6)
                self.assertTrue(all(r["passes"] for r in result["measurements"]))
                for row in result["measurements"]:
                    if row["policy"] == "fixed":
                        self.assertEqual(row["updates"], 32 * 256)
                base = root / "input" / name
                with patch.object(ts, "trajectory", side_effect=AssertionError("Repeated a checkpoint")):
                    self.assertEqual(ts.run_input(root, name, "input", design, host), result)
                ts.save(base / "summary.json", result)
                scaling = ts.run_input(root, name, "scaling", design, host)
                self.assertEqual(len(scaling["measurements"]), 12)
                self.assertEqual(scaling["selected"], result["selected"])
                self.assertEqual({r["threads"] for r in scaling["measurements"]}, {1, 2})
                with patch.object(plot, "OUTPUT", root):
                    plot.timestep_table({name: result}, [name, "pbbs_cube/n4096"])
                    table = (root / "report/evaluation-timestep-table.tex").read_text()
                    self.assertIn("Pending", table)
                    self.assertIn(r"$\times$", table)
                self.assertEqual(plot.timestep_data(root, "input", [name]), {name: result})
                self.assertEqual(plot.timestep_data(root, "input", ["pbbs_cube/n4096"]), {})

    @unittest.skipUnless(os.getenv("NBODY_TEST_RENDER") == "1", "optional Matplotlib render check")
    def test_render_single_pilot_full_pilot_and_scaling(self):
        design = ts.Design()
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            output = root / "figures"
            output.mkdir()
            with patch.object(plot, "OUTPUT", output):
                for name in ts.PILOT:
                    base = root / "input" / name
                    base.mkdir(parents=True)
                    rows = []
                    for solver in ts.ev.SOLVERS:
                        for policy in ts.POLICIES:
                            for i, step in enumerate(getattr(design, policy), 1):
                                rows.append(dict(solver=solver, policy=policy, step=step, threads=8,
                                                 theta=None, seconds=i, q1=.9 * i, q3=1.1 * i,
                                                 error=.001 / i, passes=True))
                    result = dict(experiment_id=root.name, input=name, phase="input", budget=.001,
                                  selected=ts.winners(rows, {}, design), measurements=rows)
                    ts.save(base / "summary.json", result)
                    self.assertEqual(plot.main(["--evaluation", tmp, "--only", "timesteps"]), 0)
                    self.assertGreater((output / "evaluation-timesteps.png").stat().st_size, 0)
                base = root / "scaling" / name
                base.mkdir(parents=True)
                scaled = [dict(r, threads=t, seconds=r["seconds"] / t, speedup=t)
                          for r in result["selected"] for t in design.teams]
                ts.save(base / "summary.json", dict(result, phase="scaling", measurements=scaled))
                self.assertEqual(plot.main(["--evaluation", tmp, "--only", "timestep-scaling"]), 0)
                self.assertEqual(len(list(output.glob("evaluation-timestep-scaling-*.png"))), 1)

    def test_individual_pilot_and_dependent_submission(self):
        with TemporaryDirectory() as tmp, patch.object(ts, "fingerprint", return_value="test-id"), \
                patch.object(launcher, "active_jobs", return_value={}) as active, \
                patch.object(launcher.subprocess, "check_output", return_value="321\n") as submit, \
                contextlib.redirect_stdout(io.StringIO()):
            options = ["--data", tmp]
            # Mock a cluster build so submission contracts work in serial test builds too.
            with patch("pathlib.Path.read_text", return_value="OPENMP=1\n"):
                name = ts.PILOT[0]
                launcher.main(["input", name, *options])
                self.assertEqual(submit.call_count, 1)
                self.assertIn("--cpus-per-task=8", submit.call_args.args[0])
                submit.reset_mock()
                launcher.main(["pilot", *options])
                self.assertEqual(submit.call_count, 2)
                submit.reset_mock()
                launcher.main(["scaling", name, *options])
                self.assertEqual(submit.call_count, 2)
                self.assertIn("--dependency=afterok:321", submit.call_args.args[0])
                self.assertIn("--cpus-per-task=16", submit.call_args.args[0])
                job_name = next(v.split("=", 1)[1] for v in submit.call_args_list[0].args[0]
                                if v.startswith("--job-name="))
                active.return_value = {job_name: "911"}
                submit.reset_mock()
                launcher.main(["scaling", name, *options])
                self.assertEqual(submit.call_count, 1)
                self.assertIn("--dependency=afterok:911", submit.call_args.args[0])
                active.return_value = {}
                done = Path(tmp) / "test-id/input" / name / "summary.json"
                done.parent.mkdir(parents=True)
                done.write_text("{}")
                submit.reset_mock()
                launcher.main(["input", name, *options])
                submit.assert_not_called()
                launcher.main(["pilot", "--dry-run", *options])
                submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
