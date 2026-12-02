"""Numerical, resumption, report, and single-input dispatch contracts."""
import contextlib
import csv
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "report"))
import launch_timesteps as launcher
import plot
import timesteps as ts


class TimestepTests(unittest.TestCase):
    def test_central_errors(self):
        bodies = [[1, -2, 0, 0], [2, 0, 0, 0], [1, 4, 0, 0]]
        radius, core = ts.geometry(bodies)
        self.assertEqual((radius, core), (0.5, [1]))
        truth = [b[1:] for b in bodies]
        actual = [(-1, 0, 0), *truth[1:]]
        errors = ts.endpoint_errors(actual, truth, radius, core)
        self.assertAlmostEqual(errors["error"], (4 / 3)**.5)
        self.assertEqual(errors["core_rms"], 0)
        self.assertAlmostEqual(errors["p99"], 1.96)

    def test_three_measured_rounds_exclude_warmup_and_check_every_endpoint(self):
        truth = [(0., 0., 0.)]
        runs = [([(error, 0., 0.)], dict(seconds=t, updates=1))
                for t, error in [(100, 1), (3, 0), (2, .002), (1, 0)]]
        with TemporaryDirectory() as tmp, patch.object(ts, "trajectory", side_effect=runs) as run:
            rows = ts.measure_grid(Path(tmp), None, 1, truth, (1, [0]),
                                   [("direct", "fixed", 1 / 128, None)], ts.Design(), "local")
        self.assertEqual(run.call_count, 4)
        self.assertEqual(rows[0]["seconds"], 2)
        self.assertEqual(rows[0]["error"], .002)
        self.assertNotIn("passes", rows[0])

    def test_full_sweep_with_large_endpoint_and_force_differences(self):
        name = "pbbs_cube/n256"
        bodies = ts.read_state(ts.CATALOG / (name + ".txt"))
        endpoint = [row[1:7] for row in bodies]
        shifted = [[x + 10, *rest] for x, *rest in endpoint]
        design = ts.Design()
        calls = []

        def trajectory(source, folder, n, solver, policy, step, theta):
            calls.append((solver, policy, step))
            if step == 1 / 16384:
                return endpoint, dict(seconds=99, updates=n * 16384)
            return shifted, dict(seconds=1 + step, updates=n)

        # Keep BH outside the former matching band at every sampled angle.
        def vectors(state, target, solver, theta, softening):
            value = {"direct": 1, "fmm": 1.1, "barnes-hut": 1.8}[solver]
            Path(target).write_text(f"{value},0,0\n" * len(bodies))

        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            driver, force = root / "driver", root / "force"
            for binary in (driver, force):
                binary.with_suffix(".build.txt").write_text("OPENMP=1\n")
            host = dict(host="fixture", available_physical_cores=8)
            with patch.object(ts, "DRIVER", driver), patch.object(ts, "FORCE", force), \
                    patch.object(ts, "trajectory", side_effect=trajectory), \
                    patch.object(ts.ev, "command_text", return_value="fixture"), \
                    patch.object(ts.subprocess, "run", side_effect=lambda args, **kw: vectors(*args[1:])):
                result = ts.run_input(root, name, design, host)
                count = len(calls)
                self.assertEqual(ts.run_input(root, name, design, host), result)
                self.assertEqual(len(calls), count)
        expected = {(s, p, h) for s in ts.ev.SOLVERS for p in ts.POLICIES for h in getattr(design, p)}
        self.assertEqual(calls[0], ("direct", "fixed", 1 / 16384))
        self.assertEqual(set(calls[1:]), expected)
        self.assertEqual(len(calls), 1 + 18 * (design.samples + 1))
        self.assertEqual(result["reference"], "ref-16384.txt")
        self.assertEqual(result["reference_seconds"], 99)
        self.assertEqual(len(result["measurements"]), 18)
        self.assertTrue(all(r["error"] > 1 for r in result["measurements"]))
        self.assertTrue(all(r["step"] == min(getattr(design, r["policy"])) for r in result["selected"]))

    def test_real_drivers_checkpoint_on_eight_cores(self):
        if "OPENMP=1" not in ts.DRIVER.with_suffix(".build.txt").read_text().splitlines():
            self.skipTest("Eight-core timestep jobs require OpenMP")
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
            design = ts.Design(reference_steps=256, fixed=(1 / 32,), dynamic=(.005,))
            host = {"host": "local", "available_physical_cores": 8}
            with patch.object(ts, "CATALOG", catalog):
                result = ts.run_input(root, name, design, host)
                self.assertIsNotNone(result["reference"])
                self.assertEqual(len(result["measurements"]), 6)
                self.assertGreater(result["reference_seconds"], 0)
                for row in result["measurements"]:
                    if row["policy"] == "fixed":
                        self.assertEqual(row["updates"], 32 * 256)
                base = root / "input" / name
                with patch.object(ts, "trajectory", side_effect=AssertionError("Repeated a checkpoint")):
                    self.assertEqual(ts.run_input(root, name, design, host), result)
                ts.save(base / "summary.json", result)
                with (base / "samples.csv").open() as stream:
                    samples = list(csv.DictReader(stream))
                self.assertEqual(len(samples), 6 * 3)
                self.assertEqual({r["threads"] for r in samples}, {"8"})
                self.assertEqual({r["round"] for r in samples}, {"1", "2", "3"})
                with patch.object(plot, "OUTPUT", root):
                    plot.timestep_table({name: result}, [name, "pbbs_cube/n4096"])
                    table = (root / "tables/evaluation-timestep-table.tex").read_text()
                    self.assertIn("Pending", table)
                    self.assertIn(r"$\times$", table)
                self.assertEqual(plot.timestep_data(root, [name]), {name: result})
                self.assertEqual(plot.timestep_data(root, ["pbbs_cube/n4096"]), {})

    @unittest.skipUnless(os.getenv("NBODY_TEST_RENDER") == "1", "optional Matplotlib render check")
    def test_render_single_and_full_pilot(self):
        design = ts.Design()
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            output = root / "report"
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
                                                 error=.001 / i))
                    result = dict(experiment_id=root.name, input=name, phase="input", reference_steps=16384,
                                  selected=ts.fastest_settings(rows, design), measurements=rows)
                    ts.save(base / "summary.json", result)
                    fields = ["solver", "policy", "step", "seconds", "error"]
                    with (base / "samples.csv").open("w", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
                        writer.writeheader()
                        for row in rows:
                            writer.writerow(dict(row, seconds=.9 * row["seconds"], error=.002))
                            writer.writerow(dict(row, seconds=1.1 * row["seconds"], error=.003))
                    self.assertEqual(plot.main(["--evaluation", tmp, "--only", "timesteps"]), 0)
                    from PIL import Image
                    with Image.open(output / "figures/evaluation-timesteps.png") as image:
                        height = 1230 if name == ts.PILOT[0] else 1920
                        self.assertEqual(image.size, (4200, height))
                import matplotlib.pyplot as plt
                data = plot.timestep_data(root, ts.PILOT, raw_samples=True)
                fig, _ = plot.draw_timesteps(plt, data)
                try:
                    labels = [t.get_text() for t in fig.legends[0].get_texts()]
                    self.assertEqual(labels, [r"Fixed $\Delta t$ = 1/512", r"Dynamic $\eta$ = 0.01",
                                              "1/256", "0.02", "1/128", "0.04"])
                    for ax in fig.axes:
                        self.assertEqual(len(ax.lines), 6)
                        for line in ax.lines:
                            self.assertEqual(line.get_linestyle(), "None")
                            self.assertEqual(list(line.get_xdata()), [.2, .3])
                        self.assertEqual(list(ax.lines[0].get_ydata()), [.9 * 3, 1.1 * 3])
                finally:
                    plt.close(fig)

    def test_individual_pilot_and_duplicate_submission(self):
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
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    launcher.main(["scaling", name, *options])
                launcher.main(["input", name, *options])
                job_name = next(v.split("=", 1)[1] for v in submit.call_args.args[0]
                                if v.startswith("--job-name="))
                active.return_value = {job_name: "911"}
                submit.reset_mock()
                launcher.main(["input", name, *options])
                submit.assert_not_called()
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
