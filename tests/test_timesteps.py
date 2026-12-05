"""Numerical, resumption, and single-input dispatch contracts."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import launch_timesteps as launcher
import timesteps as ts


class TimestepTests(unittest.TestCase):
    def test_fixed_trajectory_matches_distribution_bench_in_input_frame(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            source = work / "input.txt"
            source.write_text("2\n2 3 0 0 1 0 0 0 0 0\n1 5 0 0 1 0 0 0 0 0\n")
            final = work / "final.txt"
            subprocess.run([ts.ROOT / "build/distribution_bench", source, "0.03125", "32",
                            "2", "0", "timing", final, "n2", "0.002"],
                           env=ts.ev.thread_env(1), check=True, capture_output=True)
            rows, stats = ts.trajectory(source, work, 2, "direct", "fixed", 1 / 32, None,
                                        include_setup=True)
            self.assertGreater(stats["seconds"], 0)
            for actual, body in zip(rows, ts.read_state(final)):
                for component, expected in zip(actual, body[1:7]):
                    self.assertAlmostEqual(component, expected, places=11)

    def test_global_study_reads_catalog_and_uses_requested_step(self):
        repo = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "gen-scenario").symlink_to(repo / "gen-scenario", target_is_directory=True)
            subprocess.run([repo / "build/simulate", "pbbs_cube/n256", "1", "bh", "global", "128"],
                           cwd=work, env={**os.environ, "OMP_NUM_THREADS": "1"},
                           check=True, capture_output=True)
            with (work / "output/pbbs_cube/n256/bh_global_128.csv").open() as stream:
                initial, final = csv.DictReader(stream)
            self.assertEqual(float(initial["t"]), 0)
            self.assertEqual(float(final["t"]), 1)
            self.assertEqual(int(final["events"]), 129)  # Opening event plus 128 steps.
            self.assertEqual(int(final["updates"]), 128 * 256)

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

    def test_swapping_particles_preserves_position_cdfs(self):
        truth = [(1, 2, 3), (4, 5, 6)]
        errors = ts.endpoint_errors(truth[::-1], truth, 1, [0])
        self.assertGreater(errors["error"], 0)
        self.assertEqual(errors["position_ks_max"], 0)

    def test_three_measured_rounds_exclude_warmup_and_check_every_endpoint(self):
        truth = [(0., 0., 0.)] * 3
        shifted = (0., .002, 0.)
        runs = [(state, dict(seconds=t, updates=3)) for t, state in
                [(100, [shifted] * 3), (3, truth), (2, [shifted, *truth[1:]]), (1, truth)]]
        with TemporaryDirectory() as tmp, patch.object(ts, "trajectory", side_effect=runs) as run:
            rows = ts.measure_grid(Path(tmp), None, 3, truth, (1, [0]),
                                   [("direct", "fixed", 1 / 128, None)], ts.Design(), "local")
            checkpoint = json.loads(next(Path(tmp).rglob("2.json")).read_text())
            with (Path(tmp) / "samples.csv").open() as stream:
                samples = list(csv.DictReader(stream))
            for key, expected in (("position_ks_x", 0), ("position_ks_y", 1 / 3),
                                  ("position_ks_z", 0), ("position_ks_max", 1 / 3)):
                self.assertEqual(checkpoint[key], expected)
                self.assertEqual(float(samples[1][key]), expected)
        self.assertEqual(run.call_count, 4)
        self.assertEqual(rows[0]["seconds"], 2)
        self.assertAlmostEqual(rows[0]["error"], .002 / 3**.5)
        self.assertEqual(rows[0]["position_ks_max"], 1 / 3)
        self.assertNotIn("passes", rows[0])

    def test_full_sweep_with_large_endpoint_and_force_differences(self):
        name = "pbbs_cube/n256"
        bodies = ts.read_state(ts.CATALOG / (name + ".txt"))
        endpoint = [row[1:7] for row in bodies]
        shifted = [[x + 10, *rest] for x, *rest in endpoint]
        design = ts.Design()
        calls = []

        def trajectory(source, folder, n, solver, policy, step, theta, *, threads=ts.THREADS):
            self.assertEqual(threads, ts.THREADS)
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
                with (base / "samples.csv").open() as stream:
                    samples = list(csv.DictReader(stream))
                self.assertEqual(len(samples), 6 * 3)
                self.assertEqual({r["threads"] for r in samples}, {"8"})
                self.assertEqual({r["round"] for r in samples}, {"1", "2", "3"})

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
