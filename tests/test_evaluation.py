"""Calibration, archived measurements, Slurm dispatch, and saved-data rendering."""
import contextlib
import csv
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import warnings
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "figures"))
import evaluate as ev
import plot


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class EvaluationTests(unittest.TestCase):
    def test_force_percentiles_and_zero_norm(self):
        direct = [(2, 0, 0)] * 3 + [(0, 0, 0)]
        actual = [(2, 0, 0), (2, 1, 0), (2, 2, 0), (0, 3, 4)]
        p90, p99, absolute = ev.force_errors(actual, direct)
        self.assertAlmostEqual(p90, 0.9)
        self.assertAlmostEqual(p99, 0.99)
        self.assertEqual(absolute, [{"body_index": 3, "absolute_error": 5.0}])
        self.assertIsNone(ev.force_errors(actual[-1:], direct[-1:])[0])

    def test_two_budgets_and_workload_specific_choices(self):
        a, b, c = (ev.Setting("barnes-hut", t) for t in (0.1, 0.2, 0.3))
        errors = {ev.DIRECT: 0, ev.FMM: 0.001, a: 0.00095, b: 0.001, c: 0.01}
        force = ev.select(errors, {ev.DIRECT: 6, ev.FMM: 4, a: 2, b: 3, c: 1})
        trajectory = ev.select(errors, {ev.DIRECT: 9, ev.FMM: 5, a: 3, b: 1, c: 2})
        self.assertEqual(force["1%", "barnes-hut"], c)
        self.assertEqual(force["0.1%", "barnes-hut"], a)
        self.assertEqual(trajectory["0.1%", "barnes-hut"], b)
        self.assertEqual(force["FMM-matched", "barnes-hut"], a)
        self.assertEqual(trajectory["FMM-matched", "barnes-hut"], b)
        errors[ev.FMM] = 0.03
        self.assertIsNone(ev.select(errors, {a: 1})["FMM-matched", "barnes-hut"])
        for edge in (0.9 * 0.001, 1.1 * 0.001):
            self.assertTrue(ev.within_band(edge, 0.001))
        self.assertFalse(ev.within_band(0, 0))

    def test_midpoints_use_observed_brackets(self):
        a, b, c = (ev.Setting("barnes-hut", t) for t in (0.1, 0.2, 0.6))
        errors = {a: 0.012, b: 0.0007, c: 0.02}
        self.assertAlmostEqual(ev.midpoint(errors, 0.001).theta, 0.15)
        self.assertIsNone(ev.midpoint(errors, 0.03))

    def test_real_drivers_and_portable_summaries(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            # Exercise both team sizes when testing the default OpenMP build.
            openmp = "OPENMP=1" in (ROOT / "build/distribution_bench.build.txt").read_text().splitlines()
            team = 2 if openmp else 1
            design = ev.Design(steps=2, pilot_threads=team, thread_counts=tuple(range(1, team + 1)),
                               angles=(0.2, 0.8), refinements=1, pilot=(0, 2),
                               scaling=(0, 2), force=(0, 2))
            name = "pbbs_cube/n256"
            source = ROOT / "gen-scenario/inputs" / (name + ".txt")
            slim = work / "portable"
            for experiment in ("force", "scaling"):
                args = (experiment, name, work, source, design, {"available_physical_cores": team}, "test")
                folder = ev.run_slice(*args)
                with self.assertRaises(FileExistsError):
                    ev.run_slice(*args)
                meta = json.loads((folder / "settings.json").read_text())
                self.assertEqual(meta["input"], name)
                samples = rows(folder / "samples.csv")
                summary = rows(folder / "summary.csv")
                measured = [r for r in summary if r["record"] == "measurement"]
                self.assertEqual(sum(int(r["samples"]) for r in measured), len(samples))
                for row in measured:
                    times = [float(s["seconds"]) for s in samples if all(s[k] == row[k] for k in ev.KEY)]
                    self.assertEqual(len(times), int(row["samples"]))
                    divisor = design.steps if row["workload"] == "trajectory" else 1
                    self.assertAlmostEqual(float(row["mean_ms"]), statistics.mean(times) * 1000 / divisor)
                    self.assertTrue((folder / row["output"]).is_file())
                    if row["workload"] == "force":
                        self.assertTrue((folder / row["reference"]).is_file())
                        self.assertTrue((folder / row["snapshot_state"]).is_file())
                        self.assertEqual(float(row["worst_p90"]),
                                         max(float(row["initial_p90"]), float(row["final_p90"])))
                if experiment == "scaling":
                    trajectories = [r for r in measured if r["workload"] == "trajectory"]
                    ks = rows(folder / "raw/ks.csv")
                    for r in trajectories:
                        if r["solver"] != "direct":
                            paired = [s for s in ks if s["actual"] == r["output"]]
                            self.assertCountEqual([s["component"] for s in paired], ("x","y","z","ax","ay","az"))
                            self.assertTrue(all(s["reference"] == r["reference"] for s in paired))
                        if r["phase"] == "publication":
                            one = next(s for s in trajectories if s["phase"] == "publication" and
                                       s["threads"] == "1" and s["solver"] == r["solver"] and s["theta"] == r["theta"])
                            self.assertAlmostEqual(float(r["strong_speedup"]), float(one["mean_ms"]) / float(r["mean_ms"]))
                dest = slim / experiment / name
                dest.mkdir(parents=True)
                for file in ("settings.json", "summary.csv"):
                    shutil.copyfile(folder / file, dest / file)
            with patch.dict(ev.SIZES, {"force": (256,), "scaling": (256,)}):
                with contextlib.redirect_stderr(io.StringIO()) as missing:
                    self.assertIn(("pbbs_cube", 256), plot.evaluation_data(slim, "force"))
                self.assertIn("pbbs_plummer/n256", missing.getvalue())
                # Rendering is optional in a standard-library-only installation.
                if os.environ.get("NBODY_TEST_RENDER") == "1":
                    with patch.object(plot, "OUTPUT", work):
                        for args in ([], ["--only", "force"], ["--only", "scaling"]):
                            self.assertEqual(plot.main(["--evaluation", str(slim), *args]), 0)
                    for name in ("force", "scaling"):
                        self.assertGreater((work / f"evaluation-{name}.png").stat().st_size, 1000)

    @unittest.skipUnless(os.environ.get("NBODY_TEST_RENDER") == "1", "requires Matplotlib")
    def test_scaling_plot_single_size_and_crossover(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        def selection(solver, time, purpose="1%", threads=8):
            return dict(record="selection", purpose=purpose, solver=solver, threads=threads,
                        mean_ms=time, sd_ms=0.2, status="qualified", strong_speedup=threads / 2)

        data = {("pbbs_cube", 4096): [selection("direct", 2), selection("barnes-hut", 3)]}
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            fig = plot.draw_evaluation_scaling(plt, data)
            try:
                fig.canvas.draw()
                lo, hi = fig.axes[0].get_xlim()
                self.assertLess(lo, 4096)
                self.assertGreater(hi, 4096)
            finally:
                plt.close(fig)
        data["pbbs_cube", 10000] = [selection("direct", 5), selection("barnes-hut", 3),
                                     selection("direct", 20, threads=1), selection("direct", 5, "0.1%")]
        fig = plot.draw_evaluation_scaling(plt, data)
        try:
            caption = fig.texts[0].get_text()
            self.assertIn("4,096–10,000", caption)
            self.assertIn("10,000 (Direct)", caption)
            self.assertIn("unmeasured", caption)
            self.assertGreater(len(fig.axes[2].lines), 0)
        finally:
            plt.close(fig)

    def test_interrupted_job_has_no_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = ROOT / "gen-scenario/inputs/pbbs_cube/n256.txt"
            with patch.object(ev, "force_and_scaling", side_effect=ValueError("driver failed")):
                with self.assertRaisesRegex(ValueError, "driver failed"):
                    ev.run_slice("force", "pbbs_cube/n256", root, source, replace(ev.Design(), pilot_threads=1),
                                 {"available_physical_cores": 1}, "test")
            folder = root / "force/pbbs_cube/n256"
            self.assertTrue((folder / "raw/input.txt").exists())
            self.assertFalse((folder / "summary.csv").exists())

    def test_batch_submissions(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "bench").symlink_to(ROOT / "bench", target_is_directory=True)
            (work / "build").mkdir()
            for binary in ("distribution_bench", "nbody_force"):
                exe = work / "build" / binary
                exe.touch(mode=0o755)
                exe.with_suffix(".build.txt").write_text("OPENMP=1\n")
            sbatch = work / "sbatch"
            sbatch.write_text('#!/bin/sh\nprintf "%s\\n" "$@" >> calls\necho 123\n')
            sbatch.chmod(0o755)
            command = ["bash", "bench/submit_evaluation.sh", "all", "--data", "path with spaces",
                       "--time", "24:00:00", "--partition", "test"]
            completed = subprocess.run(command, cwd=work, check=True, text=True, capture_output=True,
                                       env={**os.environ, "PATH": str(work) + os.pathsep + os.environ["PATH"]})
            calls = (work / "calls").read_text().splitlines()
            for experiment, cores in (("force", 8), ("scaling", 16)):
                for name in ev.inputs(experiment):
                    self.assertIn(f"123 {experiment} {name}", completed.stdout.splitlines())
                    expected = ["--parsable", f"--cpus-per-task={cores}", "--time=24:00:00",
                                "--partition=test", "bench/evaluate.sbatch", experiment, name,
                                "--data", "path with spaces"]
                    self.assertEqual(calls[:len(expected)], expected)
                    del calls[:len(expected)]
            self.assertFalse(calls)

    def test_worker_forwards_arguments_and_placement(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            srun = work / "srun"
            srun.write_text('#!/bin/sh\nprintf "%s\\n" "$OMP_PLACES" "$OMP_PROC_BIND" "$OMP_DYNAMIC" "$@"\n')
            srun.chmod(0o755)
            env = {**os.environ, "PATH": str(work) + os.pathsep + os.environ["PATH"],
                   "SLURM_SUBMIT_DIR": str(ROOT), "SLURM_CPUS_PER_TASK": "16"}
            command = ["bash", str(ROOT / "bench/evaluate.sbatch"), "scaling", "pbbs_cube/n1024",
                       "--data", "path with spaces"]
            args = subprocess.check_output(command, cwd=work, env=env, text=True).splitlines()
            self.assertEqual(args[:3], ["cores", "close", "FALSE"])
            self.assertIn("--cpus-per-task=16", args)
            self.assertEqual(args[args.index("python3"):], ["python3", "-u", "bench/evaluate.py",
                                                            "run", *command[2:]])


if __name__ == "__main__":
    unittest.main()
