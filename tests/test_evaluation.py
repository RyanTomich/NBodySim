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
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "report"))
import evaluate as ev
import plot


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class EvaluationTests(unittest.TestCase):
    def test_distribution_catalog_and_publication_settings(self):
        names = subprocess.check_output([sys.executable, "bench/evaluate.py", "list", "distribution"],
                                        cwd=ROOT, text=True).splitlines()
        self.assertEqual(names, [f"pbbs_{family}/n10000" for family in
                                 ("cube", "ball", "shell", "plummer", "kuzmin")])
        self.assertTrue(all((ROOT / "gen-scenario/inputs" / (n + ".txt")).is_file() for n in names))
        design = ev.Design()
        self.assertEqual((design.steps, design.dt, design.eps, design.pilot_threads, design.distribution),
                         (64, 0.001, 0.002, 8, (1, 3)))

    def test_force_finalists_and_reselection(self):
        a, b, c, d = [ev.Setting("barnes-hut", theta) for theta in (.1, .2, .3, .4)]
        def measurement(error, cost):
            return dict(worst_p90=error, mean_ms=cost)
        pilot = {ev.DIRECT: measurement(0, 100), ev.FMM: measurement(.002, 20),
                 a: measurement(.0009, 10), b: measurement(.0008, 11),
                 c: measurement(.002, 15), d: measurement(.002, 16.51)}
        fresh = {s: dict(row) for s, row in pilot.items() if s != d}
        fresh[b]["mean_ms"] = 9
        fresh[c]["worst_p90"] = .003
        job = Mock(design=ev.Design(), budgets=ev.BUDGETS)
        job.snapshots.return_value = fresh
        ev.run_force(job, pilot, "direct-final")
        job.snapshots.assert_called_once_with("publication", 8, [ev.DIRECT, ev.FMM, a, b, c],
                                              "direct-final", (1, 3))
        choices = job.selections.call_args.args[0]
        self.assertEqual(choices["0.1%", "barnes-hut"], b)
        self.assertEqual(choices["1%", "barnes-hut"], b)
        self.assertIsNone(choices["FMM-matched", "barnes-hut"])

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

    def test_frozen_comparison_and_reports(self):
        near, fast, outside = [ev.Setting("barnes-hut", a) for a in (0.3, 0.4, 0.6)]
        errors = {ev.DIRECT: 0, ev.FMM: 0.002, near: 0.002, fast: 0.0021, outside: 0.009}
        costs = {ev.DIRECT: 12, ev.FMM: 5, near: 3, fast: 2, outside: 1}
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            job = ev.Slice("comparison", "pbbs_cube/n256", ROOT / "gen-scenario/inputs/pbbs_cube/n256.txt",
                           work, ev.Design(), ev.BUDGETS)
            def measure(phase, workload, snapshot, threads, setting, repetitions):
                if phase == "publication":
                    calibration = json.loads((work / "calibration.json").read_text())
                    self.assertEqual(calibration["selected_bh_theta"], expected_theta)
                    self.assertEqual(calibration["status"], "qualified" if expected_theta else "no measured match")
                row = dict(phase=phase, record="measurement", threads=threads, solver=setting.solver,
                           theta=setting.theta, mean_ms=costs[setting] * 8 / threads)
                job.rows.append(row)
                return row

            def compare():
                job.rows.clear()
                pilot = {s: dict(worst_p90=e, worst_p99=e) for s, e in errors.items()}
                with patch.object(job, "measure", side_effect=measure), patch.object(job, "compare_trajectory"):
                    ev.run_trajectories(job, pilot, {"mean_ms": costs[ev.DIRECT]}, (8, 1, 4, 16), job.design.scaling)
                return [r for r in job.rows if r["phase"] == "publication"]

            expected_theta = fast.theta
            matched = compare()
            for team in (1, 4, 8, 16):
                timed = [r for r in matched if r["threads"] == team and r["record"] == "measurement"]
                self.assertCountEqual([(r["solver"], r["theta"]) for r in timed],
                                      [("direct", None), ("fmm", 0.5), ("barnes-hut", 0.4)])
                self.assertTrue(all(r["strong_speedup"] == team for r in timed))
            errors[ev.FMM] = 0.1
            expected_theta = None
            unmatched = compare()
            data = {(family, n): matched for family in ev.DISTRIBUTIONS for n in ev.SIZES["comparison"]}
            data["pbbs_shell", 100000] = unmatched
            with patch.object(plot, "OUTPUT", work):
                plot.write_comparison_table(data)
                path = work / "tables/evaluation-comparison.tex"
                table = path.read_text()
                self.assertEqual(table.count(r"\textbf{2.00}"), 24)
                self.assertEqual(table.count("Cube &"), 1)
                self.assertIn(r"\begin{minipage}{6in}", table)
                self.assertIn(r" & 100,000 & 12.00 & \textbf{2.00} & 5.00 & 0.210 & 0.200", table)
                self.assertIn(r" & 100,000 & 12.00 & --- & \textbf{5.00} & --- & 10.000", table)
                del data["pbbs_ball", 4096]
                plot.write_comparison_table(data)
                self.assertIn(r" & 4,096 & \multicolumn{5}{c}{Unmeasured}", path.read_text())
                plot.write_scaling_table(data)
                scaling = (work / "tables/evaluation-comparison-scaling.tex").read_text()
                self.assertEqual(scaling.count("Shell &"), 1)
                self.assertIn(r"\begin{minipage}{\linewidth}", scaling)
                self.assertIn(r"Cube & 4,096 & 4.00 & \textbf{4.00} & \textbf{4.00}", scaling)
                self.assertIn(r" & 100,000 & 4.00 & --- & 4.00", scaling)
                self.assertIn(r"Ball & 4,096 & \multicolumn{9}{c}{Unmeasured}", scaling)
            if os.environ.get("NBODY_TEST_RENDER") == "1":
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, caption = plot.draw_comparison_scaling(plt, data)
                try:
                    self.assertEqual(len(fig.axes), 15)
                    self.assertEqual(list(fig.axes[0].lines[0].get_ydata()), [1, 4, 8, 16])
                    self.assertEqual(len(fig.axes[0].lines), 4)
                    self.assertIn("14 of 15", caption)
                    fig.canvas.draw()
                finally:
                    plt.close(fig)

    def test_distribution_speedup_and_error_columns(self):
        budget_bh = ev.Setting("barnes-hut", 0.4)
        matched_bh = ev.Setting("barnes-hut", 0.3)
        errors = {ev.DIRECT: 0, ev.FMM: 0.002, budget_bh: 0.009, matched_bh: 0.0021}
        costs = {ev.DIRECT: 12, ev.FMM: 3, budget_bh: 2, matched_bh: 5}
        choices = ev.select(errors, costs, ("1%",))
        self.assertEqual(choices["1%", "barnes-hut"], budget_bh)
        self.assertEqual(choices["FMM-matched", "barnes-hut"], matched_bh)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            job = ev.Slice("distribution", "pbbs_cube/n256", ROOT / "gen-scenario/inputs/pbbs_cube/n256.txt",
                           folder, ev.Design(), {"1%": 0.01})
            forces = {s: {"worst_p90": e, "worst_p99": e} for s, e in errors.items()}
            measured = {s: dict(forces[s], mean_ms=t, solver=s.solver, theta=s.theta, threads=8)
                        for s, t in {ev.DIRECT: 10, ev.FMM: 4, budget_bh: 2, matched_bh: 6}.items()}
            job.selections(choices, forces, measured, 8)
            with patch.object(plot, "OUTPUT", folder):
                plot.write_distribution_table({("pbbs_cube", 256): job.rows})
            table = (folder / "tables/evaluation-distribution.tex").read_text()
            self.assertIn(r"\begin{minipage}{4.5in}", table)
            self.assertIn(r"Speedup ($\times$)", table)
            self.assertIn(r"Force error (\%)", table)
            self.assertIn(r"Cube & \textbf{5.00} & 2.50 & 0.9 & 0.2", table)
            measured[ev.FMM]["mean_ms"] = 1
            measured[ev.FMM]["worst_p90"] = forces[ev.FMM]["worst_p90"] = 0.012
            job.rows.clear()
            job.rows.append(dict(measured[ev.FMM], record="measurement"))
            job.selections(choices, forces, measured, 8)
            with patch.object(plot, "OUTPUT", folder):
                plot.write_distribution_table({("pbbs_cube", 256): job.rows})
            table = (folder / "tables/evaluation-distribution.tex").read_text()
            self.assertIn(r"Cube & 5.00 & \textbf{10.00} & 0.9 & 1.2$^{*}$", table)

    def test_real_drivers_and_portable_summaries(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            # Exercise both team sizes when testing the default OpenMP build.
            openmp = "OPENMP=1" in (ROOT / "build/distribution_bench.build.txt").read_text().splitlines()
            team = 2 if openmp else 1
            design = ev.Design(steps=2, pilot_threads=team, thread_counts=tuple(range(1, team + 1)),
                               angles=(0.2, 0.8), refinements=1, pilot=(0, 2),
                               scaling=(0, 2), force=(0, 2), distribution=(1, 3))
            name = "pbbs_cube/n256"
            source = ROOT / "gen-scenario/inputs" / (name + ".txt")
            slim = work / "portable"
            for experiment in ("force", "comparison", "distribution"):
                args = (experiment, name, work, source, design, {"available_physical_cores": team}, "test")
                with patch.object(ev, "PARALLEL_SIZES", (256,)):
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
                        if row["phase"] == "pilot":
                            self.assertEqual(int(row["samples"]), 1)
                        self.assertTrue((folder / row["reference"]).is_file())
                        self.assertTrue((folder / row["snapshot_state"]).is_file())
                        self.assertEqual(float(row["worst_p90"]),
                                         max(float(row["initial_p90"]), float(row["final_p90"])))
                if experiment in ("comparison", "distribution"):
                    trajectories = [r for r in measured if r["workload"] == "trajectory"]
                    ks = rows(folder / "raw/ks.csv")
                    for r in trajectories:
                        if r["solver"] != "direct":
                            paired = [s for s in ks if s["actual"] == r["output"]]
                            self.assertCountEqual([s["component"] for s in paired], ("x","y","z","ax","ay","az"))
                            self.assertTrue(all(s["reference"] == r["reference"] for s in paired))
                        if experiment == "comparison" and r["phase"] == "publication":
                            one = next(s for s in trajectories if s["phase"] == "publication" and
                                       s["threads"] == "1" and s["solver"] == r["solver"] and s["theta"] == r["theta"])
                            self.assertAlmostEqual(float(r["strong_speedup"]), float(one["mean_ms"]) / float(r["mean_ms"]))
                if experiment == "comparison":
                    expected_order = [team, 1] if team > 1 else [1]
                    self.assertEqual(meta["threads"], expected_order)
                    sample_order = [int(s["threads"]) for s in samples if s["phase"] == "publication"]
                    self.assertEqual(list(dict.fromkeys(sample_order)), expected_order)
                    calibration = json.loads((folder / "calibration.json").read_text())
                    pilot = [r for r in measured if r["phase"] == "pilot"]
                    self.assertEqual(len(calibration["measurements"]), len(pilot))
                    for saved, final in zip(calibration["measurements"], pilot):
                        self.assertEqual(saved["output"], final["output"])
                        self.assertEqual(saved["worst_p90"], float(final["worst_p90"]))
                        self.assertEqual(saved["mean_ms"], float(final["mean_ms"]))
                    self.assertEqual({(r["phase"], int(r["threads"])) for r in measured if r["workload"] == "force"},
                                     {("pilot", team)})
                    published = [r for r in trajectories if r["phase"] == "publication"]
                    matches = [r for r in summary if r["record"] == "selection"]
                    self.assertEqual(len(matches), len(design.thread_counts))
                    for match in matches:
                        timed = [r for r in published if r["threads"] == match["threads"]]
                        solvers = ["direct", "fmm"]
                        if match["status"] == "qualified":
                            solvers.append("barnes-hut")
                            self.assertTrue(ev.within_band(float(match["worst_p90"]), float(match["partner_p90"])))
                        else:
                            self.assertEqual(match["status"], "no measured match")
                        self.assertCountEqual([r["solver"] for r in timed], solvers)
                if experiment == "distribution":
                    self.assertEqual(meta["budgets"], {"1%": 0.01})
                    self.assertEqual(meta["threads"], [team])
                    with patch.object(plot, "inputs", return_value=[name]):
                        publication = plot.evaluation_data(work, experiment)
                    sweep, picks = plot.distribution_sweep_data(work, publication)["pbbs_cube", 256]
                    self.assertEqual(sum(len(r["times"]) for r in sweep), len(samples))
                    self.assertEqual({(r["phase"], r["snapshot"]) for r in sweep},
                                     {(r["phase"], r["snapshot"]) for r in measured})
                    for purpose, settings in picks.items():
                        qualified = [r for r in summary if r["purpose"] == purpose and r["status"] == "qualified"]
                        expected = {(r["solver"], float(r["theta"]) if r["theta"] else None) for r in qualified}
                        if qualified and purpose == "FMM-matched":
                            expected.add((ev.FMM.solver, ev.FMM.theta))
                        self.assertEqual(settings, expected)
                    published = [r for r in trajectories if r["phase"] == "publication"]
                    self.assertTrue(all(int(r["samples"]) == design.distribution[1] for r in published))
                    direct = next(r for r in published if r["solver"] == "direct")
                    selections = [r for r in summary if r["record"] == "selection"]
                    self.assertCountEqual([r["purpose"] for r in selections], ["1%"] * 3 + ["FMM-matched"])
                    for r in selections:
                        if r["purpose"] == "1%" and r["status"] == "qualified":
                            self.assertAlmostEqual(float(r["direct_over_solver"]),
                                                   float(direct["mean_ms"]) / float(r["mean_ms"]))
                        else:
                            self.assertFalse(r["direct_over_solver"])
                dest = slim / experiment / name
                dest.mkdir(parents=True)
                for file in ("settings.json", "summary.csv"):
                    shutil.copyfile(folder / file, dest / file)
            with patch.dict(ev.SIZES, {experiment: (256,) for experiment in ev.SIZES}):
                with contextlib.redirect_stderr(io.StringIO()) as missing:
                    self.assertIn(("pbbs_cube", 256), plot.evaluation_data(slim, "force"))
                self.assertIn("pbbs_plummer/n256", missing.getvalue())
                with patch.object(plot, "OUTPUT", work), contextlib.redirect_stderr(io.StringIO()) as missing:
                    self.assertEqual(plot.main(["--evaluation", str(slim), "--only", "distribution"]), 0)
                self.assertIn("pbbs_kuzmin/n256", missing.getvalue())
                self.assertNotIn("Missing scaling", missing.getvalue())
                table = (work / "tables/evaluation-distribution.tex").read_text()
                self.assertIn(r"Family & BH & FMM & BH & FMM", table)
                self.assertIn(r"Kuzmin & \multicolumn{4}{c}{Unmeasured}", table)
                # Rendering is optional in a standard-library-only installation.
                if os.environ.get("NBODY_TEST_RENDER") == "1":
                    with patch.object(plot, "OUTPUT", work):
                        self.assertEqual(plot.main(["--evaluation", str(slim), "--only", "force"]), 0)
                        self.assertEqual((work / "tables/evaluation-distribution.tex").read_text(), table)
                        self.assertEqual(plot.main(["--evaluation", str(work), "--only", "distribution-sweep"]), 0)
                    from PIL import Image
                    for stem in ("evaluation-force", "evaluation-distribution-sweep-cube-n256"):
                        with Image.open(work / "figures" / (stem + ".png")) as image:
                            self.assertEqual(image.format, "PNG")
                            self.assertEqual(image.width, 4200)
                            self.assertAlmostEqual(image.info["dpi"][0], 600, places=1)
                            self.assertIn("256 bodies", image.info["Description"])
                    self.assertFalse(list(work.rglob("*-caption.tex")))
                    self.assertFalse(list(work.rglob("*.pdf")))

    def test_interrupted_job_has_no_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = ROOT / "gen-scenario/inputs/pbbs_cube/n256.txt"
            with patch.object(ev, "run_experiment", side_effect=ValueError("driver failed")):
                with self.assertRaisesRegex(ValueError, "driver failed"):
                    ev.run_slice("force", "pbbs_cube/n256", root, source, replace(ev.Design(), pilot_threads=1),
                                 {"available_physical_cores": 1}, "test")
            folder = root / "force/pbbs_cube/n256"
            self.assertTrue((folder / "raw/input.txt").exists())
            self.assertFalse((folder / "summary.csv").exists())

    def test_restart_reuses_complete_groups_and_replaces_partial_group(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            name = "pbbs_cube/n256"
            design = ev.Design(steps=2, pilot_threads=1, thread_counts=(1,), angles=(0.2, 0.8),
                               refinements=0, pilot=(0, 2), scaling=(0, 2))
            original = ev.Slice.measure_group
            executed = []

            def interrupted(job, folder, key, setting, repetitions, state):
                if len(executed) == 2:
                    (folder / "acceleration.csv").write_text("interrupted output")
                    raise KeyboardInterrupt()
                executed.append(str(folder))
                return original(job, folder, key, setting, repetitions, state)

            host = {"available_physical_cores": 1, "host": "node-a"}
            with patch.object(ev, "host_info", return_value=host), \
                 patch.object(ev, "evaluation_id", return_value="test-id"):
                with patch.object(ev.Slice, "measure_group", new=interrupted):
                    with self.assertRaises(KeyboardInterrupt):
                        ev.run_or_resume("comparison", name, root, design, "test-id", "test")
                attempt = root / "test-id/comparison/pbbs_cube/.attempts/n256-resume"
                saved = {p.relative_to(attempt): p.read_bytes() for p in attempt.rglob("complete.json")}
                self.assertEqual(len(saved), 2)
                self.assertFalse((root / "test-id/comparison" / name).exists())

                def resumed(job, folder, key, setting, repetitions, state):
                    self.assertNotIn(str(folder), executed)
                    return original(job, folder, key, setting, repetitions, state)

                host["host"] = "node-b"
                with patch.object(ev.Slice, "measure_group", new=resumed):
                    ev.run_or_resume("comparison", name, root, design, "test-id", "test")
                final = root / "test-id/comparison" / name
                self.assertFalse(attempt.exists())
                for path, content in saved.items():
                    self.assertEqual((final / path).read_bytes(), content)
                samples = rows(final / "samples.csv")
                unique = {tuple(row[k] for k in (*ev.KEY, "sample")) for row in samples}
                self.assertEqual(len(samples), len(unique))
                measured = [r for r in rows(final / "summary.csv") if r["record"] == "measurement"]
                self.assertEqual(len(samples), sum(int(r["samples"]) for r in measured))
                self.assertEqual({r["measurement_host"] for r in measured}, {"node-a", "node-b"})
                for row in measured:
                    times = [float(s["seconds"]) for s in samples if all(s[k] == row[k] for k in ev.KEY)]
                    divisor = design.steps if row["workload"] == "trajectory" else 1
                    self.assertAlmostEqual(float(row["mean_ms"]), statistics.mean(times) * 1000 / divisor)
                with patch.object(ev, "run_slice", side_effect=AssertionError("reran published input")):
                    ev.run_or_resume("comparison", name, root, design, "test-id", "test")

    def test_cross_host_ratios_are_omitted(self):
        a = dict(mean_ms=10, measurement_host="node-a")
        b = dict(mean_ms=2, measurement_host="node-b")
        for field in ("strong_speedup", "bh_over_fmm", "direct_over_solver"):
            row = {}
            ev.timing_ratio(row, a, b, field)
            self.assertNotIn(field, row)
            self.assertIn("cross-host", row["timing_warning"])

    def test_resume_rejects_changed_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = ROOT / "gen-scenario/inputs/pbbs_cube/n256.txt"
            design = replace(ev.Design(), pilot_threads=1)
            args = ("force", "pbbs_cube/n256", root, source, design,
                    {"available_physical_cores": 1}, "test")
            with patch.object(ev, "run_experiment", side_effect=KeyboardInterrupt()):
                with self.assertRaises(KeyboardInterrupt):
                    ev.run_slice(*args, fingerprint="old")
            with self.assertRaisesRegex(ValueError, "evaluation_id mismatch"):
                ev.run_slice(*args, fingerprint="new", resume=True)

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
            squeue = work / "squeue"
            squeue.write_text("#!/bin/sh\ncat queued\n")
            squeue.chmod(0o755)
            (work / "queued").touch()
            data = "path with spaces"
            fingerprint = ev.evaluation_id(ev.Design())
            launcher = ["bash", "bench/submit_evaluation.sh"]
            options = ["--data", data, "--partition", "test"]
            env = {**os.environ, "PATH": str(work) + os.pathsep + os.environ["PATH"]}
            for override, short, long in [(None, "60", "240"), ("30:00", "60", "240"),
                                          ("90", "90", "240"), ("1-00", "1-00", "1-00")]:
                with self.subTest(override=override):
                    (work / "calls").write_text("")
                    args = [*launcher, "all", *options]
                    if override:
                        args.extend(["--time", override])
                    subprocess.run(args, cwd=work, env=env, check=True, capture_output=True)
                    calls = iter((work / "calls").read_text().splitlines())
                    for experiment in ("force", "comparison", "distribution"):
                        for name in ev.inputs(experiment):
                            self.assertEqual(next(calls), "--parsable")
                            job_name = next(calls)
                            self.assertTrue(job_name.startswith(f"--job-name=nbody-{experiment}-"))
                            cores = max(ev.teams_for(experiment, name, ev.Design()))
                            limit = long if experiment == "comparison" and name.endswith("/n100000") else short
                            expected = [f"--cpus-per-task={cores}", "--mem=4G", f"--time={limit}",
                                        "--partition=test", "bench/evaluate.sbatch", experiment, name,
                                        "--data", data, "--expect-id", fingerprint]
                            self.assertEqual([next(calls) for _ in expected], expected)
                    self.assertIsNone(next(calls, None))

            # Resource changes on resubmission still skip queued and published inputs.
            force_command = [*launcher, "force", *options, "--time", "24:00:00"]
            queued_name = (work / "calls").read_text().splitlines()[1].split("=", 1)[1]
            (work / "queued").write_text(queued_name + "\n")
            name = ev.inputs("force")[1]
            folder = work / data / fingerprint / "force" / name
            folder.mkdir(parents=True)
            (folder / "summary.csv").touch()
            settings = dict(evaluation_id=fingerprint, experiment="force", input=name)
            (folder / "settings.json").write_text(json.dumps(settings))
            (work / "calls").write_text("")
            subprocess.run(force_command, cwd=work, env=env, check=True, capture_output=True)
            self.assertEqual((work / "calls").read_text(), "")

    def test_comparison_grid_and_insufficient_allocation(self):
        names = ev.inputs("comparison")
        self.assertEqual(names, [f"pbbs_{family}/n{n}" for family in ("cube", "ball", "shell", "plummer", "kuzmin")
                                 for n in (1024, 4096, 10000, 50000, 100000)])
        for name in names:
            self.assertTrue((ROOT / "gen-scenario/inputs" / (name + ".txt")).is_file())
            teams = (8,) if name.endswith(("/n1024", "/n50000")) else (8, 1, 4, 16)
            self.assertEqual(ev.teams_for("comparison", name, ev.Design()), teams)
        with self.assertRaisesRegex(ValueError, "needs 16 physical cores"):
            ev.run_slice("comparison", "pbbs_shell/n100000", None, None, ev.Design(), {"available_physical_cores": 8}, "")

    def test_worker_forwards_arguments_and_placement(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            srun = work / "srun"
            srun.write_text('#!/bin/sh\n[ -z "${SLURM_THREADS_PER_CORE+x}" ] || exit 99\nprintf "%s\\n" "$OMP_PLACES" "$OMP_PROC_BIND" "$OMP_DYNAMIC" "$@"\n')
            srun.chmod(0o755)
            env = {**os.environ, "PATH": str(work) + os.pathsep + os.environ["PATH"],
                   "SLURM_SUBMIT_DIR": str(ROOT), "SLURM_CPUS_PER_TASK": "16",
                   "SLURM_JOB_ID": "123", "SLURM_MEM_PER_NODE": "4096", "SLURM_THREADS_PER_CORE": "1"}
            command = ["bash", str(ROOT / "bench/evaluate.sbatch"), "scaling", "pbbs_cube/n1024",
                       "--data", "path with spaces"]
            args = subprocess.check_output(command, cwd=work, env=env, text=True).splitlines()
            args = args[1:]  # Allocation startup record precedes the mocked step.
            self.assertEqual(args[:3], ["cores", "close", "FALSE"])
            self.assertIn("--immediate=60", args)
            self.assertIn("--mem=4096", args)
            self.assertIn("--cpus-per-task=16", args)
            timestep = ["bash", str(ROOT / "bench/timesteps.sbatch"), "pbbs_plummer/n4096",
                        "--root", "path with spaces"]
            args_ts = subprocess.check_output(timestep, cwd=work, env=env, text=True).splitlines()[1:]
            self.assertEqual(args_ts[:args_ts.index("python3")], [v.replace("--cpus-per-task=16", "--cpus-per-task=8") for v in args[:args.index("python3")]])
            self.assertEqual(args_ts[args_ts.index("python3"):],
                             ["python3", "-u", "bench/timesteps.py", *timestep[2:]])
            srun.write_text("#!/bin/sh\nexit 42\n")
            self.assertEqual(subprocess.run(command, cwd=work, env=env, stdout=subprocess.DEVNULL).returncode, 42)
            self.assertEqual(args[args.index("python3"):], ["python3", "-u", "bench/evaluate.py",
                                                            "run", *command[2:]])


if __name__ == "__main__":
    unittest.main()
