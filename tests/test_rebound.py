"""REBOUND distribution sweeps, reference reuse, and external comparisons."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import compare_external as external
import rebound as rb


class ReboundTests(unittest.TestCase):
    def test_array_dispatches_the_five_4096_body_inputs(self):
        families = ("pbbs_plummer", "pbbs_shell", "pbbs_kuzmin", "galaxy_merger", "spiral_merger")
        names = [f"{family}/n4096" for family in families]
        self.assertEqual(list(rb.BASE_SETTINGS), names)
        script = rb.ROOT / "bench/rebound.sbatch"
        self.assertIn("#SBATCH --array=0-4", script.read_text().splitlines())
        with TemporaryDirectory() as tmp:
            # Capture the worker command that each array task would pass to srun.
            srun = Path(tmp) / "srun"
            srun.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            srun.chmod(0o755)
            env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"],
                       SLURM_SUBMIT_DIR=str(rb.ROOT), SLURM_JOB_ID="local",
                       SLURM_CPUS_PER_TASK="8", SLURM_MEM_PER_NODE="4096")
            sbatch = Path(tmp) / "sbatch"
            sbatch.write_text('#!/bin/sh\nprintf "%s\\n" "$*"\n')
            sbatch.chmod(0o755)
            commands = subprocess.check_output(["bash", rb.ROOT / "bench/submit_rebound.sh"],
                                               text=True, env=env).splitlines()
            self.assertEqual(commands, [f"--cpus-per-task={n} bench/rebound.sbatch" for n in (4, 8, 16)])
            for index, name in enumerate(names):
                self.assertEqual(len(rb.read_state(rb.ts.CATALOG / (name + ".txt"))), 4096)
                for threads in (4, 8, 16):
                    with self.subTest(name=name, threads=threads):
                        job = dict(env, SLURM_ARRAY_TASK_ID=str(index), SLURM_CPUS_PER_TASK=str(threads))
                        args = subprocess.check_output(["bash", script, "--data", tmp], text=True, env=job)
                        self.assertIn(f"--cpus-per-task={threads}", args.splitlines())
                        self.assertEqual(args.splitlines()[-7:], ["bench/rebound.py", "run", name,
                                                                  "--data", tmp, "--threads", str(threads)])

    def test_each_configuration_gets_one_warmup_and_one_measurement(self):
        grid = rb.configurations(1 / 256, .01, .5)
        self.assertEqual(len(grid), 24)
        for method in rb.METHODS:
            dynamic = method == "per_particle"
            step, base = ("eta", .01) if dynamic else ("dt", 1 / 256)
            points = {(s[step], s["theta"]) for s in grid if s["method"] == method}
            self.assertEqual(points, {(base * k, a) for k in (2, 1, .5, .25) for a in (.5, .25)})

        calls = []

        def measure(output, **config):
            calls.append(config)
            error = .75 if config["method"] == "global" else .125
            if "warmup" in output.name:
                error = 1
            return dict(seconds=len(calls), position_ks_x=0,
                        position_ks_y=error, position_ks_z=0, position_ks_max=error)

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            summary = rb.comparison(folder, "test", grid, 4, measure)
            with (folder / "samples.csv").open() as stream:
                samples = list(csv.DictReader(stream))
        self.assertEqual(calls, [config for config in grid for _ in range(2)])
        self.assertEqual(len(samples), 48)
        self.assertEqual(len({s["output"] for s in samples}), 48)
        self.assertEqual({s["threads"] for s in samples}, {"4"})
        self.assertEqual([(s["phase"], s["repetition"]) for s in samples],
                         [("warmup", "0"), ("measured", "1")] * 24)
        self.assertEqual(sorted(row["seconds"] for row in summary), list(range(2, 49, 2)))
        self.assertEqual([r["position_ks_max"] for r in summary], [.125] * 16 + [.75] * 8)

    def test_summary_combines_core_counts_and_excludes_previous_sweep(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "pbbs_plummer/n4096"
            legacy = folder / "single-run"
            legacy.mkdir(parents=True)
            (legacy / "summary.json").write_text(json.dumps({"configurations": [{"seconds": 9}]}))
            for threads in (4, 8, 16):
                team = folder / f"t{threads}"
                team.mkdir()
                (team / "summary.json").write_text(json.dumps({"configurations": [{"threads": threads}]}))
            output = subprocess.check_output([sys.executable, rb.__file__, "summary", "--data", tmp],
                                             text=True)
            self.assertEqual(list(csv.DictReader(output.splitlines())), [{"threads": str(n)} for n in (4, 8, 16)])

    def test_all_solvers_receive_the_requested_openmp_team(self):
        source = rb.ROOT / "tests/data/two_body.txt"
        bodies = rb.read_state(source)
        for threads in (4, 8, 16):
            for method in rb.METHODS:
                with self.subTest(threads=threads, method=method):
                    # Inspect the native process launch without requiring a 16-core test host.
                    with patch.object(subprocess, "check_output", side_effect=OSError("test launch")) as launch:
                        with self.assertRaisesRegex(OSError, "test launch"):
                            dt, eta = (None, .01) if method == "per_particle" else (1 / 128, None)
                            rb.sample(source, bodies, [], 8, None, method, dt, eta, .5, threads)
                    env = launch.call_args.kwargs["env"]
                    self.assertEqual(env["OMP_NUM_THREADS"], str(threads))
                    self.assertEqual(env["OMP_THREAD_LIMIT"], str(threads))

    def test_archived_reference_uses_only_8192_steps(self):
        source = rb.ROOT / "tests/data/two_body.txt"
        bodies = rb.read_state(source)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "input/pair"
            folder.mkdir(parents=True)
            endpoint = folder / "ref-8192.txt"
            endpoint.write_bytes(source.read_bytes())
            (folder / "ref-16384.txt").write_text("must never be read")
            settings = dict(input="pair", input_sha256=rb.digest(source), horizon=1, eps=.002, recenter=False)
            (folder / "settings.json").write_text(json.dumps(settings))
            (folder / "summary.json").write_text(json.dumps(dict(reference="ref-16384.txt",
                                                                 refinement=[dict(steps=8192)])))
            args = ([root], root / "cache", "pair", source, rb.digest(source), bodies)
            with patch.object(rb.ts, "reference", side_effect=AssertionError("regenerated reference")):
                rows, info = rb.get_reference(*args, threads=4)
                self.assertEqual(rows, [r[1:7] for r in bodies])
                self.assertEqual((info["steps"], info["sha256"]), (8192, rb.digest(endpoint)))
                for key, value in (("input_sha256", "other"), ("eps", 0), ("recenter", True)):
                    (folder / "settings.json").write_text(json.dumps(dict(settings, **{key: value})))
                    with self.assertRaisesRegex(ValueError, "Incompatible reference"):
                        rb.get_reference(*args, threads=16)

    def test_computed_reference_is_verified_on_reuse(self):
        source = rb.ROOT / "tests/data/two_body.txt"
        bodies = rb.read_state(source)
        with TemporaryDirectory() as tmp:
            args = ([], Path(tmp), "pair", source, rb.digest(source), bodies)
            with patch.object(rb.ts, "reference", wraps=rb.ts.reference) as generate:
                first = rb.get_reference(*args, threads=4)
                self.assertEqual(rb.get_reference(*args, threads=16), first)
                self.assertEqual([call.args[-1] for call in generate.call_args_list], [8192])
                self.assertEqual(generate.call_args.kwargs["threads"], 4)
            Path(first[1]["path"]).write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "Incompatible cached reference"):
                rb.get_reference(*args, threads=16)

    def test_external_metrics_and_direct_check(self):
        actual = [[3, 0, 1, 2, 0, 0, 0], [1, 0, 1, 2, 0, 0, 0], [2, 0, 3, 2, 0, 0, 0]]
        reference = list(reversed(actual))
        for state in (actual, reference):
            self.assertEqual(external.sample_metrics(actual, state, 1, False)["position_ks_max"], 0)
        shifted = [r[:] for r in actual]
        shifted[0][2] = 3
        position = external.sample_metrics(shifted, reference, 1, False)
        self.assertEqual([position[key] for key in rb.METRICS], [0, 1/3, 0, 1/3])
        vectors = [r[1:4] for r in actual]
        accel = external.sample_metrics([r[1:4] for r in shifted], vectors, 0, False)
        self.assertEqual(accel, dict(acceleration_ks_ax=0, acceleration_ks_ay=1/3,
                                     acceleration_ks_az=0, acceleration_ks_max=1/3))
        # Marginal CDFs agree exactly even when corresponding Direct forces are swapped.
        with self.assertRaisesRegex(ValueError, "Direct accelerations disagree"):
            external.sample_metrics(vectors[::-1], vectors, 0, True)

    def test_external_repetitions_use_their_own_output_and_softening(self):
        source = rb.ROOT / "tests/data/two_body.txt"
        bodies = rb.read_state(source)

        def run_sample(binary, method, eps, args, instance, output, environment, log, box_size):
            # Only the last measured approximate endpoint has a shifted x distribution.
            offset = 10 if eps == 0 else 0
            if method != "direct" and ".sample-1" not in output.name:
                offset += 100
            rows = [body[:] for body in bodies]
            for row in rows:
                row[1] += offset
            if args.steps:
                output.write_text("2\n" + "".join(" ".join(map(str, r)) + "\n" for r in rows))
            else:
                with output.open("w", newline="") as stream:
                    csv.writer(stream).writerows(r[1:4] for r in rows)
            return 1

        with TemporaryDirectory() as tmp, patch.object(external, "run_sample", run_sample):
            for steps, field in ((0, "acceleration"), (2, "position")):
                args = argparse.Namespace(steps=steps, samples=2, warmups=1, threads=1,
                                          theta=.3, order=6, dt=.01, eps=.002, rebound_box_size=None)
                folder = Path(tmp) / field
                rows = list(external.compare_case(folder, source, Path(tmp), {}, args))
                self.assertEqual(len(rows), 6)
                for row in rows:
                    method = row["method"]
                    expected = 0 if method == "direct" else 1
                    key = field + "_ks_max"
                    self.assertEqual(row[key], expected)
                    with (folder / f"{row['implementation']}-{method}.samples.csv").open() as stream:
                        samples = list(csv.DictReader(stream))
                    self.assertEqual([float(r[key]) for r in samples], [0, expected])
                    self.assertNotEqual(samples[0]["output"], samples[1]["output"])
                    for r in samples:
                        self.assertTrue((folder / r["output"]).exists())
                        self.assertTrue((folder / r["reference"]).exists())
                        self.assertEqual("unsoftened" in r["reference"], method == "fmm")

    @unittest.skipUnless(rb.ADAPTER.is_file() and rb.LIBRARY.is_file(), "optional REBOUND adapter")
    def test_native_endpoints(self):
        source = rb.ROOT / "tests/data/two_body.txt"
        bodies = rb.read_state(source)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            truth, _ = rb.get_reference([], folder, "pair", source, rb.digest(source), bodies, threads=4)
            for method in rb.METHODS:
                output = folder / f"{method}.csv"
                dynamic = method == "per_particle"
                row = rb.sample(source, bodies, truth, 8, output, method,
                                None if dynamic else 1 / 128, .01 if dynamic else None, .5, threads=4)
                with output.open() as stream:
                    positions = [[float(v) for v in r.values()] for r in csv.DictReader(stream)]
                self.assertGreater(row["seconds"], 0)
                self.assertEqual(len(positions), len(truth))
                self.assertEqual(row["position_ks_max"],
                                 max(rb.component_ks(positions, truth, "position", "xyz").values()))


if __name__ == "__main__":
    unittest.main()
