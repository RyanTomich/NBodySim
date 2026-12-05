"""Stock ExaFMM-t and Plummer-softened NBodySim trajectory comparisons."""
import csv
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import exafmm as ex
import timesteps as ts


class ExafmmTests(unittest.TestCase):
    def test_grid_and_slurm_dispatch(self):
        for fixed, eta in ex.BASE_SETTINGS.values():
            scales = (2, 1, .5, .25)
            grid = ex.configurations(fixed, eta, scales, [4, 6])
            self.assertEqual(len(grid), 16)
            self.assertEqual({r["method"] for r in grid}, {"exafmm", "global", "per_particle"})
            for method in ("exafmm", "global", "per_particle"):
                rows = [r for r in grid if r["method"] == method]
                if method == "per_particle":
                    self.assertEqual({r["eta"] for r in rows}, {eta * s for s in scales})
                else:
                    self.assertEqual({r["dt"] for r in rows}, {fixed * s for s in scales})
                if method == "exafmm":
                    self.assertEqual({r["order"] for r in rows}, {4, 6})
                    self.assertEqual({r["eps"] for r in rows}, {0})
                else:
                    self.assertEqual({r["theta"] for r in rows}, {.5})
                    self.assertEqual({r["eps"] for r in rows}, {.002})
        with TemporaryDirectory() as tmp:
            for command in ("sbatch", "srun"):
                path = Path(tmp) / command
                path.write_text('#!/bin/sh\nprintf "%s\\n" "$*"\n')
                path.chmod(0o755)
            env = dict(os.environ, PATH=tmp + os.pathsep + os.environ["PATH"],
                       SLURM_SUBMIT_DIR=str(ex.ROOT), SLURM_JOB_ID="test", SLURM_MEM_PER_NODE="4096")
            script = ex.ROOT / "bench/exafmm.sbatch"
            self.assertIn("#SBATCH --array=0-4", script.read_text())
            output = subprocess.check_output(["bash", ex.ROOT / "bench/submit_exafmm.sh"], env=env, text=True)
            self.assertEqual(output.splitlines(), [f"--cpus-per-task={n} bench/exafmm.sbatch"
                                                   for n in ex.THREAD_COUNTS])
            for index, name in enumerate(ex.BASE_SETTINGS):
                for n in ex.THREAD_COUNTS:
                    job = dict(env, SLURM_ARRAY_TASK_ID=str(index), SLURM_CPUS_PER_TASK=str(n))
                    command = subprocess.check_output(["bash", script], env=job, text=True)
                    self.assertIn(f"--cpus-per-task={n} ", command)
                    self.assertTrue(command.rstrip().endswith(f"bench/exafmm.py run {name} --threads {n}"))

    def test_reference_uses_compatible_softened_archive_and_pins_endpoint(self):
        source = ts.ROOT / "tests/data/two_body.txt"
        bodies = ex.read_state(source)
        spec = dict(input="pair", input_sha256=ex.digest(source), eps=.002, horizon=1, recenter=False)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kind, eps in (("old", 0), ("softened", .002)):
                folder = root / kind / "input/pair"
                folder.mkdir(parents=True)
                ts.save(folder / "settings.json", dict(spec, eps=eps))
                ts.save(folder / "summary.json", dict(reference="ref-16384.txt", reference_steps=16384))
                (folder / "ref-16384.txt").write_bytes(source.read_bytes())
            with patch.object(ts, "reference", side_effect=AssertionError("unexpected integration")):
                args = (root / "cache", [root / "old", root / "softened"], spec, source, bodies, 8192, 4)
                truth, ref = ex.reference(*args)
                self.assertEqual(ref["origin"], str(root / "softened/input/pair/ref-16384.txt"))
                self.assertEqual(truth, [r[1:4] for r in bodies])
                self.assertEqual((truth, ref), ex.reference(*args))
                Path(ref["path"]).write_bytes(b"damaged")
                with self.assertRaisesRegex(ValueError, "Incompatible cached"):
                    ex.reference(*args)

    def test_retry_reuses_only_complete_pairs(self):
        grid = [{"method": "a"}, {"method": "b"}]
        calls = []

        def measure(output, method):
            calls.append(method)
            if len(calls) == 4:
                raise OSError("interrupted")
            output.touch()
            return dict(seconds=1, position_ks_max=0)

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(OSError, "interrupted"):
                ex.comparison(folder, "input", grid, 4, measure)
            rows = ex.comparison(folder, "input", grid, 4, measure)
            self.assertEqual(calls, ["a", "a", "b", "b", "b", "b"])
            self.assertEqual([r["method"] for r in rows], ["a", "b"])
            with (folder / "samples.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)

    def test_measured_exafmm_targets_select_fastest_eligible_nbody_policy(self):
        def row(method, error, seconds):
            return dict(input="test", threads=4, method=method, position_ks_max=error, seconds=seconds,
                        output=f"{method}-{seconds}", dt=.125, eta=None, order=4,
                        eps=0 if method == "exafmm" else .002)
        rows = [row("exafmm", .2, 8), row("global", .1, 4), row("global", .2, 2),
                row("global", .3, 1), row("per_particle", .4, 1)]
        matched, unmet = ex.matched_accuracy(rows)
        self.assertEqual((matched["nbody_seconds"], matched["nbody_position_ks_max"]), (2, .2))
        self.assertEqual((matched["reference_eps"], matched["nbody_eps"], matched["exafmm_eps"]),
                         (.002, .002, 0))
        self.assertEqual(unmet["status"], "unmet")
        self.assertIsNone(unmet["nbody_seconds"])

    @unittest.skipUnless(ex.ADAPTER.is_file(), "optional ExaFMM-t adapter")
    def test_expanding_root_matches_fresh_force_at_final_kick(self):
        # Compare a reused matrix with a fresh evaluation after the radius grows by 50%.
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "expanding.txt"
            bodies = ex.read_state(ts.CATALOG / "pbbs_plummer/n1024.txt")
            with source.open("w") as stream:
                print(len(bodies), file=stream)
                for body in bodies:
                    print(*body[:4], *(2 * x for x in body[1:4]), 0, 0, 0, file=stream)
            final = folder / "final.txt"
            env = dict(ts.ev.thread_env(4), OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                       MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1")
            subprocess.run([ex.ADAPTER, source, final, "4", ".25", "1"], cwd=tmp,
                           env=env, check=True, capture_output=True)
            forces = folder / "fresh.csv"
            subprocess.run([ex.ADAPTER, final, forces, "4"], cwd=tmp, env=env,
                           check=True, capture_output=True)
            for body, fresh in zip(ex.read_state(final), ts.ev.read_vectors(forces, len(bodies))):
                for actual, expected in zip(body[7:], fresh):
                    self.assertAlmostEqual(actual, expected, delta=1e-9 * max(1, abs(expected)))


if __name__ == "__main__":
    unittest.main()
