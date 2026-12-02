#!/usr/bin/env python3
"""Compare force evaluations or complete trajectories against REBOUND and ExaFMM-t."""
import argparse
import csv
import json
import math
import os
import platform
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from tempfile import mkdtemp

from common import ROOT, read_state, validate_bodies


METHODS = (
    ("direct", "nbody", "nbody_force"),
    ("direct", "rebound", "rebound_force"),
    ("barnes-hut", "nbody", "nbody_force"),
    ("barnes-hut", "rebound", "rebound_force"),
    ("fmm", "nbody", "nbody_force"),
    ("fmm", "exafmm", "exafmm_force"),
)


def accelerations(path, count):
    with path.open() as stream:
        rows = [tuple(map(float, row)) for row in csv.reader(stream)]
    if len(rows) != count or any(len(row) != 3 or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError(f"Invalid acceleration output: {path}")
    return rows


def relative_l2(actual, reference):
    error = math.fsum((x - y) ** 2 for a, b in zip(actual, reference) for x, y in zip(a, b))
    scale = math.fsum(x * x for a in reference for x in a)
    if scale == 0:
        raise ValueError("Direct reference has zero acceleration norm")
    return math.sqrt(error / scale)


def run_driver(command, folder, environment, log):
    result = subprocess.run(command, cwd=folder, env=environment, text=True,
                            stdout=subprocess.PIPE, stderr=log)
    if result.returncode:
        raise RuntimeError(f"{Path(command[0]).name} failed. See {log.name}")
    return result.stdout


def nbody_trajectory(binaries, instance, output, method, eps, args, folder, environment, log,
                     samples, warmups):
    solver = "n2" if method == "direct" else method
    command = [binaries / "distribution_bench", instance, str(args.dt), str(args.steps),
               str(samples), str(warmups), "timing", output, solver, str(eps)]
    if method == "barnes-hut":
        command.append(str(args.theta))
    raw = run_driver(command, folder, environment, log)
    return [float(row["seconds"]) for row in csv.DictReader(raw.splitlines())]


def unsoftened_reference(folder, instance, binaries, args, environment, initial):
    prefix = folder / "nbody-direct-unsoftened-reference"
    with prefix.with_suffix(".log").open("w") as log:
        if args.steps:
            output = prefix.with_suffix(".final.txt")
            nbody_trajectory(binaries, instance, output, "direct", 0, args, folder,
                             environment, log, samples=2, warmups=0)
            state = read_state(output)
            validate_bodies(state, initial)
            return state
        output = prefix.with_suffix(".accelerations.csv")
        run_driver([binaries / "nbody_force", instance, output, "direct", "0", "0"],
                   folder, environment, log)
        return accelerations(output, len(initial))


def compare_case(folder, source, binaries, environment, args):
    folder.mkdir()
    instance = folder / "input.txt"
    shutil.copy2(source, instance)
    initial = read_state(instance)
    if len(initial) < 2 or len({tuple(body[1:4]) for body in initial}) != len(initial):
        raise ValueError(f"{source} requires at least two bodies at distinct positions")

    by_method = {}
    references = {}
    box_size = args.rebound_box_size or 4 * max(abs(x) for body in initial for x in body[1:4])
    for method, implementation, binary in METHODS:
        print(f"{source.parent.name}/{source.name}: {implementation} {method}", flush=True)
        prefix = folder / f"{implementation}-{method}"
        output_path = prefix.with_suffix(".final.txt" if args.steps else ".accelerations.csv")
        eps = 0.0 if method == "fmm" else args.eps
        if method == "fmm" and eps not in references:
            references[eps] = unsoftened_reference(folder, instance, binaries, args,
                                                    environment, initial)
        option = ([str(args.order)] if implementation == "exafmm"
                  else [method, str(args.theta), str(eps)])
        steps = [str(args.dt), str(args.steps)]
        samples = []
        with prefix.with_suffix(".log").open("w") as log:
            if args.steps and implementation == "nbody":
                samples = nbody_trajectory(binaries, instance, output_path, method, eps, args, folder,
                                           environment, log, args.samples, args.warmups)
            else:
                command = [binaries / binary, instance, output_path, *option]
                if args.steps:
                    command.extend(steps)
                    if implementation == "rebound":
                        command.append(str(box_size))
                for sample in range(-args.warmups, args.samples):
                    raw = run_driver(command, folder, environment, log)
                    seconds = float(raw.strip().rsplit("\n", 1)[-1])
                    if not math.isfinite(seconds) or seconds <= 0:
                        raise ValueError(f"Invalid timing from {implementation} {method}")
                    if sample >= 0:
                        samples.append(seconds)

        if len(samples) != args.samples or any(not math.isfinite(t) or t <= 0 for t in samples):
            raise ValueError(f"Invalid timing samples from {implementation} {method}")
        with prefix.with_suffix(".samples.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sample", "seconds"))
            writer.writerows(enumerate(samples, 1))
        if args.steps:
            actual = read_state(output_path)
            validate_bodies(actual, initial)
            reference = references.setdefault(eps, actual)
            errors = tuple(math.sqrt(math.fsum(
                (a[k] - r[k]) ** 2 for a, r in zip(actual, reference) for k in axes
            ) / len(initial)) for axes in (range(1, 4), range(4, 7)))
        else:
            actual = accelerations(output_path, len(initial))
            reference = references.setdefault(eps, actual)
            error = relative_l2(actual, reference)
            if method == "direct" and error > 1e-10:
                raise ValueError(f"Direct accelerations disagree for {source}: relative L2 {error:.3g}")
            errors = (error,)
        mean = statistics.mean(samples)
        if implementation == "nbody":
            by_method[method] = mean
        yield (str(source), len(initial), args.threads, method, implementation, eps,
               mean, statistics.stdev(samples), by_method[method] / mean, *errors)


def revision(path):
    result = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return result.stdout.strip() if result.returncode == 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--steps", type=int, default=0,
                        help="leapfrog steps per sample; zero selects the force-only workload")
    parser.add_argument("--dt", type=float, default=0.00025, help="trajectory timestep")
    parser.add_argument("--rebound-box-size", type=float,
                        help="root box side length for REBOUND trajectories")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--eps", type=float, default=0.002,
                        help="Plummer softening for NBodySim and REBOUND direct and Barnes–Hut")
    parser.add_argument("--theta", type=float, default=0.3)
    parser.add_argument("--order", type=int, default=6)
    parser.add_argument("--rebound-dir", type=Path, default=ROOT / "third_party/rebound")
    parser.add_argument("--exafmm-dir", type=Path, default=ROOT / "third_party/exafmm-t",
                        help="checkout used to build ExaFMM-t, for recording provenance")
    args = parser.parse_args()
    if (args.threads < 1 or args.samples < 2 or args.warmups < 0
            or not math.isfinite(args.theta) or not 0 <= args.theta <= 1
            or not 2 <= args.order <= 16):
        parser.error("Require positive threads, at least two samples, nonnegative warmups, theta in [0, 1], and order 2–16")
    if (not 0 <= args.steps <= 2147483647 or not math.isfinite(args.dt) or args.dt <= 0
            or not math.isfinite(args.dt * args.steps)
            or (args.rebound_box_size is not None
                and (not math.isfinite(args.rebound_box_size) or args.rebound_box_size <= 0))):
        parser.error("Invalid trajectory step count, timestep or box size")
    squared_eps = args.eps * args.eps
    if (args.eps < 0 or not math.isfinite(squared_eps)
            or (args.eps > 0 and squared_eps == 0)):
        parser.error("Invalid Plummer softening length")
    inputs = [path.resolve() for path in args.inputs]
    if not all(path.is_file() for path in inputs):
        parser.error("All input paths must be existing files")
    files = [ROOT / "build" / name for name in dict.fromkeys(binary for _, _, binary in METHODS)]
    if args.steps:
        files = [path for path in files if path.name != "nbody_force"]
        files.append(ROOT / "build/distribution_bench")
    library = args.rebound_dir.resolve() / "librebound.so"
    if not all(path.is_file() for path in [*files, library]):
        parser.error("Build external-force-benchmark and supply --rebound-dir containing librebound.so")

    if args.steps and args.threads > 1:
        config = subprocess.check_output([ROOT / "build/distribution_bench", "--build-info"], text=True)
        if not json.loads(config)["openmp"]:
            parser.error("A multi-threaded trajectory comparison requires an OpenMP NBodySim build")

    root = ROOT / "results"
    root.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="external-trajectory-" if args.steps else "external-force-", dir=root))
    binaries = output / "bin"
    binaries.mkdir()
    for path in [*files, library]:
        shutil.copy2(path, binaries / path.name)
    environment = {**os.environ, "OMP_NUM_THREADS": str(args.threads),
                   "OMP_THREAD_LIMIT": str(args.threads), "OMP_DYNAMIC": "FALSE",
                   "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
                   "DYLD_LIBRARY_PATH": str(binaries), "LD_LIBRARY_PATH": str(binaries)}
    (output / "settings.json").write_text(json.dumps({
        "platform": platform.platform(),
        "nbody_revision": revision(ROOT),
        "rebound_revision": revision(args.rebound_dir),
        "exafmm_revision": revision(args.exafmm_dir),
        "threads": args.threads, "samples": args.samples, "warmups": args.warmups,
        "theta": args.theta, "exafmm_order": args.order, "exafmm_leaf_size": 400,
        "physics": "Newtonian gravity with optional Plummer softening, G=1",
        "direct_barnes_hut_eps": args.eps, "fmm_eps": 0,
        "error_reference": "NBodySim direct with matching softening",
        "steps": args.steps, "dt": args.dt if args.steps else None,
        "rebound_box_size": args.rebound_box_size,
        "scope": ("whole leapfrog trajectory, including ExaFMM invariant precomputation"
                  if args.steps else "one force evaluation including tree setup, excluding ExaFMM invariant precomputation"),
    }, indent=2) + "\n")
    status = output / "status.txt"
    status.write_text("running\n")
    print(f"Results: {output}", flush=True)
    try:
        with (output / "summary.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            error_fields = (("position_rms_vs_nbody_direct", "velocity_rms_vs_nbody_direct")
                            if args.steps else ("relative_l2_vs_nbody_direct",))
            writer.writerow(("input", "bodies", "threads", "method", "implementation", "eps",
                             "mean_seconds", "stddev_seconds", "speedup_vs_nbody_same_method",
                             *error_fields))
            for i, source in enumerate(inputs, 1):
                writer.writerows(compare_case(output / f"{i:03d}", source, binaries, environment, args))
    except (OSError, RuntimeError, ValueError) as error:
        status.write_text("failed\n")
        parser.exit(1, f"{error}\n")
    status.write_text("ok\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
