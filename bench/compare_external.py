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

from common import ROOT, component_ks, read_state, validate_bodies, write_csv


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


def read_output(output, initial, steps):
    if steps:
        state = read_state(output)
        validate_bodies(state, initial)
        return state
    return accelerations(output, len(initial))


def sample_metrics(actual, reference, steps, direct):
    if steps:
        metrics = component_ks(actual, reference, "position", "xyz", first_column=1)
        metrics["velocity_rms_vs_nbody_direct"] = math.sqrt(math.fsum(
            (a[k] - b[k]) ** 2 for a, b in zip(actual, reference) for k in (4, 5, 6)
        ) / len(actual))
    else:
        metrics = component_ks(actual, reference, "acceleration", ("ax", "ay", "az"))
        if direct:
            agreement = relative_l2(actual, reference)
            if agreement > 1e-10:
                raise ValueError(f"Direct accelerations disagree: relative L2 {agreement:.3g}")
    return metrics


def run_sample(binary, method, eps, args, instance, output, environment, log, box_size):
    if binary.name == "distribution_bench":
        solver = "n2" if method == "direct" else method
        command = [binary, instance, str(args.dt), str(args.steps), "1", "0", "timing",
                   output, solver, str(eps)]
        if method == "barnes-hut":
            command.append(str(args.theta))
    else:
        command = [binary, instance, output]
        if binary.name == "exafmm_force":
            command.append(str(args.order))
        else:
            command.extend([method, str(args.theta), str(eps)])
        if args.steps:
            command.extend([str(args.dt), str(args.steps)])
            if binary.name == "rebound_force":
                command.append(str(box_size))

    result = subprocess.run(command, cwd=output.parent, env=environment, text=True,
                            stdout=subprocess.PIPE, stderr=log)
    if result.returncode:
        raise RuntimeError(f"{binary.name} failed. See {log.name}")
    if binary.name == "distribution_bench":
        row, = csv.DictReader(result.stdout.splitlines())
        return float(row["seconds"])
    return float(result.stdout.strip().rsplit("\n", 1)[-1])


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
        binary = binaries / ("distribution_bench" if args.steps and implementation == "nbody" else binary)
        prefix = folder / f"{implementation}-{method}"
        suffix = ".final.txt" if args.steps else ".accelerations.csv"
        eps = 0.0 if method == "fmm" else args.eps
        if method == "fmm" and eps not in references:
            ref = folder / ("nbody-direct-unsoftened-reference" + suffix)
            with ref.with_suffix(".log").open("w") as log:
                direct = binaries / ("distribution_bench" if args.steps else "nbody_force")
                run_sample(direct, "direct", eps, args, instance, ref, environment, log, box_size)
            references[eps] = (ref.name, read_output(ref, initial, args.steps))

        config = dict(input=str(source), bodies=len(initial), threads=args.threads, method=method,
                      implementation=implementation, eps=eps, steps=args.steps,
                      dt=args.dt if args.steps else None,
                      theta=args.theta if method == "barnes-hut" else None,
                      order=args.order if implementation == "exafmm" else None)
        samples = []
        with prefix.with_suffix(".log").open("w") as log:
            for rep in range(1 - args.warmups, args.samples + 1):
                # Keep the last measured output at its historical filename.
                tag = f".sample-{rep}" if 0 < rep < args.samples else ""
                output = prefix.with_suffix(tag + suffix)
                seconds = run_sample(binary, method, eps, args, instance, output, environment, log, box_size)
                if not math.isfinite(seconds) or seconds <= 0:
                    raise ValueError(f"Invalid timing from {implementation} {method}")
                if rep <= 0:
                    continue
                actual = read_output(output, initial, args.steps)
                ref_name, reference = references.setdefault(eps, (output.name, actual))
                metrics = sample_metrics(actual, reference, args.steps, method == "direct")
                samples.append(dict(**config, sample=rep, seconds=seconds, output=output.name,
                                    reference=ref_name, **metrics))
        write_csv(prefix.with_suffix(".samples.csv"), list(samples[0]), samples)
        times = [r["seconds"] for r in samples]
        mean = statistics.mean(times)
        if implementation == "nbody":
            by_method[method] = mean
        yield dict(**config, mean_seconds=mean, stddev_seconds=statistics.stdev(times),
                   speedup_vs_nbody_same_method=by_method[method] / mean,
                   **{key: max(r[key] for r in samples) for key in metrics})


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
    output = Path(mkdtemp(prefix="external-trajectory-ks-" if args.steps else "external-force-ks-", dir=root))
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
        "metric": "unweighted marginal KS; summaries take the maximum over measured repetitions",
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
            writer = None
            for i, source in enumerate(inputs, 1):
                for row in compare_case(output / f"{i:03d}", source, binaries, environment, args):
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
    except (OSError, RuntimeError, ValueError) as error:
        status.write_text("failed\n")
        parser.exit(1, f"{error}\n")
    status.write_text("ok\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
