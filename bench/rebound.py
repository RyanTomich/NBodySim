"""Time REBOUND and both NBodySim Barnes–Hut timestep policies across timestep and opening-angle settings."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import timesteps as ts
from common import ROOT, component_ks, read_state, validate_bodies, write_csv

# Base (global dt, per-particle eta, opening angle) from the 4,096-body studies.
BASE_SETTINGS = {
    "pbbs_plummer/n4096": (1 / 256, .01, .675),
    "pbbs_shell/n4096": (1 / 128, .04, .5875),
    "pbbs_kuzmin/n4096": (1 / 512, .005, .5),
    "galaxy_merger/n4096": (1 / 512, .01, .575),
    "spiral_merger/n4096": (1 / 128, .02, .5625),
}
METHODS = ("rebound", "global", "per_particle")
THREAD_COUNTS = (4, 8, 16)
REFERENCE_STEPS = 8192
METRICS = tuple(f"position_ks_{axis}" for axis in ("x", "y", "z", "max"))
ADAPTER = ROOT / "build/rebound_force"
LIBRARY = ROOT / "third_party/rebound/librebound.so"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_reference(roots, cache, name, source, checksum, bodies, threads):
    filename = f"ref-{REFERENCE_STEPS}.txt"
    settings = dict(input=name, input_sha256=checksum, horizon=1, eps=.002, recenter=False)
    spec = dict(**settings, solver="direct", policy="fixed", steps=REFERENCE_STEPS)
    for root in roots:
        folder = root / "input" / name
        endpoint = folder / filename
        if not endpoint.is_file() or not (folder / "summary.json").is_file():
            continue
        archived = json.loads((folder / "settings.json").read_text())
        if any(archived.get(k) != v for k, v in settings.items()):
            raise ValueError(f"Incompatible reference settings: {folder}")
        summary = json.loads((folder / "summary.json").read_text())
        if (summary.get("reference") == filename and summary.get("reference_steps", REFERENCE_STEPS) != REFERENCE_STEPS):
            raise ValueError(f"Incompatible reference step count: {folder}")
        if (summary.get("reference") == filename or
                any(r["steps"] == REFERENCE_STEPS for r in summary.get("refinement", []))):
            rows = read_state(endpoint)
            validate_bodies(rows, bodies)
            return [r[1:7] for r in rows], dict(**spec, path=str(endpoint), sha256=digest(endpoint))

    cache.mkdir(parents=True, exist_ok=True)
    endpoint = cache / filename
    manifest = cache / "reference.json"
    if manifest.exists():
        info = json.loads(manifest.read_text())
        if any(info.get(k) != v for k, v in spec.items()) or digest(endpoint) != info["sha256"]:
            raise ValueError(f"Incompatible cached reference: {cache}")
        rows = read_state(endpoint)
        validate_bodies(rows, bodies)
        return [r[1:7] for r in rows], info

    with TemporaryDirectory(dir=cache) as tmp:
        path, rows, _ = ts.reference(Path(tmp), source, bodies, REFERENCE_STEPS, threads=threads)
        path.replace(endpoint)
    info = dict(**spec, path=str(endpoint), sha256=digest(endpoint), threads=threads)
    ts.save(manifest, info)
    return rows, info


def configurations(fixed_step, eta, theta):
    grid = []
    for scale in (2, 1, .5, .25):
        for angle in (theta, theta / 2):
            for method in METHODS:
                dynamic = method == "per_particle"
                grid.append(dict(method=method, dt=None if dynamic else fixed_step * scale,
                                 eta=eta * scale if dynamic else None, theta=angle))
    return grid


def sample(source, bodies, truth, box, output, method, dt, eta, theta, threads):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if method == "rebound":
            final = folder / "final.txt"
            env = ts.ev.thread_env(threads)
            env.update(DYLD_LIBRARY_PATH=str(LIBRARY.parent), LD_LIBRARY_PATH=
                       os.pathsep.join(filter(None, [str(LIBRARY.parent), env.get("LD_LIBRARY_PATH")])))
            command = [ADAPTER, source, final, "barnes-hut", str(theta), ".002",
                       str(dt), str(round(1 / dt)), str(box)]
            seconds = float(subprocess.check_output(command, env=env, text=True))
            state = read_state(final)
            validate_bodies(state, bodies)
            rows = [r[1:7] for r in state]
        else:
            policy = "fixed" if method == "global" else "dynamic"
            rows, stats = ts.trajectory(source, folder, len(bodies), "barnes-hut",
                                        policy, dt if eta is None else eta, theta, include_setup=True, threads=threads)
            seconds = stats["seconds"]
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"Invalid timing for {method}")
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("x", "y", "z"))
        writer.writerows(row[:3] for row in rows)
    return dict(seconds=seconds, **component_ks(rows, truth, "position", "xyz"))


def comparison(folder, name, grid, threads, measure):
    rows = []
    (folder / "endpoints").mkdir(exist_ok=True)
    fields = ("input", "threads", "method", "dt", "eta", "theta", "phase", "repetition", "output", "seconds", *METRICS)
    with (folder / "samples.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, config in enumerate(grid, 1):
            for repetition, phase in enumerate(("warmup", "measured")):
                output = f"endpoints/config-{index:02d}-{phase}.csv"
                row = dict(input=name, threads=threads, **config, phase=phase, repetition=repetition,
                           output=output, **measure(folder / output, **config))
                writer.writerow(row)
                stream.flush()
                if phase == "measured":
                    rows.append(row)
    return sorted(rows, key=lambda row: row["position_ks_max"])


def run(folder, name, roots, threads):
    source = ts.CATALOG / (name + ".txt")
    bodies = read_state(source)
    n = ts.body_count(name)
    if len(bodies) != n:
        raise ValueError(f"Unexpected particle count for {name}")
    host = ts.ev.host_info()
    if host["available_physical_cores"] < threads:
        raise ValueError(f"This sweep requires {threads} physical cores")
    if "OPENMP=1" not in ts.DRIVER.with_suffix(".build.txt").read_text().splitlines():
        raise ValueError("Rebuild timestep_bench with OPENMP=1")
    if "omp_set_num_threads" not in subprocess.check_output(["nm", "-u", LIBRARY], text=True):
        raise ValueError("Rebuild librebound.so with OPENMP=1")
    grid = configurations(*BASE_SETTINGS[name])
    settings = dict(input=name, input_sha256=digest(source), grid=grid, horizon=1, eps=.002,
                    reference_steps=REFERENCE_STEPS, recenter=False, warmups=1, repetitions=1,
                    metric="unweighted marginal position KS", timing="force setup and integration",
                    threads=threads, host=host["host"], job=os.getenv("SLURM_JOB_ID"),
                    build={p.name: digest(p) for p in (ts.DRIVER, ADAPTER, LIBRARY)},
                    revision=ts.ev.command_text(["git", "rev-parse", "HEAD"]),
                    runner={p.name: digest(p) for p in (Path(__file__), Path(ts.__file__),
                                                       ROOT / "bench/common.py", ROOT / "bench/evaluate.py")})
    output = folder / "summary.json"
    if output.exists():
        old = json.loads(output.read_text())["settings"]
        if any(settings[k] != old.get(k) for k in ("input_sha256", "build", "runner")):
            raise ValueError("Completed result uses different inputs or code; choose a fresh --data root")
        print(f"Already complete: {output}")
        return
    cache = folder.parent / "reference" / settings["input_sha256"] / settings["build"][ts.DRIVER.name]
    # A cold reference can be shared by jobs with different core allocations.
    with (folder.parent / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        truth, reference = get_reference(roots, cache, name, source, settings["input_sha256"], bodies, threads)
    ts.save(folder / "reference.json", reference)
    # Coarse trajectories can eject particles beyond the fine Direct endpoint.
    extent = max(max(abs(x) for x in b[1:4]) for b in bodies)
    box = 8 * max(extent, max(max(abs(x) for x in b[:3]) for b in truth))
    settings["rebound_box_size"] = box

    def measure(output, method, dt, eta, theta):
        print(f"{method} dt={dt} eta={eta} theta={theta:g}", flush=True)
        return sample(source, bodies, truth, box, output, method, dt, eta, theta, threads)

    summaries = comparison(folder, name, grid, threads, measure)
    write_csv(folder / "summary.csv", list(summaries[0]), summaries)
    ts.save(output, dict(settings=settings, reference=reference, configurations=summaries))
    print(f"Published: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("run")
    worker.add_argument("input", choices=BASE_SETTINGS)
    worker.add_argument("--threads", type=int, choices=THREAD_COUNTS, default=8)
    worker.add_argument("--archive", type=Path, help="fingerprinted timestep-results directory")
    for cmd in (worker, commands.add_parser("summary")):
        cmd.add_argument("--data", type=Path, default=ROOT / "results/rebound-distribution")
    args = parser.parse_args()
    if args.command == "summary":
        writer = None
        for name in BASE_SETTINGS:
            for threads in THREAD_COUNTS:
                path = args.data / name / f"t{threads}" / "summary.json"
                if path.is_file():
                    rows = json.loads(path.read_text())["configurations"]
                    if writer is None:
                        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
                        writer.writeheader()
                    writer.writerows(rows)
        return
    if args.archive and not (args.archive / "input").is_dir():
        parser.error("--archive must contain an input/ directory")
    roots = ([args.archive.resolve()] if args.archive else
             sorted((ROOT / "results/timesteps").glob("*")))
    folder = args.data.resolve() / args.input / f"t{args.threads}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(folder, args.input, roots, args.threads)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"REBOUND comparison failed: {error}")
