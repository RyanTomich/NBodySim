"""Time REBOUND and both NBodySim Barnes–Hut timestep policies at a shared endpoint error."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory

import timesteps as ts
from common import ROOT, read_state, validate_bodies, write_csv

# Starting angles from the timestep (4k) and force-matched (10k) studies.
ANGLES = {"pbbs_cube": {4096: .575, 10000: .575},
          "pbbs_plummer": {4096: .675, 10000: .625}}
INPUTS = [f"{family}/n{n}" for n in (4096, 10000) for family in ANGLES]
METHODS = ("rebound", "global", "per_particle")
BUDGET = .01
STEPS = 16384
ADAPTER = ROOT / "build/rebound_force"
LIBRARY = ROOT / "third_party/rebound/librebound.so"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archived_endpoint(roots, name, steps, checksum, bodies):
    for root in roots:
        folder = root / "input" / name
        endpoint = folder / f"ref-{steps}.txt"
        if not endpoint.is_file() or not (folder / "summary.json").is_file():
            continue
        settings = json.loads((folder / "settings.json").read_text())
        expected = dict(input=name, input_sha256=checksum, horizon=1, eps=.002, recenter=False)
        if any(settings.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Incompatible reference settings: {folder}")
        summary = json.loads((folder / "summary.json").read_text())
        if (summary.get("reference") != endpoint.name and
                steps not in [r["steps"] for r in summary.get("refinement", [])]):
            continue
        rows = read_state(endpoint)
        validate_bodies(rows, bodies)
        return endpoint, [r[1:7] for r in rows]
    return None


def get_reference(roots, cache, name, source, checksum, bodies, shape):
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}
    endpoints = []
    for steps in (STEPS // 2, STEPS):
        archived = archived_endpoint(roots, name, steps, checksum, bodies)
        if archived:
            path, rows = archived
        else:
            path, rows, _ = ts.reference(cache, source, bodies, steps)
        paths[str(steps)] = dict(path=str(path), sha256=digest(path))
        endpoints.append(rows)
    change = ts.endpoint_errors(*endpoints, *shape)["error"]
    return endpoints[-1], dict(endpoints=paths, refinement_error=change)


def screen(measure, step, theta):
    rows = [measure(step, theta)]
    if rows[0]["error"] <= BUDGET:
        rows.append(measure(step * 2, theta))
    else:
        for trial_step, angle in ((step / 2, theta), (step / 4, theta), (step / 4, theta / 2)):
            rows.append(measure(trial_step, angle))
            if rows[-1]["error"] <= BUDGET:
                break
    passing = [r for r in rows if r["error"] <= BUDGET]
    return rows, min(passing, key=lambda r: r["seconds"], default=None)


def sample(source, bodies, truth, shape, box, method, step, theta):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if method == "rebound":
            final = folder / "final.txt"
            env = ts.ev.thread_env(ts.THREADS)
            env.update(DYLD_LIBRARY_PATH=str(LIBRARY.parent), LD_LIBRARY_PATH=
                       os.pathsep.join(filter(None, [str(LIBRARY.parent), env.get("LD_LIBRARY_PATH")])))
            command = [ADAPTER, source, final, "barnes-hut", str(theta), ".002",
                       str(step), str(round(1 / step)), str(box)]
            seconds = float(subprocess.check_output(command, env=env, text=True))
            state = read_state(final)
            validate_bodies(state, bodies)
            rows = [r[1:7] for r in state]
        else:
            policy = "fixed" if method == "global" else "dynamic"
            rows, stats = ts.trajectory(source, folder, len(bodies), "barnes-hut",
                                        policy, step, theta, include_setup=True)
            seconds = stats["seconds"]
    error = ts.endpoint_errors(rows, truth, *shape)["error"]
    if not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(error):
        raise ValueError(f"Invalid sample for {method}")
    return dict(method=method, step=step, theta=theta, seconds=seconds, error=error)


def comparison(measure, fixed_step, eta, theta):
    samples, finalists, results = [], {}, {}
    for method in METHODS:
        def pilot(step, angle):
            return dict(measure(method, step, angle), phase="pilot", round=0)
        rows, winner = screen(pilot, eta if method == "per_particle" else fixed_step, theta)
        samples.extend(rows)
        if winner:
            finalists[method] = winner
        else:
            closest = min(rows, key=lambda row: row["error"])
            results[method] = dict(status="budget missed", error=closest["error"], seconds=None,
                                   step=closest["step"], theta=closest["theta"])
    for rep in range(4):
        for method in METHODS[rep % 3:] + METHODS[:rep % 3]:
            if method in finalists:
                chosen = finalists[method]
                row = measure(method, chosen["step"], chosen["theta"])
                samples.append(dict(row, phase="measured" if rep else "warmup", round=rep))
    for method, chosen in finalists.items():
        group = [r for r in samples if r["phase"] == "measured" and r["method"] == method]
        error = max(r["error"] for r in group)
        results[method] = dict(status="ok" if error <= BUDGET else "budget missed", error=error,
                               seconds=statistics.median(r["seconds"] for r in group),
                               step=chosen["step"], theta=chosen["theta"])
    return samples, results


def run(folder, name, roots):
    source = ts.CATALOG / (name + ".txt")
    bodies = read_state(source)
    n = ts.body_count(name)
    if len(bodies) != n:
        raise ValueError(f"Unexpected particle count for {name}")
    shape = ts.geometry(bodies)
    host = ts.ev.host_info()
    if host["available_physical_cores"] < ts.THREADS:
        raise ValueError("REBOUND comparisons require eight physical cores")
    if "OPENMP=1" not in ts.DRIVER.with_suffix(".build.txt").read_text().splitlines():
        raise ValueError("Rebuild timestep_bench with OPENMP=1")
    if "omp_set_num_threads" not in subprocess.check_output(["nm", "-u", LIBRARY], text=True):
        raise ValueError("Rebuild librebound.so with OPENMP=1")
    family = name.split("/")[0]
    settings = dict(input=name, input_sha256=digest(source), budget=BUDGET, horizon=1, eps=.002,
                    threads=ts.THREADS, host=host["host"], job=os.getenv("SLURM_JOB_ID"),
                    build={p.name: digest(p) for p in (ts.DRIVER, ADAPTER, LIBRARY)},
                    revision=ts.ev.command_text(["git", "rev-parse", "HEAD"]),
                    runner=digest(Path(__file__)), half_mass_radius=shape[0])
    output = folder / "summary.json"
    if output.exists():
        old = json.loads(output.read_text())["settings"]
        if any(settings[k] != old[k] for k in ("input_sha256", "build", "runner")):
            raise ValueError("Completed result uses different inputs or code; choose a fresh --data root")
        print(f"Already complete: {output}")
        return
    cache = folder / "reference" / settings["input_sha256"] / settings["build"][ts.DRIVER.name]
    truth, reference = get_reference(roots, cache, name, source, settings["input_sha256"], bodies, shape)
    ts.save(folder / "reference.json", reference)
    if reference["refinement_error"] > .001:
        raise ValueError(f"Unresolved reference for {name}: RMS change {reference['refinement_error']:.4g}")
    # Include both endpoints when sizing the tree for a collapsing or expanding cloud.
    extent = max(max(abs(x) for x in b[1:4]) for b in bodies)
    box = 4 * max(extent, max(max(abs(x) for x in b[:3]) for b in truth))
    settings["rebound_box_size"] = box

    def measure(method, step, angle):
        print(f"{method} step={step:g} theta={angle:g}", flush=True)
        return sample(source, bodies, truth, shape, box, method, step, angle)

    fixed_step, eta = (1 / 512, .005) if family == "pbbs_cube" else (1 / 256, .01)
    samples, results = comparison(measure, fixed_step, eta, ANGLES[family][n])
    write_csv(folder / "samples.csv", list(samples[0]), samples)
    ts.save(output, dict(settings=settings, reference=reference, methods=results))
    print(f"Published: {output}", flush=True)


def table_row(name, methods):
    row = {"input": name}
    for method in METHODS:
        result = methods[method]
        for field in ("status", "seconds", "error"):
            row[f"{method}_{field}"] = result[field]
        if method != "rebound":
            ratio = None
            if result["status"] == methods["rebound"]["status"] == "ok":
                ratio = methods["rebound"]["seconds"] / result["seconds"]
            row[f"rebound_over_{method}"] = ratio
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("run")
    worker.add_argument("input", choices=INPUTS)
    worker.add_argument("--archive", type=Path, help="fingerprinted timestep-results directory")
    for cmd in (worker, commands.add_parser("summary")):
        cmd.add_argument("--data", type=Path, default=ROOT / "results/rebound-matched")
    args = parser.parse_args()
    if args.command == "summary":
        writer = None
        for name in INPUTS:
            path = args.data / name / "summary.json"
            if path.is_file():
                row = table_row(name, json.loads(path.read_text())["methods"])
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
        return
    if args.archive and not (args.archive / "input").is_dir():
        parser.error("--archive must contain an input/ directory")
    roots = ([args.archive.resolve()] if args.archive else
             sorted((ROOT / "results/timesteps").glob("*")))
    folder = args.data.resolve() / args.input
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(folder, args.input, roots)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"REBOUND comparison failed: {error}")
