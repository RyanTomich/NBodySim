"""Run one timestep selection or strong-scaling experiment on a saved input."""
import argparse
from array import array
import csv
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import evaluate as ev
from common import ROOT, read_state, validate_bodies, write_csv

CATALOG = ROOT / "gen-scenario/inputs"
PILOT = ("pbbs_plummer/n4096", "pbbs_cube/n4096")
FAMILIES = (*ev.DISTRIBUTIONS, "galaxy_merger", "spiral_merger", "synthetic_uniform",
            "synthetic_clusters", "synthetic_core_halo", "synthetic_disk", "synthetic_filament",
            "synthetic_close_pairs", "synthetic_unequal_masses")
DRIVER = ROOT / "build/timestep_bench"
FORCE = ROOT / "build/nbody_force"
POLICIES = ("fixed", "dynamic")


@dataclass(frozen=True)
class Design:
    fixed: tuple = (1 / 128, 1 / 256, 1 / 512)
    dynamic: tuple = (0.01, 0.02, 0.04)
    ref_start: int = 1024
    ref_limit: int = 16384
    budget: float = 0.001
    samples: int = 5
    threads: int = 8
    teams: tuple = (1, 4, 8, 16)


def body_count(name):
    return int(name.split("/n")[1].split("_")[0])


def catalog():
    names = [str(p.relative_to(CATALOG).with_suffix("")) for family in FAMILIES
             for p in (CATALOG / family).glob("n*.txt") if re.fullmatch(r"n\d+(_seed\d+)?", p.stem)]
    return sorted((s for s in names if 1024 <= body_count(s) <= 100000),
                  key=lambda s: (FAMILIES.index(s.split("/")[0]), body_count(s), s))


def fingerprint(design):
    digest = hashlib.sha256(json.dumps(asdict(design), sort_keys=True).encode())
    paths = [Path(__file__), ROOT / "bench/evaluate.py", ROOT / "bench/common.py",
             ROOT / "bench/timesteps.sbatch", DRIVER, FORCE,
             DRIVER.with_suffix(".build.txt"), FORCE.with_suffix(".build.txt")]
    for path in paths + [CATALOG / (name + ".txt") for name in catalog()]:
        digest.update(str(path.resolve().relative_to(ROOT)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def geometry(bodies):
    mass = sum(b[0] for b in bodies)
    center = [sum(b[0] * b[k] for b in bodies) / mass for k in (1, 2, 3)]
    ordered = sorted((math.dist(b[1:4], center), i) for i, b in enumerate(bodies))
    enclosed = 0.0
    for radius, i in ordered:
        enclosed += bodies[i][0]
        if enclosed >= mass / 2:
            break
    if radius <= 0:
        raise ValueError("Undefined normalization: zero half-mass radius")
    return radius, [i for _, i in ordered[:math.ceil(len(bodies) / 10)]]


def endpoint_errors(actual, reference, radius, core):
    if len(actual) != len(reference) or not actual:
        raise ValueError("Endpoint body counts disagree")
    errors = [math.dist(a[:3], b[:3]) / radius for a, b in zip(actual, reference)]
    rms = math.sqrt(statistics.mean(x * x for x in errors))
    core_rms = math.sqrt(statistics.mean(errors[i]**2 for i in core))
    return dict(error=rms, p99=ev.percentile(sorted(errors), 0.99), core_rms=core_rms)


def trajectory(source, folder, n, solver, policy, step, theta, threads):
    # Short relative output path also fits the study's fixed-size output filename.
    args = [DRIVER, source.resolve(), ".", solver, policy, str(step), str(theta or 0)]
    subprocess.run(args, cwd=folder, env=ev.thread_env(threads), check=True,
                   stdout=subprocess.DEVNULL)
    with (folder / "trajectory.csv").open() as f:
        initial, final = csv.DictReader(f)
    if float(initial["t"]) != 0 or float(final["t"]) != 1:
        raise ValueError("Incomplete integration interval")
    counts = {k: int(final[k]) for k in ("events", "updates", "rebuilds")}
    if policy == "fixed" and counts["updates"] != n * round(1 / step):
        raise ValueError("Incorrect fixed-step update count")
    seconds = float(final["wall"])
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid integration time")
    with (folder / "trajectory.snap").open("rb") as f:
        if struct.unpack("=i", f.read(4))[0] != n or struct.unpack("=d", f.read(8))[0] != 0:
            raise ValueError("Invalid initial snapshot")
        f.seek(9 * n * 8, 1)
        if struct.unpack("=d", f.read(8))[0] != 1:
            raise ValueError("Missing final snapshot")
        values = array("d")
        values.fromfile(f, 6 * n)
        if len(f.read()) != 3 * n * 8 or not all(map(math.isfinite, values)):
            raise ValueError("Invalid final snapshot")
    rows = [(*values[3 * i:3 * i + 3], *values[3 * n + 3 * i:3 * n + 3 * i + 3]) for i in range(n)]
    return rows, dict(seconds=seconds, **counts)


def reference(folder, source, bodies, shape, design):
    previous = None
    steps = design.ref_start
    history = []
    while steps <= design.ref_limit:
        state = folder / f"ref-{steps}.txt"
        if not state.exists():
            print(f"Direct reference: {steps} steps", flush=True)
            with TemporaryDirectory(dir=folder) as tmp:
                rows, _ = trajectory(source, Path(tmp), len(bodies), "direct", "fixed",
                                     1 / steps, None, design.threads)
                staged = Path(tmp) / "final.txt"
                with staged.open("w") as out:
                    print(len(rows), file=out)
                    for body, row in zip(bodies, rows):
                        print(body[0], *row, 0, 0, 0, file=out)
                staged.replace(state)
        rows = [b[1:7] for b in read_state(state)]
        delta = None if previous is None else endpoint_errors(rows, previous, *shape)["error"]
        history.append(dict(steps=steps, difference=delta))
        if delta is not None and delta <= design.budget / 10:
            return state, rows, history
        previous = rows
        steps *= 2
    return None, None, history


def calibrate(folder, source, final, n, threads):
    cache = folder / "calibration.json"
    if cache.exists():
        return json.loads(cache.read_text())
    design = ev.Design()
    with TemporaryDirectory(dir=folder) as tmp:
        output = Path(tmp) / "force.csv"

        def vectors(state, setting):
            subprocess.run([FORCE, state, output, setting.solver, str(setting.theta or 0), "0.002"],
                           env=ev.thread_env(threads), stdout=subprocess.DEVNULL, check=True)
            return ev.read_vectors(output, n)

        states = (source, final)
        exact = [vectors(state, ev.DIRECT) for state in states]
        errors = {}
        details = []

        def measure(setting):
            p90 = [ev.force_errors(vectors(state, setting), truth)[0]
                   for state, truth in zip(states, exact)]
            errors[setting] = None if None in p90 else max(p90)
            details.append(dict(solver=setting.solver, theta=setting.theta, p90=p90))

        measure(ev.FMM)
        for angle in design.angles:
            measure(ev.Setting("barnes-hut", angle))
        anchor = errors[ev.FMM]
        if anchor is not None:
            for _ in range(design.refinements):
                candidate = ev.midpoint(errors, anchor)
                if candidate is None or candidate in errors:
                    break
                measure(candidate)
        matches = [s for s, e in errors.items() if s.solver == "barnes-hut" and e is not None
                   and (ev.within_band(e, anchor) or e == anchor == 0)]
        theta = min(matches, key=lambda s: (abs(errors[s] - anchor), s.theta)).theta if matches else None
        result = dict(theta=theta, snapshots=details)
        save(cache, result)
        return result


def measure_grid(folder, source, n, truth, shape, settings, teams, design, host):
    rows = []
    samples = []
    if not settings:
        return rows
    for team in teams:
        for rep in range(design.samples + 1):
            offset = rep % len(settings)
            for solver, policy, step, theta in settings[offset:] + settings[:offset]:
                directory = folder / "samples" / f"t{team}" / f"{solver}-{policy}-{step}"
                directory.mkdir(parents=True, exist_ok=True)
                record = directory / f"{rep}.json"
                if not record.exists():
                    print(f"t{team} {solver} {policy} {step:g} round {rep}", flush=True)
                    with TemporaryDirectory(dir=directory) as tmp:
                        xy, stats = trajectory(source, Path(tmp), n, solver, policy, step, theta, team)
                    save(record, dict(solver=solver, policy=policy, step=step, theta=theta,
                                      threads=team, round=rep, host=host,
                                      job=os.getenv("SLURM_JOB_ID"), **stats,
                                      **endpoint_errors(xy, truth, *shape)))
                if rep:
                    samples.append(json.loads(record.read_text()))
        for solver, policy, step, theta in settings:
            group = [s for s in samples if (s["threads"], s["solver"], s["policy"], s["step"])
                     == (team, solver, policy, step)]
            times = sorted(s["seconds"] for s in group)
            if min(times) <= 0:
                raise ValueError("Integration time below study timer resolution")
            error = max(s["error"] for s in group)
            rows.append(dict(solver=solver, policy=policy, step=step, theta=theta, threads=team,
                             seconds=statistics.median(times), q1=ev.percentile(times, .25),
                             q3=ev.percentile(times, .75), error=error, passes=error <= design.budget,
                             core_rms=max(s["core_rms"] for s in group), p99=max(s["p99"] for s in group),
                             updates=statistics.median(s["updates"] for s in group)))
    write_csv(folder / "samples.csv", list(samples[0]), samples)
    return rows


def winners(rows, reason, design):
    selected = []
    for solver in ev.SOLVERS:
        for policy in POLICIES:
            group = [r for r in rows if r["solver"] == solver and r["policy"] == policy and r["passes"]]
            if group:
                row = min(group, key=lambda r: (r["seconds"], r["error"], r["step"]))
                selected.append(dict(row, status="qualified", coarsest=row["step"] == max(getattr(design, policy))))
            else:
                selected.append(dict(solver=solver, policy=policy, status=reason.get(solver, "no passing setting")))
    for solver in ev.SOLVERS:
        fixed, dynamic = [r for r in selected if r["solver"] == solver]
        if fixed["status"] == dynamic["status"] == "qualified":
            dynamic["fixed_over_dynamic"] = fixed["seconds"] / dynamic["seconds"]
    return selected


def run_input(root, name, phase, design, host):
    source = CATALOG / (name + ".txt")
    base = root / "input" / name
    folder = root / phase / name
    folder.mkdir(parents=True, exist_ok=True)
    teams = (design.threads,) if phase == "input" else design.teams
    if host["available_physical_cores"] < max(teams):
        raise ValueError(f"{phase} requires {max(teams)} physical cores")
    bodies = read_state(source)
    if len(bodies) != body_count(name):
        raise ValueError(f"Body count mismatch for {name}")
    shape = geometry(bodies)
    settings = dict(input=name, phase=phase, experiment_id=root.name, design=asdict(design),
                    host=host, half_mass_radius=shape[0], input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    build={p.name: p.with_suffix(".build.txt").read_text() for p in (DRIVER, FORCE)},
                    placement={key: os.getenv(key) for key in ("SLURM_JOB_ID", "SLURM_CPUS_PER_TASK",
                                                               "SLURM_CPU_BIND", "OMP_PLACES", "OMP_PROC_BIND")},
                    revision=ev.command_text(["git", "rev-parse", "HEAD"]), eps=.002, horizon=1, recenter=False)
    save(folder / "settings.json", settings)
    if phase == "input":
        final, truth, history = reference(base, source, bodies, shape, design)
        reason = {}
        grid = []
        if final is None:
            reason = dict.fromkeys(ev.SOLVERS, "unconverged reference")
        else:
            match = calibrate(base, source, final, len(bodies), design.threads)
            for solver, theta in (("direct", None), ("barnes-hut", match["theta"]), ("fmm", ev.FMM.theta)):
                if solver == "barnes-hut" and theta is None:
                    reason[solver] = "unmatched force accuracy"
                    continue
                grid.extend((solver, policy, step, theta) for policy in POLICIES for step in getattr(design, policy))
        rows = measure_grid(folder, source, len(bodies), truth, shape, grid, teams, design, host["host"])
        result = dict(reference=final.name if final else None, refinement=history,
                      selected=winners(rows, reason, design), measurements=rows)
    else:
        prerequisite = json.loads((base / "summary.json").read_text())
        if (prerequisite["experiment_id"], prerequisite["input"], prerequisite["phase"]) != (root.name, name, "input"):
            raise ValueError("Scaling prerequisite belongs to a different experiment or input")
        selected = prerequisite["selected"]
        grid = [(r["solver"], r["policy"], r["step"], r["theta"]) for r in selected if r["status"] == "qualified"]
        truth = [b[1:7] for b in read_state(base / prerequisite["reference"])] if grid else []
        # Keep each scaling curve on one node, including after a Slurm requeue.
        node = folder / host["host"]
        node.mkdir(exist_ok=True)
        rows = measure_grid(node, source, len(bodies), truth, shape, grid, teams, design, host["host"])
        one_core = {(r["solver"], r["policy"]): r["seconds"] for r in rows if r["threads"] == 1}
        for row in rows:
            row["speedup"] = one_core[row["solver"], row["policy"]] / row["seconds"]
        result = dict(reference=prerequisite["reference"], selected=selected, measurements=rows)
    return dict(input=name, phase=phase, experiment_id=root.name, budget=design.budget, **result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("input", "scaling"))
    parser.add_argument("name", choices=catalog())
    parser.add_argument("--root", required=True, type=Path, help="fingerprinted result directory")
    args = parser.parse_args(argv)
    design = Design()
    root = args.root.resolve()
    if args.phase == "scaling" and body_count(args.name) not in ev.PARALLEL_SIZES:
        parser.error("Scaling sizes are 4096, 10000, and 100000")
    if fingerprint(design) != root.name:
        parser.error("Build or experiment inputs changed since submission")
    folder = root / args.phase / args.name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (folder / "summary.json").exists():
            print(f"Already complete: {folder}")
            return
        result = run_input(root, args.name, args.phase, design, ev.host_info())
        if fingerprint(design) != root.name:
            raise ValueError("Build or inputs changed during measurement; resubmit the current build")
        save(folder / "summary.json", result)
        print(f"Published: {folder}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Timestep benchmark failed: {error}")
