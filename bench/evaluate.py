#!/usr/bin/env python3
"""Run a self-contained evaluation experiment on one saved PBBS input."""

import argparse
import csv
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import statistics
import subprocess
import sys

from common import (ROOT, archive_input, distribution_errors, read_state, validate_bodies,
                 write_csv, write_json)


FAMILIES = ("pbbs_cube", "pbbs_plummer")
DISTRIBUTIONS = ("pbbs_cube", "pbbs_ball", "pbbs_shell", "pbbs_plummer", "pbbs_kuzmin")
SIZES = {"comparison": (1024, 4096, 10000, 50000, 100000), "force": (10000,), "distribution": (10000,)}
PARALLEL_SIZES = (4096, 10000, 100000)
DEFAULT_DATA = ROOT / "results/evaluation"
BUDGETS = {"1%": 0.01, "0.1%": 0.001}
SOLVERS = ("direct", "barnes-hut", "fmm")


@dataclass(frozen=True)
class Design:
    dt: float = 0.001
    eps: float = 0.002
    steps: int = 64
    pilot_threads: int = 8
    thread_counts: tuple = (1, 4, 8, 16)
    angles: tuple = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8)
    refinements: int = 4
    pilot: tuple = (1, 3)  # (discarded warmups, measured repetitions)
    force: tuple = (1, 3)
    scaling: tuple = (1, 5)
    distribution: tuple = (1, 3)


@dataclass(frozen=True)
class Setting:
    solver: str
    theta: float = None

    @property
    def label(self):
        return self.solver if self.theta is None else f"{self.solver}-{self.theta:g}"


DIRECT = Setting("direct")
FMM = Setting("fmm", 0.5)


def inputs(experiment):
    families = FAMILIES if experiment == "force" else DISTRIBUTIONS
    return [f"{family}/n{n}" for family in families for n in SIZES[experiment]]


def evaluation_id(design):
    """Identify the executable workload independently of Slurm and the results path."""
    paths = {"bench/evaluate.py", "bench/common.py", "bench/evaluate.sbatch"}
    for binary in ("distribution_bench", "nbody_force"):
        paths.update((f"build/{binary}", f"build/{binary}.build.txt"))
    for experiment in SIZES:
        paths.update(f"gen-scenario/inputs/{name}.txt" for name in inputs(experiment))
    digests = {}
    for path in sorted(paths):
        digest = hashlib.sha256()
        with (ROOT / path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digests[path] = digest.hexdigest()
    identity = json.dumps([asdict(design), digests], sort_keys=True).encode()
    return hashlib.sha256(identity).hexdigest()


def completed(folder, fingerprint, experiment, name):
    if not (folder / "summary.csv").is_file():
        return False
    settings = json.loads((folder / "settings.json").read_text())
    if (settings.get("evaluation_id"), settings.get("experiment"), settings.get("input")) != (
            fingerprint, experiment, name):
        raise ValueError(f"Published result identity mismatch in {folder}")
    return True


def teams_for(experiment, name, design):
    bodies = int(name.split("/n")[1])
    if experiment == "comparison" and bodies in PARALLEL_SIZES:
        return tuple(sorted(design.thread_counts, key=lambda team: team != design.pilot_threads))
    return (design.pilot_threads,)


def percentile(sorted_values, q):
    if not sorted_values:
        return None
    index = (len(sorted_values) - 1) * q
    lo = math.floor(index)
    return sorted_values[lo] + (index - lo) * (sorted_values[math.ceil(index)] - sorted_values[lo])


def force_errors(actual, direct):
    if len(actual) != len(direct):
        raise ValueError("Acceleration vector counts differ")
    relative, absolute = [], []
    for i, (a, b) in enumerate(zip(actual, direct)):
        delta = math.dist(a, b)
        norm = math.hypot(*b)
        if norm:
            error = delta / norm
            if not math.isfinite(error) or not math.isfinite(norm):
                raise ValueError("Nonfinite relative force error")
            relative.append(error)
        else:
            if not math.isfinite(delta):
                raise ValueError("Nonfinite absolute force error")
            absolute.append({"body_index": i, "absolute_error": delta})
    relative.sort()
    return percentile(relative, 0.90), percentile(relative, 0.99), absolute


def within_band(error, anchor):
    return (anchor is not None and anchor > 0 and error is not None
            and 0.9 * anchor <= error <= 1.1 * anchor)


def eligible(setting, error, purpose, anchor):
    if purpose == "FMM-matched":
        return setting.solver == "barnes-hut" and within_band(error, anchor)
    return setting == DIRECT or (error is not None and error <= BUDGETS[purpose])


def select(errors, costs, budgets=BUDGETS):
    """Freeze each budget winner and the measured BH partner for the FMM anchor."""
    choices = {}
    for purpose, solvers in [(key, SOLVERS) for key in budgets] + [("FMM-matched", ("barnes-hut",))]:
        for solver in solvers:
            candidates = [s for s in costs if s.solver == solver
                          and eligible(s, errors[s], purpose, errors[FMM])]
            choices[purpose, solver] = min(candidates, key=lambda s: (costs[s], s.label), default=None)
    return choices


def midpoint(errors, target):
    points = sorted((s.theta, e) for s, e in errors.items()
                    if s.solver == "barnes-hut" and e is not None)
    if target is None or target <= 0 or any(e == target for _, e in points):
        return None
    brackets = [(b - a, a, b) for (a, x), (b, y) in zip(points, points[1:])
                if min(x, y) < target < max(x, y)]
    if brackets:
        _, a, b = min(brackets)
        return Setting("barnes-hut", (a + b) / 2)
    return None


def command_text(command):
    return subprocess.check_output(command, cwd=ROOT, text=True, stderr=subprocess.STDOUT).strip()


def host_info():
    if sys.platform == "darwin":
        physical = int(command_text(["sysctl", "-n", "hw.physicalcpu"]))
        details = command_text(["sysctl", "hw.model", "machdep.cpu.brand_string", "hw.memsize",
                                "hw.physicalcpu", "hw.logicalcpu"])
        levels = int(command_text(["sysctl", "-in", "hw.nperflevels"]) or 0)
        for i in range(levels):
            details += "\n" + command_text(["sysctl", f"hw.perflevel{i}.name",
                                            f"hw.perflevel{i}.physicalcpu"])
    else:
        cores = set()
        for cpu in os.sched_getaffinity(0):
            topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
            cores.add(tuple((topology / key).read_text().strip()
                            for key in ("physical_package_id", "core_id")))
        physical = len(cores)
        details = command_text(["lscpu"]) + "\n" + Path("/proc/meminfo").read_text().splitlines()[0]
    logical = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    print(f"Worker placement: physical_cores={physical} logical_cpus={logical}", flush=True)
    available = min(physical, int(os.environ.get("SLURM_CPUS_PER_TASK", physical)))
    return {"host": platform.node(), "cpu_and_memory": details, "available_physical_cores": available}


def thread_env(threads):
    return {**os.environ, "OMP_NUM_THREADS": str(threads), "OMP_THREAD_LIMIT": str(threads),
            "OMP_DYNAMIC": "FALSE", "OMP_MAX_ACTIVE_LEVELS": "1", "LC_ALL": "C"}


def read_vectors(path, n):
    with path.open(newline="") as stream:
        rows = [tuple(map(float, row)) for row in csv.reader(stream)]
    if len(rows) != n or any(len(row) != 3 or not all(map(math.isfinite, row)) for row in rows):
        raise ValueError(f"Invalid acceleration file {path}")
    return rows


KEY = ("experiment", "input", "family", "bodies", "phase", "workload", "snapshot",
       "threads", "solver", "theta")
SUMMARY = KEY + ("record", "purpose", "status", "samples", "mean_ms", "sd_ms", "unit",
                 "qualified_budgets", "within_fmm_band", "p90", "p99", "initial_p90", "final_p90", "worst_p90", "worst_p99",
                 "snapshot_state", "reference", "output", "rebuilds", "strong_speedup", "partner",
                 "partner_p90", "partner_p99", "bh_over_fmm", "direct_over_solver",
                 "measurement_host", "timing_warning")


def timing_ratio(row, numerator, denominator, field):
    if numerator.get("measurement_host") != denominator.get("measurement_host"):
        row["timing_warning"] = "cross-host timing; ratio omitted"
        print(f"Warning: {field}: {row['timing_warning']}", flush=True)
    else:
        row[field] = numerator["mean_ms"] / denominator["mean_ms"]


class Slice:
    def __init__(self, experiment, name, source, folder, design, budgets):
        self.experiment = experiment
        self.budgets = budgets
        self.folder = folder
        self.design = design
        self.initial = folder / "raw/input.txt"
        self.initial.parent.mkdir(exist_ok=True)
        archive_input(source, self.initial)
        self.bodies = read_state(self.initial)
        self.key = dict(experiment=experiment, input=name, family=name.split("/")[0],
                        bodies=len(self.bodies))
        if name.split("/")[1] != f"n{len(self.bodies)}":
            raise ValueError(f"Body count disagrees with input name {name}")
        self.rows = []
        self.ks = []
        self.samples = []
        self.host = {"host": platform.node()}

    def path(self, path):
        return str(path.relative_to(self.folder))

    def measure(self, phase, workload, snapshot, threads, setting, repetitions, state=None):
        folder = self.folder / "raw" / phase / f"t{threads}" / workload / setting.label
        if snapshot:
            folder /= snapshot
        folder.mkdir(parents=True, exist_ok=True)
        key = dict(self.key, phase=phase, workload=workload, snapshot=snapshot,
                   threads=threads, **asdict(setting))
        checkpoint = folder / "complete.json"
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            row, times = saved["row"], saved["times"]
            if (any(row[k] != v for k, v in key.items())
                    or saved["repetitions"] != list(repetitions)
                    or len(times) != repetitions[1]
                    or any(not math.isfinite(t) or t <= 0 for t in times)
                    or hashlib.sha256((self.folder / row["output"]).read_bytes()).hexdigest()
                    != saved["output_sha256"]):
                raise ValueError(f"Invalid completed measurement: {checkpoint}")
            print(f"Reusing: {folder.relative_to(self.folder)}", flush=True)
        else:
            print(f"Measuring: {folder.relative_to(self.folder)}", flush=True)
            row, times = self.measure_group(folder, key, setting, repetitions, state)
            row["measurement_host"] = self.host["host"]
            temporary = checkpoint.with_suffix(".json.tmp")
            write_json(temporary, dict(row=row, times=times, repetitions=repetitions, host=self.host,
                       output_sha256=hashlib.sha256((self.folder / row["output"]).read_bytes()).hexdigest()))
            temporary.replace(checkpoint)
        self.samples.extend(dict(key, sample=i, seconds=t) for i, t in enumerate(times, 1))
        temporary = self.folder / "samples.csv.tmp"
        write_csv(temporary, KEY + ("sample", "seconds"), self.samples)
        temporary.replace(self.folder / "samples.csv")
        self.rows.append(row)
        return row

    def measure_group(self, folder, key, setting, repetitions, state):
        """Run one unchanged driver call; only complete groups are recoverable."""
        warmups, count = repetitions
        d = self.design
        workload, threads = key["workload"], key["threads"]
        with (folder / "stdout.log").open("w") as log, (folder / "stderr.log").open("w") as err:
            def run(command):
                result = subprocess.run(command, cwd=ROOT, env=thread_env(threads), text=True,
                                        stdout=subprocess.PIPE, stderr=err)
                log.write(result.stdout)
                if result.returncode:
                    raise ValueError(f"{command[0]} exited {result.returncode}, see {folder}/stderr.log")
                return result.stdout

            if workload == "force":
                output = folder / "acceleration.csv"
                command = [ROOT / "build/nbody_force", state, output, setting.solver,
                           str(setting.theta or 0), str(d.eps)]
                times = []
                for sample in range(-warmups, count):
                    seconds = float(run(command))
                    if sample >= 0:
                        times.append(seconds)
            else:
                output = folder / "final.txt"
                solver = "n2" if setting == DIRECT else setting.solver
                command = [ROOT / "build/distribution_bench", self.initial, str(d.dt), str(d.steps),
                           str(count), str(warmups), "timing", output, solver, str(d.eps)]
                if solver == "barnes-hut":
                    command.append(str(setting.theta))
                records = list(csv.DictReader(run(command).splitlines()))
                if [int(row["sample"]) for row in records] != list(range(1, count + 1)):
                    raise ValueError(f"Incorrect trajectory samples in {folder}")
                times = [float(row["seconds"]) for row in records]
        if len(times) != count or any(not math.isfinite(t) or t <= 0 for t in times):
            raise ValueError(f"Invalid timing in {folder}")
        scaled = [1000 * t / (d.steps if workload == "trajectory" else 1) for t in times]
        row = dict(key, record="measurement", output=self.path(output), samples=count,
                   mean_ms=statistics.mean(scaled), sd_ms=statistics.stdev(scaled) if count > 1 else None,
                   unit="ms/step" if workload == "trajectory" else "ms/evaluation")
        if workload == "trajectory":
            rebuild = re.search(r"\brebuilds=(\d+)\b", (folder / "stderr.log").read_text())
            if not rebuild:
                raise ValueError(f"Missing rebuild count in {folder}")
            row["rebuilds"] = int(rebuild[1])
            validate_bodies(read_state(output), self.bodies)
        else:
            read_vectors(output, len(self.bodies))
        return row, times

    def compare_trajectory(self, row, direct):
        row["reference"] = direct["output"]
        metrics = distribution_errors(read_state(self.folder / row["output"]),
                                      read_state(self.folder / direct["output"]))
        for metric in metrics:
            self.ks.append({**{k: row[k] for k in KEY}, "actual": row["output"],
                            "reference": row["reference"], **metric})

    def snapshots(self, phase, threads, settings, direct_final, repetitions):
        """Measure both snapshots, keeping exactly one direct force reference for each."""
        states = {"initial": self.initial, "final": self.folder / direct_final["output"]}
        references = {}
        results = {}

        def evaluate(setting):
            rows = {}
            for snapshot, state in states.items():
                row = self.measure(phase, "force", snapshot, threads, setting, repetitions, state)
                vectors = read_vectors(self.folder / row["output"], len(self.bodies))
                if setting == DIRECT:
                    references[snapshot] = (row["output"], vectors)
                row["snapshot_state"] = self.path(state)
                row["reference"], direct = references[snapshot]
                row["p90"], row["p99"], absolute = force_errors(vectors, direct)
                if absolute:
                    write_csv((self.folder / row["output"]).with_name("zero-direct.csv"),
                              ("body_index", "absolute_error"), absolute)
                rows[snapshot] = row
            stats = {}
            for metric in ("p90", "p99"):
                values = [r[metric] for r in rows.values()]
                stats["worst_" + metric] = None if None in values else max(values)
            stats.update(initial_p90=rows["initial"]["p90"], final_p90=rows["final"]["p90"])
            for row in rows.values():
                row.update(stats)
            results[setting] = rows["initial"]

        for setting in settings:  # Direct must be evaluated first.
            evaluate(setting)
        if phase == "pilot":
            targets = [results[FMM]["worst_p90"]]
            if self.experiment != "comparison":
                targets = [*self.budgets.values(), *targets]
            for target in targets:
                for _ in range(self.design.refinements):
                    candidate = midpoint(error_map(results), target)
                    if candidate is None or candidate in results:
                        break
                    evaluate(candidate)
        anchor = results.get(FMM, {}).get("worst_p90")
        for row in self.rows:
            if (row["phase"], row["threads"], row["workload"]) == (phase, threads, "force"):
                setting = Setting(row["solver"], row["theta"])
                error = row["worst_p90"]
                row["qualified_budgets"] = "|".join(p for p in self.budgets if eligible(setting, error, p, anchor))
                if setting.solver == "barnes-hut" and anchor is not None and anchor > 0:
                    row["within_fmm_band"] = within_band(error, anchor)
        return results

    def selections(self, choices, forces, measured, threads):
        errors = error_map(forces)
        for (purpose, solver), setting in choices.items():
            matched = purpose == "FMM-matched"
            base = dict(self.key, phase="publication", threads=threads, solver=solver,
                        workload="force" if self.experiment == "force" else "trajectory")
            row = dict(measured[setting]) if setting is not None else base
            row.update(record="selection", purpose=purpose)
            if setting is None:
                if self.experiment != "comparison" and threads != self.design.pilot_threads:
                    row["status"] = "unmeasured"
                else:
                    row["status"] = "no measured match" if matched else "exceeds tolerance"
            elif not eligible(setting, errors[setting], purpose, errors.get(FMM)):
                row["status"] = "outside matching band" if matched else "exceeds tolerance"
            else:
                row["status"] = "qualified"
            if matched:
                row["partner"] = FMM.label
                if FMM in forces:
                    row.update(partner_p90=errors[FMM], partner_p99=forces[FMM]["worst_p99"])
                if row["status"] == "qualified":
                    timing_ratio(row, measured[setting], measured[FMM], "bh_over_fmm")
            elif self.experiment == "distribution" and row["status"] == "qualified":
                timing_ratio(row, measured[DIRECT], row, "direct_over_solver")
            self.rows.append(row)


def error_map(rows):
    return {s: row["worst_p90"] for s, row in rows.items()}


def run_experiment(job, teams):
    d = job.design
    pilot_team = d.pilot_threads
    direct = job.measure("pilot", "trajectory", "", pilot_team, DIRECT, d.pilot)
    settings = [DIRECT, FMM] + [Setting("barnes-hut", angle) for angle in d.angles]
    pilot = job.snapshots("pilot", pilot_team, settings, direct, (0, 1))
    if job.experiment == "force":
        run_force(job, pilot, direct)
    elif job.experiment == "distribution":
        run_trajectories(job, pilot, direct, teams, d.distribution)
    else:
        run_trajectories(job, pilot, direct, teams, d.scaling)


def run_force(job, pilot, direct):
    d = job.design
    errors = error_map(pilot)
    finalists = {DIRECT, FMM}
    by_target = {}
    for target in (*job.budgets, "FMM-matched"):
        ranked = sorted((s for s in pilot if s.solver == "barnes-hut"
                         and eligible(s, errors[s], target, errors[FMM])),
                        key=lambda s: (pilot[s]["mean_ms"], s.label))
        candidates = [s for s in ranked[:2]
                      if pilot[s]["mean_ms"] <= 1.10 * pilot[ranked[0]]["mean_ms"]]
        by_target[target] = candidates
        finalists.update(candidates)

    fresh = job.snapshots("publication", d.pilot_threads, [s for s in pilot if s in finalists],
                          direct, d.force)
    errors = error_map(fresh)
    costs = {s: row["mean_ms"] for s, row in fresh.items()}
    choices = select(errors, {s: costs[s] for s in (DIRECT, FMM)}, job.budgets)
    for target, candidates in by_target.items():
        qualifying = (s for s in candidates if eligible(s, errors[s], target, errors[FMM]))
        choices[target, "barnes-hut"] = min(qualifying, key=lambda s: (costs[s], s.label), default=None)
    job.selections(choices, fresh, fresh, d.pilot_threads)


def run_trajectories(job, pilot, direct, teams, repetitions):
    d = job.design
    errors = error_map(pilot)
    comparison = job.experiment == "comparison"
    budgets = () if comparison else job.budgets
    candidates = {s for s, error in errors.items()
                  if any(eligible(s, error, p, errors[FMM]) for p in (*budgets, "FMM-matched"))}
    if not comparison and any(eligible(s, errors[s], "FMM-matched", errors[FMM]) for s in candidates):
        candidates.add(FMM)
    trajectories = {DIRECT: direct}
    for setting in pilot:
        if setting in candidates and setting != DIRECT:
            row = job.measure("pilot", "trajectory", "", d.pilot_threads, setting, d.pilot)
            job.compare_trajectory(row, direct)
            trajectories[setting] = row
    for s, row in trajectories.items():
        copy_errors(row, pilot[s])
    choices = select(errors, {s: row["mean_ms"] for s, row in trajectories.items()}, budgets)
    selected = {s for s in choices.values() if s is not None}
    if comparison:
        selected.update((DIRECT, FMM))
        match = choices["FMM-matched", "barnes-hut"]
        temporary = job.folder / "calibration.json.tmp"
        write_json(temporary, dict(job.key, threads=d.pilot_threads, anchor=FMM.label,
                                   status="qualified" if match else "no measured match",
                                   selected_bh_theta=match.theta if match else None,
                                   measurements=job.rows))
        temporary.replace(job.folder / "calibration.json")
    elif choices["FMM-matched", "barnes-hut"]:
        selected.add(FMM)
    frozen = [s for s in pilot if s in selected]
    measured_by_team = {}
    for threads in teams:
        measured = {}
        measured_by_team[threads] = measured
        for setting in frozen:
            row = job.measure("publication", "trajectory", "", threads, setting, repetitions)
            measured[setting] = row
            if setting != DIRECT:
                job.compare_trajectory(row, measured[DIRECT])

    baseline = measured_by_team.get(1)
    for threads, measured in measured_by_team.items():
        forces = pilot if comparison else job.snapshots("verification", threads, frozen, measured[DIRECT], (0, 1))
        for s, row in measured.items():
            copy_errors(row, forces[s])
            if comparison and baseline:
                timing_ratio(row, baseline[s], row, "strong_speedup")
        job.selections(choices, forces, measured, threads)


def copy_errors(trajectory, force):
    for field in ("initial_p90", "final_p90", "worst_p90", "worst_p99",
                  "qualified_budgets", "within_fmm_band"):
        trajectory[field] = force.get(field)


def run_slice(experiment, name, root, source, design, host, command, *, folder=None, fingerprint=None,
              resume=False):
    available = host["available_physical_cores"]
    teams = teams_for(experiment, name, design)
    required = max(design.pilot_threads, *teams)
    if available < required:
        raise ValueError(f"{name} needs {required} physical cores, found {available}")
    build = {}
    for binary in ("distribution_bench", "nbody_force"):
        path = ROOT / "build" / binary
        info = path.with_suffix(".build.txt").read_text()
        if "OPENMP=1" not in info.splitlines() and max(teams) > 1:
            raise ValueError(f"Rebuild {binary} with OPENMP=1")
        build[binary] = {"compile": info, "libraries": command_text(
            ["otool", "-L", str(path)] if sys.platform == "darwin" else ["ldd", str(path)])}
    if folder is None:
        folder = root / experiment / name
    folder.mkdir(parents=True, exist_ok=resume)
    print(f"Results: {folder}", flush=True)
    budgets = {"1%": BUDGETS["1%"]} if experiment == "distribution" else BUDGETS
    settings = dict(experiment=experiment, input=name, source=str(source),
               command=command, evaluation_id=fingerprint, design=asdict(design), budgets=budgets, match_band=0.10,
               threads=teams, build=build, host=host, revision=command_text(["git", "rev-parse", "HEAD"]),
               working_tree=command_text(["git", "status", "--short"]), placement={
                   k: os.environ.get(k) for k in ("OMP_PLACES", "OMP_PROC_BIND", "SLURM_JOB_ID",
                                                  "SLURM_CPU_BIND", "SLURM_CPUS_PER_TASK")})
    saved_settings = folder / "settings.json"
    if saved_settings.exists():
        previous = json.loads(saved_settings.read_text())
        for field in ("experiment", "input", "evaluation_id", "design"):
            if json.dumps(previous[field], sort_keys=True) != json.dumps(settings[field], sort_keys=True):
                raise ValueError(f"Attempt {field} mismatch: {folder}")
    else:
        temporary = folder / "settings.json.tmp"
        write_json(temporary, settings)
        temporary.replace(saved_settings)
    job = Slice(experiment, name, source, folder, design, budgets)
    job.host = dict(host, host=host.get("host", platform.node()))
    write_csv(folder / "samples.csv", KEY + ("sample", "seconds"), [])
    run_experiment(job, teams)
    if job.ks:
        write_csv(folder / "raw/ks.csv", list(job.ks[0]), job.ks)
    temporary = folder / "summary.csv.tmp"
    write_csv(temporary, SUMMARY, job.rows)
    temporary.replace(folder / "summary.csv")
    return folder


def run_or_resume(experiment, name, root, design, fingerprint, command):
    destination = root / fingerprint / experiment / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock file. Removing it could let two workers lock different inodes.
    with destination.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Already running: {destination}")
            return
        if completed(destination, fingerprint, experiment, name):
            print(f"Already complete: {destination}")
            return
        if destination.exists():
            raise ValueError(f"Unexpected incomplete published directory: {destination}")
        attempt = destination.parent / ".attempts" / f"{destination.name}-resume"
        source = ROOT / "gen-scenario/inputs" / (name + ".txt")
        run_slice(experiment, name, root, source, design, host_info(), command,
                  folder=attempt, fingerprint=fingerprint, resume=True)
        # A rebuild or edit while this job ran also invalidates its measurements.
        if evaluation_id(design) != fingerprint:
            raise ValueError(f"Evaluation changed during the run. Attempt retained at {attempt}")
        attempt.rename(destination)
        print(f"Published: {destination}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("id", help="print the evaluation fingerprint for the current build and inputs")
    experiments = (*SIZES, "scaling")  # Former step-one command.
    listing = commands.add_parser("list")
    listing.add_argument("experiment", choices=experiments)
    listing.add_argument("--with-cpus", action="store_true", help="include the physical cores required per job")
    listing.add_argument("--for-submission", type=Path, metavar="EVALUATION_ROOT",
                         help="list unfinished inputs, CPU counts, and job names under a fingerprinted root")
    run = commands.add_parser("run")
    run.add_argument("experiment", choices=experiments)
    run.add_argument("input", help="saved input identifier, e.g. pbbs_cube/n10000")
    run.add_argument("--data", type=Path, default=DEFAULT_DATA, help="shared results root (default: results/evaluation)")
    run.add_argument("--expect-id", help="require the evaluation fingerprint used at submission")
    args = parser.parse_args(argv)
    design = Design()
    if args.action == "id":
        try:
            print(evaluation_id(design))
        except OSError as error:
            parser.exit(1, f"evaluation failed: {error}\n")
        return
    if args.experiment == "scaling":
        args.experiment = "comparison"
    names = inputs(args.experiment)
    if args.action == "list":
        root = args.for_submission.resolve() if args.for_submission else None
        for name in names:
            cores = max(teams_for(args.experiment, name, design))
            if root is not None:
                folder = root / args.experiment / name
                if completed(folder, root.name, args.experiment, name):
                    print(f"Already complete: {args.experiment} {name}", file=sys.stderr)
                    continue
                tag = hashlib.sha256(os.fsencode(folder)).hexdigest()[:24]
                print(name, cores, f"nbody-{args.experiment}-{name.replace('/', '-')}-{tag}", sep="\t")
            elif args.with_cpus:
                print(name, cores, sep="\t")
            else:
                print(name)
        return
    if args.input not in names:
        parser.error("unknown input for this experiment; use the list command")
    try:
        print(f"Worker started: host={platform.node()} job={os.environ.get('SLURM_JOB_ID')} input={args.input}", flush=True)
        root = args.data.resolve()
        fingerprint = evaluation_id(design)
        if args.expect_id is not None and fingerprint != args.expect_id:
            raise ValueError(f"Expected evaluation {args.expect_id}, found {fingerprint}. Resubmit this build.")
        command = shlex.join(["python3", "bench/evaluate.py", "run", args.experiment,
                              args.input, "--data", str(root), "--expect-id", fingerprint])
        run_or_resume(args.experiment, args.input, root, design, fingerprint, command)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
