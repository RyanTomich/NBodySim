#!/usr/bin/env python3
"""Generate all supported paper figures from saved benchmark data.

Usage: python3 figures/plot.py DATA [DATA ...] [--baseline RUN]
DATA may be a phase-summary.csv, comparison.csv, solver-sweep.csv, parallel-sweep.csv,
timing-summary.csv, an external-force summary.csv, a distribution-suite summary.tsv, its run
folder, or a parent containing ordinary timing runs. Outputs are fixed-name 600-dpi PNGs
saved beside this script; each run replaces the previous figure of that type.
Parallel sweeps also export the plotted data to parallel-sweep.csv.
Paired timing runs and solver sweeps also report final-state KS distances in CSV files.
Use --compare-states ACTUAL REFERENCE to select a single pair instead.
Use --cluster-state INPUT for an overview and zoom of a generated clustered input.
Requires Python 3.8+. Rendering figures also requires Matplotlib.
"""

import argparse
import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
from tempfile import TemporaryDirectory
import textwrap

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "bench"))
from run import (BARNES_HUT_SOLVERS, INTEGRATORS, distribution_errors, force_evaluations,
                 read_state, write_csv)

# Shared NeurIPS paper style: 5.5-inch text width and serif typography.
# Titles and experimental captions belong in the paper.
# https://media.neurips.cc/Conferences/NeurIPS2023/Styles/neurips_2023.pdf
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 10, "legend.fontsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.facecolor": "white",
}


# Colorblind-friendly palette; no boundaries artificially widen tiny segments.
GROUPS = (
    ("Force evaluation", ("force_seconds",), "#0072B2", "white"),
    ("Traversal + opening tests", ("traversal_seconds",), "#E69F00", "black"),
    ("Tree construction", ("construction_seconds",), "#CC79A7", "black"),
    ("Mass summaries", ("summaries_seconds",), "#009E73", "black"),
    ("Reuse verification", ("membership_seconds",), "#D55E00", "black"),
    ("Bounds + other overhead", ("bounds_seconds", "evaluation_other_seconds",
                                "simulation_other_seconds"), "#B8BEC7", "black"),
)


@dataclass
class PhaseShares:
    shares: dict  # (body count, actual threads) -> phase percentages.
    total_ms: dict  # Same keys; mean profiled whole-call milliseconds / step.


def read_shares(path):
    expected = {field for _, fields, _, _ in GROUPS for field in fields}
    instances, workloads = {}, {}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            count = int(row["bodies"])
            threads = int(row.get("threads") or 1)  # Historical serial data.
            field = row["field"]
            value = float(row["mean_ms_per_step"])
            if (count <= 0 or threads <= 0 or field not in expected
                    or not math.isfinite(value) or value < 0):
                raise ValueError("Invalid body count, threads, phase, or time in {}".format(path))
            if threads > 1 and row.get("phase_time_basis") != "serial_wall_and_mean_worker_elapsed":
                raise ValueError("Parallel phase times must be normalized by actual team size")
            workload = tuple(row.get(key) for key in ("instance", "steps", "dt", "theta"))
            if count in workloads and workloads[count] != workload:
                raise ValueError("Thread profiles use different workloads for N={}".format(count))
            workloads[count] = workload
            phases = instances.setdefault((count, threads), {})
            if field in phases:
                raise ValueError("Multiple instances or duplicate phases for N={}, threads={}".format(count, threads))
            phases[field] = value
    if not instances:
        raise ValueError("No phase data in {}".format(path))
    teams = {threads for _, threads in instances}
    counts = {count for count, _ in instances}
    if set(instances) != {(count, threads) for count in counts for threads in teams}:
        raise ValueError("Missing thread configuration for one or more body counts")
    shares, totals = {}, {}
    for key, phases in sorted(instances.items()):
        if set(phases) != expected:
            raise ValueError("Missing phase measurements for N={}, threads={}".format(*key))
        total = math.fsum(phases.values())
        if total <= 0:
            raise ValueError("Nonpositive total time for N={}, threads={}".format(*key))
        totals[key] = total
        shares[key] = [100 * math.fsum(phases[field] for field in fields) / total
                       for _, fields, _, _ in GROUPS]
        if not math.isclose(math.fsum(shares[key]), 100, abs_tol=1e-8):
            raise ValueError("Phase shares do not sum to 100%")
    return PhaseShares(shares, totals)


SERIES = (("n2", 1), ("rushil", 1), ("rushil", 4), ("src", 1), ("src", 4))


def load_comparison(directory):
    status = json.loads((directory / "status.json").read_text())
    if status.get("status") != "ok" or status.get("settings", {}).get("suite") != "current":
        raise ValueError("Expected a completed, successful current-suite run")
    settings = status["settings"]
    expected = {(count, name, threads) for count in settings["bodies"] for name, threads in SERIES}
    if settings.get("skip_large_n2"):
        expected.remove((max(settings["bodies"]), "n2", 1))
    with (directory / "comparison.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    seen = set()
    for row in rows:
        count, name, threads = int(row["bodies"]), row["implementation"], int(row["requested_threads"])
        key = (count, name, threads)
        if key not in expected or key in seen:
            raise ValueError("Unexpected or duplicate configuration: {}".format(key))
        seen.add(key)
        steps = int(row["steps"])
        if (steps <= 0 or steps != settings["steps"] or float(row["dt"]) != settings["dt"]
                or row["integrator"] != "leapfrog" or int(row["force_evaluations_per_run"]) != steps + 1
                or int(row["effective_threads"]) != threads
                or row["theta"] != ("" if name == "n2" else str(settings["theta"]))):
            raise ValueError("Inconsistent workload metadata: {}".format(key))
        case = directory / str(count) / (name + "-" + str(threads) + "threads")
        batches = sorted(case.glob("batch-*"))
        if len(batches) != 1:
            raise ValueError("Expected one batch per current-suite configuration")
        batch_status = json.loads((batches[0] / "status.json").read_text())
        if (batch_status.get("status") != "ok" or batch_status.get("requested") != threads
                or batch_status.get("effective") != threads):
            raise ValueError("Incomplete batch or incorrect thread count: {}".format(key))
        with (batches[0] / "samples.csv").open(newline="") as source:
            raw = list(csv.DictReader(source))
        seconds = [float(sample["seconds"]) for sample in raw]
        expected_samples = (settings.get("large_n2_samples")
                            if name == "n2" and count == max(settings["bodies"]) else None) or settings["samples"]
        if (len(seconds) != expected_samples or len(seconds) < 2
                or int(row["samples"]) != len(seconds) or batch_status.get("samples") != len(seconds)
                or [int(sample["sample"]) for sample in raw] != list(range(1, len(seconds) + 1))
                or any(not math.isfinite(value) or value <= 0 for value in seconds)):
            raise ValueError("Invalid raw timing samples: {}".format(key))
        values = [1000 * value / steps for value in seconds]
        for field, actual in (("mean_ms_per_step", statistics.mean(values)),
                              ("stddev_ms_per_step", statistics.stdev(values)),
                              ("median_ms_per_step", statistics.median(values))):
            saved = float(row[field])
            if not math.isfinite(saved) or not math.isclose(saved, actual, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("Summary does not match raw samples: {} {}".format(key, field))
            row[field] = actual
        for field in ("force_relative_l2", "force_rms_absolute"):
            value = float(row[field])
            if not math.isfinite(value) or value < 0:
                raise ValueError("Invalid force error: {}".format(key))
        row.update(bodies=count, requested_threads=threads)
    if seen != expected:
        raise ValueError("Missing configurations: {}".format(sorted(expected - seen)))
    return status, rows


SWEEP_SOLVERS = (("n2", "Direct", "#E69F00"),
                 ("serial-barnes-hut", "Serial Barnes–Hut", "#CC79A7"),
                 ("parallel-barnes-hut", "Particle Barnes–Hut", "#D55E00"),
                 ("grouped-barnes-hut", "Grouped Barnes–Hut", "#0072B2"),
                 ("barnes-hut", "Barnes–Hut", "#0072B2"),
                 ("fmm", "FMM", "#009E73"))
SWEEP_THETA_SOLVERS = (*BARNES_HUT_SOLVERS, "barnes-hut")


@dataclass
class StatePair:
    actual: Path
    reference: Path
    labels: tuple
    steps: int = None
    dt: float = None
    integrator: str = ""
    report: str = "distribution-errors"
    threads: int = None
    reference_threads: int = None
    bodies: int = None


def timing_state_pair(case, status):
    reference = case / "reference"
    if not reference.is_dir():
        return None
    metadata = json.loads((reference / "status.json").read_text())
    if metadata.get("status") != "ok":
        print(f"Skipping distribution comparison for {case}: reference did not finish successfully", file=sys.stderr)
        return None
    if metadata["solver"] != "n2" or any(status.get(k) != metadata.get(k)
                                         for k in ("steps", "dt", "integrator")):
        raise ValueError(f"Inconsistent reference workload in {case}")
    labels = {solver: label for solver, label, _ in SWEEP_SOLVERS}
    return StatePair(case / "timing/final.txt", reference / "final.txt",
                     (labels.get(status["solver"], status["solver"]), "Direct"),
                     status["steps"], status["dt"], status.get("integrator", ""))


def sweep_state_pairs(directory, status, rows):
    suite = status["suite"]
    parallel = suite == "parallel-sweep"
    direct = {}
    for row in rows:
        if row["solver"] == "n2":
            count = row["bodies"]
            direct[count] = min(direct.get(count, row["threads"]), row["threads"])
    labels = {solver: label for solver, label, _ in SWEEP_SOLVERS}
    for row in rows:
        count, solver, threads = row["bodies"], row["solver"], row["threads"]
        if solver == "n2" or count not in direct:
            continue
        baseline = int(row.get("reference_threads") or direct[count])
        case = f"{solver}-{threads}threads" if parallel else solver
        reference = f"n2-{baseline}threads" if parallel else "n2"
        folder = directory / str(count)
        yield StatePair(folder / case / "final.txt", folder / reference / "final.txt",
                        (labels[solver], "Direct"), int(row["steps"]), float(row["dt"]),
                        status["settings"].get("integrator", "leapfrog"), suite + "-distribution-errors",
                        threads=threads, reference_threads=baseline, bodies=count)


def save_distribution_reports(pairs, print_distances=False):
    reports = {}
    for pair in pairs:
        actual = read_state(pair.actual)
        if pair.bodies is not None and len(actual) != pair.bodies:
            raise ValueError(f"Saved state body count differs from sweep in {pair.actual}")
        distances = distribution_errors(actual, read_state(pair.reference))
        metadata = {"actual": pair.labels[0], "reference": pair.labels[1], "threads": pair.threads,
                    "reference_threads": pair.reference_threads, "actual_state": str(pair.actual),
                    "reference_state": str(pair.reference), "bodies": len(actual),
                    "steps": pair.steps, "dt": pair.dt, "integrator": pair.integrator}
        reports.setdefault(pair.report, []).extend({**metadata, **d} for d in distances)
        if print_distances:
            for row in distances:
                print("{}: D={:.6g}".format(row["component"], row["ks_distance"]))
    for report, rows in reports.items():
        path = OUTPUT / (report + ".csv")
        write_csv(path, list(rows[0]), rows)
        print("Saved " + str(path))


def load_parallel_sweep(directory):
    return load_solver_sweep(directory, parallel=True)


def load_solver_sweep(directory, parallel=False):
    suite = "parallel-sweep" if parallel else "solver-sweep"
    # Archives without explicit configurations used the original solver names.
    solvers = ("n2", "barnes-hut") if parallel else ("n2", "barnes-hut", "fmm")
    status = json.loads((directory / "status.json").read_text())
    if status.get("status") != "ok" or status.get("suite") != suite:
        raise ValueError("Expected a successful solver sweep")
    settings = status["settings"]
    counts, steps = settings["bodies"], settings["steps"]
    teams = settings["threads"] if parallel else [1]
    if (not isinstance(teams, list) or not teams or any(type(t) is not int or t < 1 for t in teams)
            or len(teams) != len(set(teams))):
        raise ValueError("Invalid sweep thread counts")
    samples_count = settings["samples"]
    integrator = settings.get("integrator", "leapfrog")
    legacy = status.get("error_bars") == "individual_step_sample_sd"
    if (steps < 2 or not counts or len(set(counts)) != len(counts)
            or any(count <= 0 for count in counts)
            or (not parallel and settings["threads"] != 1)
            or type(samples_count) is not int
            or (samples_count != 1 if legacy else samples_count < 2)
            or type(settings["warmups"]) is not int or settings["warmups"] < 0
            or integrator not in INTEGRATORS
            or status.get("error_bars") not in ("individual_step_sample_sd", "whole_run_sample_sd")):
        raise ValueError("Invalid sweep sample count or error-bar definition")
    expected = {(count, solver, threads) for count in counts
                for solver in solvers for threads in teams}
    if "configurations" in settings:
        configured = [(point["bodies"], point["solver"], point["threads"])
                      for point in settings["configurations"]]
        allowed = {(count, solver, threads) for count in counts
                   for solver, _, _ in SWEEP_SOLVERS
                   for threads in teams
                   if (solver != "serial-barnes-hut" or threads == 1)
                   and (parallel or solver != "parallel-barnes-hut")}
        expected = set(configured)
        if (not expected or len(expected) != len(configured) or not expected <= allowed
                or {point[0] for point in expected} != set(counts)):
            raise ValueError("Invalid solver-sweep configurations")
    with (directory / (suite + ".csv")).open(newline="") as source:
        rows = list(csv.DictReader(source))
    seen = set()
    for row in rows:
        count, solver = int(row["bodies"]), row["solver"]
        threads = int(row["threads"])
        key = count, solver, threads
        if key not in expected or key in seen:
            raise ValueError("Unexpected or duplicate solver-sweep point: {}".format(key))
        seen.add(key)
        if (int(row["samples"]) != samples_count
                or int(row["steps"]) != steps or float(row["dt"]) != settings["dt"]
                or row.get("integrator", "leapfrog") != integrator
                or ("force_evaluations_per_run" in row
                    and int(row["force_evaluations_per_run"]) != force_evaluations(integrator, steps, count))
                or row["theta"] != (str(settings["theta"]) if solver in SWEEP_THETA_SOLVERS else "")
                or row["order"] != (str(settings["order"]) if solver == "fmm" else "")):
            raise ValueError("Inconsistent solver-sweep workload")
        case = directory / str(count) / ("{}-{}threads".format(solver, threads) if parallel else solver)
        case_status = json.loads((case / "status.json").read_text())
        if (case_status.get("status") != "ok" or case_status.get("threads") != threads
                or case_status.get("solver") != solver or case_status.get("steps") != steps
                or case_status.get("dt") != settings["dt"] or case_status.get("samples") != samples_count
                or case_status.get("warmups") != settings["warmups"] or case_status.get("integrator") != integrator
                or case_status.get("force_evaluations_per_run") != force_evaluations(integrator, steps, count)):
            raise ValueError("Incomplete or inconsistent solver-sweep case")
        if parallel and (case_status.get("openmp") is not True
                         or any(int(row[field]) != threads or case_status.get(field) != threads
                                for field in ("requested_threads", "effective_threads"))):
            raise ValueError("Inconsistent parallel thread metadata")
        with (case / "samples.csv").open(newline="") as source:
            samples = list(csv.DictReader(source))
        with (case / "steps.csv").open(newline="") as source:
            raw_steps = list(csv.DictReader(source))
        if [int(x["sample"]) for x in samples] != list(range(1, samples_count + 1)):
            raise ValueError("Missing or duplicate whole-run samples")
        if [(int(x.get("sample", 1)) if legacy else int(x["sample"]), int(x["step"]))
                for x in raw_steps] != [(sample, step) for sample in range(1, samples_count + 1)
                                      for step in range(1, steps + 1)]:
            raise ValueError("Expected every step timing for every run")
        durations = [float(x["seconds"]) for x in samples]
        if any(not math.isfinite(x) or x <= 0 for x in durations):
            raise ValueError("Invalid solver-sweep durations")
        for sample, seconds in enumerate(durations, 1):
            values = [float(x["seconds"]) for x in raw_steps if int(x.get("sample", 1)) == sample]
            if (any(not math.isfinite(x) or x < 0 for x in values)
                    or math.fsum(values) > seconds + 1e-9):
                raise ValueError("Invalid solver-sweep step durations")
        if legacy:
            calculated = {"seconds": durations[0], "mean_ms_per_step": 1000 * durations[0] / steps,
                          "step_mean_ms": 1000 * statistics.mean(values),
                          "step_sd_ms": 1000 * statistics.stdev(values)}
        else:
            averages = [1000 * seconds / steps for seconds in durations]
            calculated = {"mean_ms_per_step": statistics.mean(averages),
                          "stddev_ms_per_step": statistics.stdev(averages)}
        for field, value in calculated.items():
            if not math.isclose(float(row[field]), value, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("Solver-sweep summary does not match raw timings")
            row[field] = value
        row.update(bodies=count, threads=threads)
    if seen != expected:
        raise ValueError("Missing solver-sweep configurations")
    return status, rows


def sweep_styles(rows):
    styles = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "D")]
    standard = dict(zip((1, 4, 8, 16), styles))
    return [(team, *standard.get(team, styles[index % len(styles)]))
            for index, team in enumerate(sorted({row["threads"] for row in rows}))]


def draw_parallel_sweep(plt, data):
    return draw_solver_sweep(plt, data, parallel=True)


def draw_parallel_sweep_normalized(plt, data):
    """Divide runtime and SD by each solver's asymptotic growth factor.

    Separate linear y axes expose departures from constant normalized cost;
    these factors are not operation counts or predictions of absolute runtime.
    """
    status, rows = data
    legacy = status.get("error_bars") == "individual_step_sample_sd"
    error_field = "step_sd_ms" if legacy else "stddev_ms_per_step"
    factors = {"n2": lambda n: n ** 2, "fmm": lambda n: n}
    formulas = {"n2": r"T/n^2", "fmm": r"T/n"}
    for solver in SWEEP_THETA_SOLVERS:
        factors[solver] = lambda n: n * math.log2(n)
        formulas[solver] = r"T/(n\log_2 n)"
    solvers = [(solver, label, color) for solver, label, color in SWEEP_SOLVERS
               if any(row["solver"] == solver for row in rows)]
    fig, axes = plt.subplots(len(solvers), 1, sharex=True, squeeze=False,
                             figsize=(5.5, 2 * len(solvers) + 0.5))
    fig.suptitle("Runtime normalized by expected scaling", fontsize=11, y=0.985)
    fig.text(0.55, 0.95, "Flat curves indicate runtime growing at the expected rate.",
             ha="center", fontsize=8)
    for ax, (solver, label, color) in zip(axes[:, 0], solvers):
        for threads, line, marker in sweep_styles(rows):
            points = sorted((row for row in rows if row["solver"] == solver and row["threads"] == threads),
                            key=lambda row: row["bodies"])
            # n log(n) is zero at n=1, so that point has no normalized value.
            points = [row for row in points if factors[solver](row["bodies"]) > 0]
            if not points:
                continue
            scales = [1e6 / factors[solver](row["bodies"]) for row in points]  # ms -> ns
            ax.errorbar([row["bodies"] for row in points],
                        [row["mean_ms_per_step"] * scale for row, scale in zip(points, scales)],
                        yerr=[row[error_field] * scale for row, scale in zip(points, scales)],
                        label="{}T".format(threads), color=color, linestyle=line, marker=marker,
                        markersize=3.5, linewidth=1, capsize=3, elinewidth=0.8)
        ax.set_title(label, loc="left", fontsize=10)
        ax.set_ylabel("Normalized runtime\n${}$ (ns / step)".format(formulas[solver]), fontsize=9)
        ax.set_xscale("log")
        ax.set_ylim(bottom=0)
        ax.grid(which="major", color="0.9", linewidth=0.4)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, ncol=min(4, len(sweep_styles(rows))), loc="lower right", bbox_to_anchor=(1, 1),
                  borderaxespad=0, columnspacing=1.2, handletextpad=0.5, fontsize=8)
    counts = sorted(status["settings"]["bodies"])
    axes[-1, 0].set_xticks(counts)
    axes[-1, 0].set_xticklabels(["{:g}k".format(count / 1000) if count >= 1000 else str(count)
                                for count in counts])
    axes[-1, 0].set_xlabel("Number of bodies, $n$")
    caption = ("One {}-step run; bars: normalized step-to-step SD".format(status["settings"]["steps"])
               if legacy else "{} runs × {} steps; bars: normalized between-run SD".format(
                   status["settings"]["samples"], status["settings"]["steps"]))
    if status["settings"].get("integrator") == "euler":
        caption += " (Euler)"
    fig.text(0.55, 0.025, caption, ha="center", fontsize=8)
    fig.subplots_adjust(left=0.18, right=0.97, top=0.89, bottom=0.13, hspace=0.45)
    return fig


def draw_solver_sweep(plt, data, parallel=False):
    status, rows = data
    legacy = status.get("error_bars") == "individual_step_sample_sd"
    error_field = "step_sd_ms" if legacy else "stddev_ms_per_step"
    expanded = parallel and any(row["solver"] in BARNES_HUT_SOLVERS for row in rows)
    fig, ax = plt.subplots(figsize=(5.5, 5 if expanded else 4 if parallel else 3.5))
    styles = sweep_styles(rows)
    markers = {"n2": "o", "serial-barnes-hut": "P", "parallel-barnes-hut": "D",
               "grouped-barnes-hut": "s", "barnes-hut": "s", "fmm": "^"}
    for solver, label, color in SWEEP_SOLVERS:
        for threads, line, _ in styles:
            points = sorted((row for row in rows if row["solver"] == solver and row["threads"] == threads),
                            key=lambda row: row["bodies"])
            if not points:
                continue
            ax.errorbar([row["bodies"] for row in points],
                        [row["mean_ms_per_step"] for row in points],
                        yerr=[row[error_field] for row in points],
                        label="{} ({}T)".format(label, threads) if parallel else label,
                        color=color, marker=markers[solver], linestyle=line, markersize=3.5,
                        linewidth=1, capsize=3, elinewidth=0.8)
    counts = sorted(status["settings"]["bodies"])
    ax.set_xscale("log")
    ax.set_yscale("log", nonpositive="clip")
    ax.set_xticks(counts)
    ax.set_xticklabels(["{:g}k".format(count / 1000) if count >= 1000 else str(count) for count in counts])
    ax.set_xlabel("Number of bodies" if parallel else "Number of bodies (single thread)")
    ax.set_ylabel("Runtime (ms / step)")
    ax.grid(which="major", color="0.9", linewidth=0.4)
    ax.set_axisbelow(True)
    if parallel:
        ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02),
                  borderaxespad=0, columnspacing=1.0, handletextpad=0.4, fontsize=7 if expanded else 8)
    else:
        ax.legend(frameon=False)
    caption = ("One {}-step run per point; bars: step-to-step SD".format(status["settings"]["steps"])
               if legacy else "{} runs × {} steps; bars: between-run SD".format(
                   status["settings"]["samples"], status["settings"]["steps"]))
    if status["settings"].get("integrator") == "euler":
        caption += " (Euler)"
    fig.text(0.55, 0.025, caption, ha="center", fontsize=8)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.76 if expanded else 0.8 if parallel else 0.98,
                        bottom=0.2 if parallel else 0.23)
    if any(row[error_field] >= row["mean_ms_per_step"] for row in rows):
        print("Note: nonpositive lower SD endpoints extend below the log axis.", file=sys.stderr)
    return fig


RUN_NAME = re.compile(
    r"^[^_]+_(\d{8}-\d{6}\.\d+Z)_(?:timing|all)(?:_(.+))?$"
)


@dataclass
class Timing:
    run: Path
    label: str
    instance: str
    samples: list  # Whole-run averages in seconds per step.
    input_path: Path
    status: dict


def run_details(run):
    match = RUN_NAME.fullmatch(run.name)
    if match:
        return match.group(1), match.group(2) or run.name
    return run.name, run.name.rsplit("_", 1)[-1]


def load_results(results_dir, selected_runs=None):
    """Normalize each raw duration by its run's step count; keep runs separate."""
    groups = {}
    if selected_runs is None:
        directories = sorted(results_dir.glob("*/*/timing"))
    else:
        available = {run.name: run for run in results_dir.iterdir() if run.is_dir()}
        missing = set(selected_runs) - available.keys()
        if missing:
            raise ValueError("Unknown run(s) in {}: {}".format(results_dir, ", ".join(sorted(missing))))
        directories = sorted(directory for name in set(selected_runs)
                             for directory in available[name].glob("*/timing"))
    for directory in directories:
        if not (directory / "status.json").exists():
            print("Skipping {}: no timing status yet".format(directory), file=sys.stderr)
            continue
        try:
            status = json.loads((directory / "status.json").read_text())
            if status.get("status") != "ok":
                reason = status.get("error", "timing did not finish successfully")
                print("Skipping {}: {}".format(directory, reason), file=sys.stderr)
                continue
            if "steps" not in status:
                print("Skipping {}: no recorded step count; cannot calculate time per step".format(
                    directory), file=sys.stderr)
                continue
            steps = status["steps"]
            if type(steps) is not int or steps <= 0:
                raise ValueError("expected a positive integer step count")
            with (directory / "samples.csv").open(newline="") as source:
                samples = [float(row["seconds"]) for row in csv.DictReader(source)]
            if len(samples) < 2 or any(not math.isfinite(x) or x < 0 for x in samples):
                raise ValueError("expected at least two finite, nonnegative timings")
            samples = [sample / steps for sample in samples]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            # Do not silently discard observations from a successful but corrupt run.
            raise ValueError("{}: {}".format(directory, error)) from error

        run = directory.parent.parent
        _, label = run_details(run)
        instance = re.sub(r"^\d+-", "", directory.parent.name)
        if status.get("solver"):
            settings = status["solver"]
            if status.get("order") is not None:
                settings += " order={}".format(status["order"])
            if status.get("theta") is not None:
                settings += " theta={:g}".format(status["theta"])
            label += " [" + settings + "]"
        timing = Timing(run, label, instance, samples, directory.parent / "input.txt", status)
        groups.setdefault(instance, []).append(timing)

    if not groups:
        raise ValueError("No successful timing results with recorded step counts found in {}".format(results_dir))
    for runs in groups.values():
        runs.sort(key=lambda timing: (run_details(timing.run)[0], timing.run.name))
    return dict(sorted(groups.items()))


def choose_baseline(runs, requested=None):
    if requested:
        matches = [run for run in runs if requested in (run.label, run.run.name, run_details(run.run)[1])]
        if len(matches) != 1:
            raise ValueError(
                "Input {}: baseline {!r} matches {} runs; use a unique label or "
                "the full result directory name".format(runs[0].instance, requested, len(matches))
            )
        return matches[0]
    return next((run for run in runs if run_details(run.run)[1].lstrip("+").casefold() == "baseline"), runs[0])


def speedup_samples(runs, baseline):
    """Compare each time per step against the fixed baseline mean time per step."""
    reference = statistics.mean(baseline.samples)
    if any(sample <= 0 for run in runs for sample in run.samples):
        raise ValueError("Input {}: speedup requires positive timings".format(baseline.instance))
    baseline_input = baseline.input_path.read_bytes()
    for run in runs:
        if run.input_path.read_bytes() != baseline_input:
            raise ValueError("Input {} differs between {} and {}; cannot compare speedup".format(
                run.instance, baseline.run.name, run.run.name))
    return [[reference / sample for sample in run.samples] for run in runs]



def draw_phase_shares(plt, profile):
    keys = list(profile.shares)
    teams = sorted({threads for _, threads in keys})
    paired = len(teams) > 1
    positions = [i + 0.45 * (i // len(teams)) for i in range(len(keys))]
    height = max(3.1, 1.7 + 0.34 * len(keys)) if paired else max(3.1, 1.4 + 0.425 * len(keys))
    fig, ax = plt.subplots(figsize=(5.5, height))
    fig.subplots_adjust(left=0.23 if paired else 0.16, right=0.84 if paired else 0.98,
                        bottom=1.25 / height if paired else 0.37, top=0.94 if paired else 0.98)
    left = [0.0] * len(keys)
    for group, (label, _, color, text_color) in enumerate(GROUPS):
        values = [profile.shares[key][group] for key in keys]
        ax.barh(positions, values, left=left, height=0.72 if paired else 0.62,
                color=color, edgecolor="none", label=label, zorder=2)
        for position, value, start in zip(positions, values, left):
            if value >= (15 if paired else 10):
                ax.text(start + value / 2, position, "{:.1f}%".format(value),
                        ha="center", va="center", color=text_color, fontsize=9)
        left = [start + value for start, value in zip(left, values)]
    ax.set_yticks(positions)
    ax.set_yticklabels(["{:,} / {}T".format(*key) if paired else "{:,}".format(key[0]) for key in keys])
    ax.set_ylim(positions[-1] + 0.55, -0.55)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Attributed share of runtime (%)" if max(teams) > 1 else "Share of simulation runtime (%)", labelpad=5)
    ax.set_ylabel("Bodies / threads" if paired else "Number of bodies", labelpad=6)
    if paired:
        ax.text(1.04, 1.03, "ms/step", transform=ax.transAxes, ha="left", va="bottom", fontsize=8)
        for position, key in zip(positions, keys):
            ax.text(104, position, "{:.2f}".format(profile.total_ms[key]),
                    ha="left", va="center", fontsize=8, clip_on=False)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="0.9", linewidth=0.4)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(0.5, 0.015), ncol=2, frameon=False,
               handlelength=1.3, handleheight=0.8, columnspacing=1.6,
               labelspacing=0.55)
    return fig


def draw_comparison(plt, data):
    status, rows = data
    colors = {"n2": "#E69F00", "rushil": "#0072B2", "src": "#009E73"}
    names = {"n2": "Direct", "rushil": "Rushil Barnes-Hut", "src": "src Barnes-Hut"}
    markers = {"n2": "o", "rushil": "s", "src": "^"}
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for name, threads in SERIES:
        points = sorted((r for r in rows if (r["implementation"], r["requested_threads"]) == (name, threads)),
                        key=lambda row: row["bodies"])
        if not points:
            continue
        ax.errorbar([r["bodies"] for r in points], [r["mean_ms_per_step"] for r in points],
                    yerr=[r["stddev_ms_per_step"] for r in points], color=colors[name],
                    marker=markers[name], markersize=3.5, linewidth=1,
                    linestyle="-" if threads == 1 else "--", capsize=2, elinewidth=0.7,
                    label="{} ({}T)".format(names[name], threads))
    ax.set_xscale("log")
    ax.set_yscale("log", nonpositive="clip")
    counts = sorted(status["settings"]["bodies"])
    ax.set_xticks(counts)
    ax.set_xticklabels([format(count, ",") for count in counts])
    ax.set_xlabel("Number of bodies")
    ax.set_ylabel("Runtime (ms / step)")
    ax.grid(which="major", color="0.9", linewidth=0.4)
    ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(0.5, 0.01), ncol=2, frameon=False,
               columnspacing=1.5, handlelength=2)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.98, bottom=0.36)
    if any(row["mean_ms_per_step"] <= row["stddev_ms_per_step"] for row in rows):
        print("Note: nonpositive lower SD endpoints extend below the log axis.", file=sys.stderr)
    if status["settings"].get("skip_large_n2"):
        print("Note: largest direct-solver point was explicitly skipped.", file=sys.stderr)
    if len({int(row["samples"]) for row in rows}) > 1:
        print("Note: sample counts differ; retain this detail in the paper caption.", file=sys.stderr)
    return fig


def draw_timing(plt, data, speedup=False):
    runs, observations, baseline = data
    observations = observations if speedup else [[1000 * x for x in samples] for samples in observations]
    # Short series labels belong inside the figure; full source paths stay in
    # the data. Duplicate solver labels receive local indices, printed below.
    labels = [run.label.rsplit(" [", 1)[-1].rstrip("]") if " [" in run.label
              else run_details(run.run)[1] for run in runs]
    labels = [label if labels.count(label) == 1 else "{} ({})".format(label, i + 1)
              for i, label in enumerate(labels)]
    labels = [textwrap.fill(label, 19, break_long_words=False) for label in labels]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    randomizer = random.Random(0)
    for position, samples in enumerate(observations):
        offsets = [0.36 * (i / (len(samples) - 1) - 0.5) for i in range(len(samples))]
        randomizer.shuffle(offsets)
        ax.scatter([position + x for x in offsets], samples, s=8, color="#0072B2",
                   alpha=0.25, edgecolors="none", zorder=2,
                   label="Whole-run averages" if position == 0 else None)
    ax.errorbar(range(len(runs)), [statistics.mean(x) for x in observations],
                yerr=[statistics.stdev(x) for x in observations], fmt="o", linestyle="none",
                color="#0072B2", markersize=3.5, elinewidth=0.8, capsize=2,
                zorder=3, label="Mean ± sample SD")
    if speedup:
        ax.axhline(1, color="0.6", linewidth=0.6, linestyle="--", zorder=1)
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels(labels, rotation=30 if len(runs) > 3 else 0,
                       ha="right" if len(runs) > 3 else "center")
    ax.set_ylabel("Speedup relative to baseline" if speedup else "Runtime (ms / step)")
    ax.set_xlim(-0.5, len(runs) - 0.5)
    ax.margins(y=0.15)
    ax.set_ylim(bottom=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.9", linewidth=0.4)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, 0.01), frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1), pad=0.7)
    print("Input {}: baseline {}; series: {}".format(
        runs[0].instance, baseline.run, ", ".join(run.label for run in runs)))
    return fig


SUITE_SOLVERS = (
    ("n2", "Direct", "#333333", "o"),
    ("barnes-hut", "Barnes–Hut", "#0072B2", "s"),
    ("fmm", "FMM", "#D55E00", "^"),
)


def load_distribution_suite(path):
    fields = ("mean_ms_per_step", "speedup_vs_n2_same_threads",
              "position_rms_vs_n2", "velocity_rms_vs_n2")
    rows = []
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            row["family"] = Path(row["input"]).parent.name
            for name in ("bodies", "threads", "steps"):
                row[name] = int(row[name])
            for name in fields:
                row[name] = float(row[name])
            if (row["status"] != "ok" or row["steps"] < 1
                    or any(not math.isfinite(row[name]) or row[name] < 0 for name in fields)
                    or row["mean_ms_per_step"] == 0 or row["speedup_vs_n2_same_threads"] == 0):
                raise ValueError("Invalid distribution-suite result in {}".format(path))
            # The summary divides each whole-call sample by a common step count.
            row["mean_total_ms"] = row["mean_ms_per_step"] * row["steps"]
            rows.append(row)
    if not rows:
        raise ValueError("Empty distribution suite: {}".format(path))
    return rows


def draw_distribution_runtime(plt, rows):
    steps = {row["steps"] for row in rows}
    if len(steps) != 1:
        raise ValueError("Whole-run comparisons require a shared step count")
    step_count = next(iter(steps))
    threads = sorted({row["threads"] for row in rows})
    fig, axes = plt.subplots(1, len(threads), figsize=(7.2, 3.3), sharey=True,
                             squeeze=False, layout="constrained")
    for ax, count in zip(axes[0], threads):
        for solver, label, color, marker in SUITE_SOLVERS:
            groups = {}
            for row in rows:
                if row["solver"] == solver and row["threads"] == count:
                    groups.setdefault(row["bodies"], []).append(row["mean_total_ms"])
            for size, times in groups.items():
                ax.scatter([size] * len(times), times, color=color, marker=marker,
                           s=10, alpha=0.23, linewidths=0)
            sizes = sorted(groups)
            ax.plot(sizes, [statistics.median(groups[n]) for n in sizes],
                    color=color, marker=marker, markersize=4, label=label)
        ax.set(xscale="log", yscale="log", xlabel="Bodies",
               title="{} thread{}".format(count, "" if count == 1 else "s"))
        ax.grid(axis="y", which="major", alpha=0.2)
    fig.suptitle("Whole-simulation runtime · {:,} step{}".format(
        step_count, "" if step_count == 1 else "s"))
    axes[0, 0].set_ylabel("Total runtime per run (ms)")
    axes[0, -1].legend(frameon=False)
    return fig


def draw_distribution_speedup(plt, rows):
    threads = sorted({row["threads"] for row in rows})
    families = sorted({row["family"] for row in rows})
    largest = {family: max(row["bodies"] for row in rows if row["family"] == family)
               for family in families}
    fig, axes = plt.subplots(1, len(threads), figsize=(7.2, 4.8), sharey=True,
                             sharex=True, squeeze=False, layout="constrained")
    for ax, count in zip(axes[0], threads):
        ax.axvline(1, color="#555555", linestyle="--", linewidth=0.8)
        for offset, (solver, label, color, marker) in zip((-0.15, 0.15), SUITE_SOLVERS[1:]):
            groups = {}
            for row in rows:
                family = row["family"]
                if (row["threads"] == count and row["solver"] == solver
                        and row["bodies"] == largest[family]):
                    groups.setdefault(family, []).append(row["speedup_vs_n2_same_threads"])
            ax.scatter([statistics.median(groups[f]) for f in families if f in groups],
                       [i + offset for i, f in enumerate(families) if f in groups],
                       color=color, marker=marker, s=24, label=label)
        ax.set(xscale="log", xlabel="Speedup over direct gravity",
               title="{} thread{}".format(count, "" if count == 1 else "s"))
        ax.grid(axis="x", which="major", alpha=0.2)
    axes[0, 0].set_yticks(range(len(families)), [f.replace("_", " ") for f in families])
    axes[0, 0].invert_yaxis()
    axes[0, -1].legend(frameon=False)
    fig.suptitle("Largest input size in each family")
    return fig


def draw_distribution_accuracy(plt, rows):
    threads = max(row["threads"] for row in rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharex=True, layout="constrained")
    for ax, field, title in zip(
            axes, ("position_rms_vs_n2", "velocity_rms_vs_n2"), ("Position", "Velocity")):
        zero = 0
        for solver, label, color, marker in SUITE_SOLVERS[1:]:
            pairs = [(row["speedup_vs_n2_same_threads"], row[field]) for row in rows
                     if row["threads"] == threads and row["solver"] == solver]
            zero += sum(error == 0 for _, error in pairs)
            positive = [(speedup, error) for speedup, error in pairs if error > 0]
            ax.scatter([point[0] for point in positive], [point[1] for point in positive],
                       color=color, marker=marker, s=15, alpha=0.65, label=label)
        ax.axvline(1, color="#555555", linestyle="--", linewidth=0.8)
        ax.set(xscale="log", yscale="log", xlabel="Speedup over direct gravity",
               ylabel=title + " RMS difference")
        ax.grid(axis="y", which="major", alpha=0.2)
        if zero:
            ax.set_title("{} zero differences omitted".format(zero), fontsize=9)
    axes[0].legend(frameon=False)
    fig.suptitle("Final-state accuracy at {} thread{}".format(threads, "" if threads == 1 else "s"))
    return fig


def load_external_force(path, trajectory=False):
    methods = ("direct", "barnes-hut", "fmm")
    error = "position_rms_vs_nbody_direct" if trajectory else "relative_l2_vs_nbody_direct"
    columns = ("mean_seconds", "stddev_seconds", error)
    groups = {}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            group = (Path(row["input"]), int(row["bodies"]), int(row["threads"]))
            key = (row["method"], row["implementation"])
            values = tuple(float(row[name]) for name in columns)
            points = groups.setdefault(group, {})
            if key in points or values[0] <= 0 or any(not math.isfinite(v) or v < 0 for v in values):
                raise ValueError("Invalid or duplicated external force result in {}".format(path))
            points[key] = values
    expected = {(method, "nbody") for method in methods} | {
        ("direct", "rebound"), ("barnes-hut", "rebound"), ("fmm", "exafmm"),
    }
    if not groups or any(points.keys() != expected for points in groups.values()):
        raise ValueError("Expected all six external force benchmark configurations in {}".format(path))
    return groups


def draw_external_trajectory(plt, data):
    groups, steps, eps = data
    return draw_external_force(plt, groups, steps, eps)


def draw_external_force(plt, groups, steps=0, eps=0):
    methods = (("direct", "Direct", "rebound"), ("barnes-hut", "Barnes–Hut", "rebound"),
               ("fmm", "FMM", "exafmm"))
    styles = {
        "nbody": ("NBodySim", "#0072B2", "o"),
        "rebound": ("REBOUND", "#D55E00", "s"),
        "exafmm": ("ExaFMM-t", "#009E73", "^"),
    }
    fig, axes = plt.subplots(len(groups), 2, figsize=(7.6, 2.25 * len(groups) + 0.65),
                             squeeze=False, layout="constrained")
    scale = 1 if steps else 1000
    if steps:
        title = f"Whole-trajectory comparison · {steps:,} leapfrog steps"
        if eps:
            title += f"\nDirect and Barnes–Hut ε = {eps:g} · FMM ε = 0"
        fig.suptitle(title)
    for (path, count, threads), (runtime, accuracy) in zip(groups, axes):
        for i, (method, _, external) in enumerate(methods):
            for offset, implementation in ((-0.17, "nbody"), (0.17, external)):
                _, color, marker = styles[implementation]
                mean, sd, error = groups[path, count, threads][method, implementation]
                runtime.barh(i + offset, mean * scale, height=0.28, color=color,
                             xerr=sd * scale, error_kw={"lw": 0.7, "capsize": 2})
                if (steps or method != "direct") and error > 0:
                    accuracy.scatter(error, i + offset, color=color, marker=marker, s=27)
        runtime.set_title("{} · {:,} bodies · {} thread{}".format(
            path.parent.name.replace("_", " "), count, threads, "" if threads == 1 else "s"),
            loc="left")
        runtime_label = "Total trajectory time (s)" if steps else "Time per force evaluation (ms)"
        accuracy_label = "Final-position RMS vs. NBodySim direct" if steps else "Relative L2 acceleration error"
        runtime.set(xlabel=runtime_label, xlim=(0, None))
        accuracy.set(xlabel=accuracy_label, xscale="log")
        for ax in (runtime, accuracy):
            ax.set_ylim(2.55, -0.55)
            ax.set_yticks(range(3), [label for _, label, _ in methods] if ax is runtime else [])
            ax.grid(axis="x", which="major", alpha=0.24)
            ax.set_axisbelow(True)
        if not steps:
            accuracy.text(0.5, 0, "Direct gravity reference", color="#666666", ha="center",
                          va="center", transform=accuracy.get_yaxis_transform(), fontsize=8)
    handles = [plt.Line2D([], [], linestyle="none", marker=marker, color=color, label=label)
               for label, color, marker in styles.values()]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    return fig


def prepare_figures(paths, baseline=None, state_pairs=None):
    """Validate all data and output names before writing any figures.

    When supplied, state_pairs collects the comparisons for the CSV reports.
    Each supported dataset has one dispatch branch here. New plot types add
    a loader and a draw function in this file and reuse STYLE/save_figure.
    """
    jobs, seen_data, seen_names = [], set(), set()
    for path in paths:
        path = path.expanduser().resolve()
        if not path.exists():
            raise ValueError("Data path does not exist: {}".format(path))
        directory = path.parent if path.is_file() else path
        if directory in seen_data:
            raise ValueError("Dataset supplied more than once: {}".format(directory))
        seen_data.add(directory)
        if path.is_file():
            kind = path.name
        else:
            candidates = [name for name in ("phase-summary.csv", "comparison.csv", "solver-sweep.csv", "parallel-sweep.csv", "timing-summary.csv", "summary.tsv")
                          if (directory / name).is_file()]
            if len(candidates) > 1:
                raise ValueError("Ambiguous dataset {}; pass a specific summary CSV".format(directory))
            if candidates:
                kind = candidates[0]
            elif any(directory.glob("*/timing/status.json")):
                kind = "timing-summary.csv"
            else:
                kind = "timing-parent"
        if kind == "summary.csv":
            settings_path = directory / "settings.json"
            settings = json.loads(settings_path.read_text()) if settings_path.is_file() else {}
            steps = settings.get("steps", 0)
            if steps:
                jobs.append(("external-trajectory-comparison", draw_external_trajectory,
                             (load_external_force(directory / kind, trajectory=True),
                              steps, settings.get("direct_barnes_hut_eps", 0))))
            else:
                jobs.append(("external-force-comparison", draw_external_force,
                             load_external_force(directory / kind)))
        elif kind == "summary.tsv":
            rows = load_distribution_suite(directory / kind)
            jobs.extend((
                ("distribution-suite-runtime", draw_distribution_runtime, rows),
                ("distribution-suite-speedup", draw_distribution_speedup, rows),
                ("distribution-suite-accuracy", draw_distribution_accuracy, rows),
            ))
        elif kind == "phase-summary.csv":
            jobs.append(("phase-shares", draw_phase_shares,
                         read_shares(directory / kind)))
        elif kind in ("solver-sweep.csv", "parallel-sweep.csv"):
            parallel = kind == "parallel-sweep.csv"
            data = load_solver_sweep(directory, parallel)
            jobs.append((Path(kind).stem, draw_parallel_sweep if parallel else draw_solver_sweep, data))
            if parallel:
                jobs.append(("parallel-sweep-normalized", draw_parallel_sweep_normalized, data))
            if state_pairs is not None:
                state_pairs.extend(sweep_state_pairs(directory, *data))
        elif kind == "comparison.csv":
            jobs.append(("performance", draw_comparison, load_comparison(directory)))
        elif kind in ("timing-summary.csv", "timing-parent"):
            groups = (load_results(directory.parent, [directory.name]) if kind == "timing-summary.csv"
                      else load_results(directory))
            for instance, runs in groups.items():
                reference = choose_baseline(runs, baseline)
                ratios = speedup_samples(runs, reference)
                suffix = "-" + instance if len(groups) > 1 else ""
                jobs.append(("runtime" + suffix, draw_timing, (runs, [run.samples for run in runs], reference)))
                jobs.append(("speedup" + suffix, draw_speedup, (runs, ratios, reference)))
                if state_pairs is not None:
                    for run in runs:
                        pair = timing_state_pair(run.input_path.parent, run.status)
                        if pair:
                            state_pairs.append(pair)
        else:
            raise ValueError("Unsupported data file: {}".format(path))
    for name, _, _ in jobs:
        if name in seen_names:
            raise ValueError("Output name collision: {}; supply only one dataset or input group per figure type".format(name))
        seen_names.add(name)
    return jobs


def draw_cluster_state(plt, rows):
    """Show the generator's eight interleaved clusters at global and local scales."""
    if not rows:
        raise ValueError("Cluster view requires a nonempty state")
    fig = plt.figure(figsize=(7.5, 3.5))
    overview = fig.add_subplot(121, projection="3d")
    zoom = fig.add_subplot(122)
    colors = ("#0072B2", "#D55E00", "#009E73", "#CC79A7",
              "#E69F00", "#56B4E9", "#6F4E7C", "#444444")
    for cluster, color in enumerate(colors):
        points = rows[cluster::8]
        if points:
            overview.scatter(*zip(*(row[1:4] for row in points)), s=4,
                             color=color, alpha=0.65, depthshade=False, linewidths=0)
    limit = max(1.15, max(abs(value) for row in rows for value in row[1:4]) * 1.05)
    for axis in ("x", "y", "z"):
        getattr(overview, "set_" + axis + "lim")(-limit, limit)
        getattr(overview, "set_" + axis + "ticks")([-1, 0, 1])
        getattr(overview, "set_" + axis + "label")(axis, labelpad=-1)
    overview.set_box_aspect((1, 1, 1))
    overview.view_init(elev=20, azim=32)
    overview.set_title("All eight clusters", fontsize=11, pad=8)

    # Cluster zero is centered at (-1, -1, -1); show offsets in its x-y plane.
    points = rows[::8]
    offsets = [(row[1] + 1, row[2] + 1) for row in points]
    zoom.scatter(*zip(*offsets), s=14, color=colors[0], alpha=0.75, linewidths=0)
    zoom.axhline(0, color="0.75", linewidth=0.6, zorder=0)
    zoom.axvline(0, color="0.75", linewidth=0.6, zorder=0)
    limit = max(0.085, max(abs(value) for point in offsets for value in point) * 1.1)
    zoom.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal",
             xlabel="x offset from cluster center", ylabel="y offset from cluster center",
             xticks=[-0.05, 0, 0.05], yticks=[-0.05, 0, 0.05])
    zoom.set_title("One cluster: {} bodies (x–y view)".format(len(points)), fontsize=11, pad=8)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.20, top=0.87, wspace=0.27)
    return fig


def draw_speedup(plt, data):
    return draw_timing(plt, data, speedup=True)


def save_figure(fig, name):
    # Preserve the chosen physical size; do not silently resize with a tight crop.
    path = OUTPUT / (name + ".png")
    fig.savefig(path, dpi=600)
    print("Saved " + str(path))


def save_parallel_sweep_table(data):
    """Export plotted means and error bars, retaining their units and settings."""
    status, rows = data
    error_field = ("step_sd_ms" if status.get("error_bars") == "individual_step_sample_sd"
                   else "stddev_ms_per_step")
    fields = ["bodies", "solver", "threads", "mean_ms_per_step", error_field,
              "steps", "dt", "samples", "theta", "order"]
    solver_order = {solver: index for index, (solver, _, _) in enumerate(SWEEP_SOLVERS)}
    points = sorted(rows, key=lambda row: (row["bodies"], solver_order[row["solver"]], row["threads"]))
    path = OUTPUT / "parallel-sweep.csv"
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(points)
    print("Saved " + str(path))


EVAL_METHODS = {"direct": ("Direct", "#333333", "o"), "barnes-hut": ("BH", "#0072B2", "^"),
                "fmm": ("FMM", "#D55E00", "s")}


def evaluation_data(root, experiment):
    from evaluate import inputs

    data = {}
    missing = []
    for name in inputs(experiment):
        folder = root / experiment / name
        if not (folder / "summary.csv").is_file():
            missing.append(name)
            continue
        settings = json.loads((folder / "settings.json").read_text())
        if (settings["experiment"], settings["input"]) != (experiment, name):
            raise ValueError(f"Evaluation settings disagree with {folder}")
        family, size = name.split("/")
        n = int(size[1:])
        with (folder / "summary.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if (row["experiment"], row["input"], row["family"], int(row["bodies"])) != (
                    experiment, name, family, n):
                raise ValueError(f"Inconsistent evaluation row in {folder}")
            row["threads"] = int(row["threads"])
            for field in ("mean_ms", "sd_ms", "worst_p90", "worst_p99", "strong_speedup",
                          "bh_over_fmm", "partner_p90", "partner_p99", "theta"):
                row[field] = float(row[field]) if row[field] else None
                if row[field] is not None and not math.isfinite(row[field]):
                    raise ValueError(f"Nonfinite {field} in {folder}")
        published = [r for r in rows if r["phase"] == "publication"]
        if not any(r["record"] == "selection" for r in published):
            raise ValueError(f"Missing publication selections in {folder}")
        data[family, n] = published
    if missing:
        print(f"Missing {experiment} slices: {', '.join(missing)}", file=sys.stderr)
    return data


def evaluation_caption(fig, notes):
    # Reserve space in inches so longer crossover lists never cover the panels.
    lines = [line for note in notes for line in textwrap.wrap(note, width=105)]
    width, height = fig.get_size_inches()
    footer = 0.16 * len(lines) + 0.12
    fig.set_size_inches(width, height + footer)
    fig.tight_layout(rect=(0, footer / (height + footer), 1, 1))
    fig.text(0.045, 0.06 / (height + footer), "\n".join(lines), va="bottom", fontsize=7.5)


def matched_note(row, tails=False):
    if not row or row["status"] != "qualified":
        return row["status"] if row else "unmeasured"
    note = (f"BH/FMM time {row['bh_over_fmm']:.3g}×, p90 "
            f"{100 * row['worst_p90']:.3g}% / {100 * row['partner_p90']:.3g}%")
    if tails:
        note += f", p99 {100 * row['worst_p99']:.3g}% / {100 * row['partner_p99']:.3g}%"
    return note


def draw_evaluation_force(plt, data):
    from evaluate import FAMILIES, SIZES
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), squeeze=False)
    notes = []
    scale = Normalize(0.1, 0.8)
    palette = plt.get_cmap("viridis")
    for ax, family in zip(axes[0], FAMILIES):
        name = family[5:].capitalize()
        ax.set(title=name, xlabel="Worst-snapshot 90th-percentile force error (%)",
               xscale="log", yscale="log")
        ax.set_ylabel("Initial-snapshot time (ms/evaluation)")
        # Establish both ceilings before autoscaling on the measured points.
        ax.update_datalim([(0.1, 1), (1, 1)], updatey=False)
        for ceiling in (0.1, 1):
            ax.axvline(ceiling, color="0.6", linestyle=":", linewidth=1)
        rows = data.get((family, SIZES["force"][0]), [])
        if not rows:
            ax.text(0.5, 0.5, "Unmeasured", transform=ax.transAxes, ha="center")
            continue
        match = next((r for r in rows if r["purpose"] == "FMM-matched"), None)
        for row in rows:
            if row["record"] != "measurement" or row["snapshot"] != "initial":
                continue
            solver, ms, error = row["solver"], row["mean_ms"], row["worst_p90"]
            label, color, marker = EVAL_METHODS[solver]
            if solver == "direct":
                ax.axhline(ms, color=color, linestyle="--", label=label)
                continue
            if error is None or error == 0:
                value = "undefined" if error is None else "0%"
                notes.append(f"{name} {label} θ={row['theta']:g}: p90 {value}, {ms:.3g} ms.")
                continue
            is_bh = solver == "barnes-hut"
            ax.scatter(100 * error, ms, marker=marker, s=36, zorder=3,
                       color=palette(scale(row["theta"])) if is_bh else color,
                       label=None if is_bh else label)
            if match and match["status"] == "qualified" and (not is_bh or row["theta"] == match["theta"]):
                ax.scatter(100 * error, ms, facecolors="none", edgecolors="black", s=105, zorder=4)
        ax.legend(fontsize=8)
        notes.append(f"{name} matched pair: {matched_note(match, tails=True)}.")
    # Use a dedicated axis so the two plot panels retain equal widths.
    notes.append("Dotted lines mark the 0.1% and 1% ceilings. Rings identify a measured match.")
    evaluation_caption(fig, notes)
    fig.subplots_adjust(top=0.81)
    bar = fig.colorbar(ScalarMappable(norm=scale, cmap=palette),
                       cax=fig.add_axes([0.37, 0.94, 0.28, 0.018]), orientation="horizontal")
    bar.ax.set_title("Barnes–Hut opening angle θ", fontsize=8, pad=2)
    bar.ax.tick_params(labelsize=7)
    return fig


def draw_evaluation_scaling(plt, data):
    from evaluate import FAMILIES, SIZES

    fig, axes = plt.subplots(2, 2, figsize=(8, 5.7), squeeze=False)
    sizes = SIZES["scaling"]
    notes = []
    for col, family in enumerate(FAMILIES):
        name = family[5:].capitalize()
        top, bottom = axes[:, col]
        top.set(title=name, xlabel="Body count", ylabel="Time at 1% ceiling (ms/step)",
                xscale="log", yscale="log")
        # A partial run can have only one finite x coordinate on a log axis.
        top.set_xlim(min(sizes) / 1.25, max(sizes) * 1.25)
        bottom.set(xlabel="Threads", ylabel="Strong speedup (1 thread / T threads)")
        bottom.set_xticks([1, 4, 8, 16])
        selections = {(n, r["solver"], r["threads"], r["purpose"]): r
                      for (f, n), rows in data.items() if f == family
                      for r in rows if r["record"] == "selection"}
        if not selections:
            for ax in (top, bottom):
                ax.text(0.5, 0.5, "Unmeasured", transform=ax.transAxes, ha="center")
            continue
        for solver, (label, color, marker) in EVAL_METHODS.items():
            rows = [selections.get((n, solver, 8, "1%")) for n in sizes]
            times = [r["mean_ms"] if r and r["status"] == "qualified" else math.nan for r in rows]
            deviations = [r["sd_ms"] if r and r["status"] == "qualified" else 0 for r in rows]
            if any(math.isfinite(t) for t in times):
                top.errorbar(sizes, times, yerr=deviations, color=color, marker=marker, label=label,
                             markersize=4, capsize=2)
            failed_sizes = [str(n) for n, r in zip(sizes, rows) if r and r["status"] != "qualified"]
            if failed_sizes:
                notes.append(f"{name} {label} exceeds the 1% ceiling at N={', '.join(failed_sizes)}.")
            for n, style in ((10000, "-"), (100000, "--")):
                points = sorted((t, r) for (size, s, t, p), r in selections.items()
                                if (size, s, p) == (n, solver, "1%") and r["strong_speedup"] is not None)
                if points:
                    bottom.plot([t for t, r in points], [r["strong_speedup"] for t, r in points],
                                color=color, marker=marker, markersize=3, linestyle=style)
                for t, r in points:
                    if r["status"] != "qualified":
                        bottom.plot(t, r["strong_speedup"], "kx", markersize=8)
        if top.get_legend_handles_labels()[0]:
            top.legend(fontsize=8)
        else:
            top.text(0.5, 0.5, "Unmeasured", transform=top.transAxes, ha="center")
        if not bottom.lines:
            bottom.text(0.5, 0.5, "Unmeasured", transform=bottom.transAxes, ha="center")
        winners = {}
        for n in sizes:
            for purpose in ("1%", "0.1%"):
                eligible = [r for (size, _, t, p), r in selections.items()
                            if (size, t, p) == (n, 8, purpose) and r["status"] == "qualified"]
                if eligible:
                    winners[n, purpose] = min(eligible, key=lambda r: r["mean_ms"])["solver"]
        brackets = [(a, b) for a, b in zip(sizes, sizes[1:])
                    if (a, "1%") in winners and (b, "1%") in winners
                    and winners[a, "1%"] != winners[b, "1%"]]
        for a, b in brackets:
            notes.append(f"{name} 1% crossover, N={a:,}–{b:,}: "
                         f"{EVAL_METHODS[winners[a, '1%']][0]} to {EVAL_METHODS[winners[b, '1%']][0]}.")
        for n in sorted({n for pair in brackets for n in pair}):
            match = selections.get((n, "barnes-hut", 8, "FMM-matched"))
            notes.append(f"{name} N={n:,}: {matched_note(match)}.")
        changes = [f"{n:,} ({EVAL_METHODS[winners[n, '0.1%']][0]})" for n in sizes
                   if (n, "0.1%") in winners and winners[n, "0.1%"] != winners.get((n, "1%"))]
        notes.append(f"{name} winner changes at 0.1%: " +
                     (", ".join(changes) if changes else "none among measured sizes") + ".")
    notes.insert(0, "Top: 8 threads; error bars show one sample SD. Bottom: solid 10,000 bodies, "
                 "dashed 100,000. A cross marks a frozen setting outside the 1% ceiling.")
    evaluation_caption(fig, notes)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="*", type=Path, help="summary CSVs, run folders, or timing-run parent folders")
    parser.add_argument("--baseline", help="baseline run name/label for ordinary timing and speedup figures")
    parser.add_argument("--cluster-state", type=Path,
                        help="plot initial positions from gen-scenario/gen_uniform_scenario.py --distribution clusters")
    parser.add_argument("--compare-states", nargs=2, type=Path, metavar=("ACTUAL", "REFERENCE"),
                        help="report six position/acceleration KS distances from two final-state files")
    parser.add_argument("--state-labels", nargs=2, default=("Simulation", "Reference"),
                        metavar=("ACTUAL", "REFERENCE"), help="report labels for --compare-states")
    # Accept the former display option in existing commands. KS uses the full states.
    parser.add_argument("--cdf-central-fraction", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--evaluation", type=Path, help="render completed scaling and force slices under ROOT")
    parser.add_argument("--only", choices=("force", "scaling"), help="render one evaluation figure")
    args = parser.parse_args(argv)
    if args.only and not args.evaluation:
        parser.error("--only requires --evaluation")
    if args.evaluation and (args.data or args.compare_states or args.cluster_state or args.baseline):
        parser.error("--evaluation takes its inputs from the specified root")
    if not (args.data or args.compare_states or args.cluster_state or args.evaluation):
        parser.error("supply benchmark data, --cluster-state INPUT, or --compare-states ACTUAL REFERENCE")
    try:
        pairs = []
        jobs = prepare_figures(args.data, args.baseline, state_pairs=None if args.compare_states else pairs)
        if args.evaluation:
            for experiment in ([args.only] if args.only else ["scaling", "force"]):
                data = evaluation_data(args.evaluation, experiment)
                if data:
                    draw = draw_evaluation_force if experiment == "force" else draw_evaluation_scaling
                    jobs.append(("evaluation-" + experiment, draw, data))
            if not jobs:
                raise ValueError("No completed evaluation slices for the requested figures")
        if args.cluster_state:
            jobs.append(("cluster-setup", draw_cluster_state, read_state(args.cluster_state)))
        if args.compare_states:
            pairs.append(StatePair(*args.compare_states, args.state_labels))
        save_distribution_reports(pairs, print_distances=bool(args.compare_states))
        if not jobs:
            return 0
        # Keep imports lazy: data validation and repository tests need only the
        # standard library; drawing alone requires Matplotlib.
        with TemporaryDirectory(prefix="nbody-figures-") as cache:
            os.environ.setdefault("MPLCONFIGDIR", cache)
            os.environ.setdefault("XDG_CACHE_HOME", cache)
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            with plt.rc_context(STYLE):
                for name, draw, data in jobs:
                    fig = draw(plt, data)
                    try:
                        save_figure(fig, name)
                        if name == "parallel-sweep":
                            save_parallel_sweep_table(data)
                    finally:
                        plt.close(fig)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        parser.exit(1, "error: {}\n".format(error))
    return 0


if __name__ == "__main__":
    sys.exit(main())
