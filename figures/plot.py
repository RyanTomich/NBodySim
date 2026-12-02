#!/usr/bin/env python3
"""Render tables and 600-dpi figures from completed N-body evaluation summaries."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "bench"))
from evaluate import Design, DISTRIBUTIONS, FAMILIES, FMM, KEY, PARALLEL_SIZES, SIZES, inputs

FIGURE_WIDTH = 7
FIGURE_DPI = 600
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.facecolor": "white", "axes.facecolor": "white", "figure.facecolor": "white",
    "legend.frameon": False, "lines.linewidth": 1, "lines.markersize": 4,
    "figure.labelsize": 9, "mathtext.fontset": "stix",
}


def save_figure(fig, name, caption):
    # Preserve the chosen physical size; do not silently resize with a tight crop.
    path = OUTPUT / (name + ".png")
    fig.savefig(path, dpi=FIGURE_DPI, format="png")
    write_fragment(name + "-caption", caption)
    print("Saved " + str(path))


EVAL_METHODS = {"direct": ("Direct", "#333333", "o"), "barnes-hut": ("BH", "#0072B2", "^"),
                "fmm": ("FMM", "#D55E00", "s")}


def write_fragment(name, content):
    path = OUTPUT / "report" / (name + ".tex")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content + "\n", encoding="utf-8")
    print(f"Saved {path}")


def write_table(name, label, caption, layout, headings, rows, note):
    lines = [
        r"\begin{table*}[tbp]", r"\centering", r"\small",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\begin{{tabular}}{{{layout}}}",
        r"\toprule", *headings, r"\midrule", *rows, r"\bottomrule",
        r"\end{tabular}", r"\par\smallskip", r"\raggedright\footnotesize " + note,
        r"\end{table*}",
    ]
    write_fragment(name, "\n".join(lines))


def opening_angle_key(plt, fig, bounds):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    mapping = ScalarMappable(norm=Normalize(0.1, 0.8), cmap=plt.get_cmap("viridis"))
    bar = fig.colorbar(mapping, cax=fig.add_axes(bounds), orientation="horizontal",
                       ticks=[0.1, 0.4, 0.8])
    bar.ax.set_title(r"BH opening angle $\theta$", pad=3)
    return mapping


def panel_label(ax, index):
    ax.set_title(f"({chr(ord('a') + index)})", loc="left", fontweight="bold")


def read_publication_row(row, experiment, teams):
    workload, unit = ("force", "ms/evaluation") if experiment == "force" else ("trajectory", "ms/step")
    row["threads"] = int(row["threads"])
    if row["threads"] not in teams or row["solver"] not in EVAL_METHODS or row["workload"] != workload:
        raise ValueError("unexpected team, solver or workload")

    measured = row["record"] == "measurement"
    qualified = row["status"] == "qualified"
    if not measured and row["record"] != "selection":
        raise ValueError("unknown publication record")
    # An unsuccessful selection can have no timing or unit.
    if (measured or qualified or row["unit"] or row["mean_ms"]) and row["unit"] != unit:
        raise ValueError(f"expected {unit} for {workload}")

    required = set()
    if measured or qualified:
        required.add("mean_ms")
        if row["solver"] != "direct":
            required.add("theta")
    if experiment == "comparison" and measured and 1 in teams:
        required.add("strong_speedup")
    if qualified and row["purpose"] == "FMM-matched":
        required.update(("bh_over_fmm", "worst_p90", "partner_p90"))
        if experiment == "force":
            required.update(("worst_p99", "partner_p99"))
    elif qualified and experiment == "distribution":
        required.add("direct_over_solver")
        if row["solver"] != "direct":
            required.add("worst_p90")

    positive = ("mean_ms", "strong_speedup", "bh_over_fmm", "direct_over_solver")
    for field in ("mean_ms", "theta", "worst_p90", "worst_p99", "partner_p90", "partner_p99",
                  "bh_over_fmm", "strong_speedup", "direct_over_solver"):
        value = row.get(field)
        if not value:
            if field in required:
                raise ValueError(f"missing {field}")
            row[field] = None
            continue
        number = float(value)
        if not math.isfinite(number) or number < 0 or (field in positive and number == 0):
            raise ValueError(f"invalid {field}: {value}")
        row[field] = number
    return row


def evaluation_data(root, experiment):
    data = {}
    missing = []
    for name in inputs(experiment):
        folder = root / experiment / name
        summary = folder / "summary.csv"
        if not summary.is_file():
            missing.append(name)
            continue
        settings = json.loads((folder / "settings.json").read_text())
        if (settings["experiment"], settings["input"]) != (experiment, name):
            raise ValueError(f"Evaluation settings disagree with {folder}")
        family, size = name.split("/")
        n = int(size[1:])
        published = []
        with summary.open(newline="") as stream:
            reader = csv.DictReader(stream)
            for row in reader:
                try:
                    if (row["experiment"], row["input"], row["family"], int(row["bodies"])) != (
                            experiment, name, family, n):
                        raise ValueError("inconsistent slice identity")
                    if row["phase"] == "publication":
                        published.append(read_publication_row(row, experiment, settings["threads"]))
                except (ValueError, TypeError, KeyError) as error:
                    raise ValueError(f"{summary}:{reader.line_num}: {error}") from error
        if not any(r["record"] == "selection" and r["purpose"] == "FMM-matched" for r in published):
            raise ValueError(f"Missing publication match outcome in {summary}")
        data[family, n] = published
    if missing:
        print(f"Missing {experiment} slices: {', '.join(missing)}", file=sys.stderr)
    return data


def distribution_budget_cells(rows):
    selections = {r["solver"]: r for r in rows if r["record"] == "selection" and r["purpose"] == "1%"}
    speeds, errors = [], []
    for solver in ("barnes-hut", "fmm"):
        row = selections[solver]
        if solver == "fmm" and row["status"] == "exceeds tolerance":
            closest = min((r for r in rows if r["record"] == "measurement" and r["solver"] == solver
                           and r.get("worst_p90") is not None), key=lambda r: r["worst_p90"], default=None)
            if closest is not None:
                speeds.append(selections["direct"]["mean_ms"] / closest["mean_ms"])
                errors.append(rf"{100 * closest['worst_p90']:.3g}\%$^{{*}}$")
                continue
        if row["status"] == "qualified":
            speeds.append(row["direct_over_solver"])
            errors.append(rf"{100 * row['worst_p90']:.3g}\%")
        else:
            speeds.append(None)
            errors.append({"exceeds tolerance": "Over budget", "unmeasured": "Unmeasured",
                           "no measured match": "No match", "outside matching band": "Outside matching band"}[row["status"]])

    fastest = max((speed for speed in speeds if speed is not None), default=None)
    cells = []
    for speed in speeds:
        if speed is None:
            cells.append("---")
        elif speed == fastest:
            cells.append(rf"\textbf{{{speed:.2f}}}$\times$")
        else:
            cells.append(rf"{speed:.2f}$\times$")
    return cells + errors


def write_distribution_table(data):
    (n,) = {size for _, size in data}
    (threads,) = {row["threads"] for rows in data.values() for row in rows}
    budget_rows = []
    for family in DISTRIBUTIONS:
        name = family.split("_")[1].capitalize()
        rows = data.get((family, n))
        cells = distribution_budget_cells(rows) if rows else [r"\multicolumn{4}{c}{Unmeasured}"]
        budget_rows.append(" & ".join([name, *cells]) + r" \\")

    write_table("evaluation-distribution", "tab:evaluation-distribution",
                rf"Speedup and force error by distribution ({n:,} bodies, {threads} threads).",
                "lrrrr", [
                    r"& \multicolumn{2}{c}{Speedup over direct} & \multicolumn{2}{c}{Force error (\%)} \\",
                    r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}", r"Family & BH & FMM & BH & FMM \\",
                ], budget_rows,
                rf"Speedup divides direct time by solver time. Bold marks the largest unrounded speedup. "
                rf"FMM uses $\theta={FMM.theta:g}$. $^{{*}}$ marks the closest measured FMM error above "
                r"the 1\% limit. Error is the larger 90th-percentile relative force error across the "
                r"initial and final snapshots. A dash indicates an unavailable value. "
                r"Unmeasured indicates missing measurements.")


def distribution_sweep_data(root, published):
    """Join each timed repetition to the error for its phase, workload and setting."""
    sweep = {}
    for (family, n), rows in published.items():
        folder = root / "distribution" / family / f"n{n}"
        steps = json.loads((folder / "settings.json").read_text())["design"]["steps"]
        with (folder / "summary.csv").open(newline="") as stream:
            measurements = {tuple(r[k] for k in KEY): r for r in csv.DictReader(stream)
                            if r["record"] == "measurement"}
        for row in measurements.values():
            row["times"] = []
        with (folder / "samples.csv").open(newline="") as stream:
            for sample in csv.DictReader(stream):
                row = measurements[tuple(sample[k] for k in KEY)]
                times = row["times"]
                if int(sample["sample"]) != len(times) + 1:
                    raise ValueError(f"Out-of-order or duplicate sample in {folder}")
                ms = 1000 * float(sample["seconds"])
                if not math.isfinite(ms) or ms <= 0:
                    raise ValueError(f"Invalid timing in {folder}")
                times.append(ms / steps if row["workload"] == "trajectory" else ms)
        for row in measurements.values():
            if not row["times"] or len(row["times"]) != int(row["samples"]) or not math.isclose(
                    sum(row["times"]) / len(row["times"]), float(row["mean_ms"]), rel_tol=1e-8):
                raise ValueError(f"Samples disagree with summary in {folder}")

        picks = {"1%": set(), "FMM-matched": set()}
        for row in rows:
            if row["record"] == "selection" and row["status"] == "qualified":
                picks[row["purpose"]].add((row["solver"], row["theta"]))
                if row["purpose"] == "FMM-matched":
                    picks["FMM-matched"].add((FMM.solver, FMM.theta))
        sweep[family, n] = (list(measurements.values()), picks)
    return sweep


def draw_distribution_sweep(plt, data):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator

    family, n, rows, picks = data
    (team,) = {r["threads"] for r in rows}
    fig, axes = plt.subplots(3, 2, figsize=(FIGURE_WIDTH, 5.6), sharex="col")
    fig.subplots_adjust(left=0.12, right=0.98, top=0.80, bottom=0.10, wspace=0.24, hspace=0.43)
    for index, ax in enumerate(axes.flat):
        panel_label(ax, index)
    axes[0, 0].set_title("Full sweep")
    axes[0, 1].set_title("Selected error range")
    highlights = {"1%": ("D", 44), "FMM-matched": ("o", 95)}
    handles = [Line2D([], [], linestyle="none", marker=m, color=c, label=label)
               for label, c, m in EVAL_METHODS.values()]
    for purpose, (marker, _) in highlights.items():
        label = "1% budget" if purpose == "1%" else "FMM match"
        handles.append(Line2D([], [], linestyle="none", marker=marker, color="0.15",
                              markerfacecolor="none", label=label))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.08, 0.96),
               ncol=3, columnspacing=1, handletextpad=0.3)
    mapping = opening_angle_key(plt, fig, [0.64, 0.925, 0.27, 0.014])
    notes = [rf"Accuracy sweep for {family[5:].capitalize()} ({n:,} bodies, {team} threads). "
             r"Rows show initial force, final force, and trajectory timings. Columns show the "
             r"full sweep and a linear detail view. Pale symbols show pilot samples. "
             r"Diamonds and rings mark selected follow-up means. The dotted line marks 1\% error."]

    # Use the same linear error window for all three workloads. Direct's zero
    # error stays in the overview so nearby nonzero settings can be resolved.
    selected = picks["1%"] | picks["FMM-matched"]
    points = []
    focus_errors = []
    for r in rows:
        theta = float(r["theta"]) if r["theta"] else None
        setting = (r["solver"], theta)
        error = 100 * float(r["worst_p90"]) if r["worst_p90"] else None
        points.append((r, setting, error))
        if r["phase"] != "pilot" and setting in selected and setting[0] != "direct" and error is not None:
            focus_errors.append(error)
    if focus_errors:
        lo, hi = min(focus_errors), max(focus_errors)
        pad = max(0.10 * hi, 0.18 * (hi - lo), 0.0001)
        xlim = (max(0, lo - pad), hi + pad)
        axes[0, 1].set_xlim(*xlim)

    workloads = (("force", "initial", "Initial force", "ms/evaluation"),
                 ("force", "final", "Final force", "ms/evaluation"),
                 ("trajectory", "", "Trajectory", "ms/step"))
    for (whole, detail), (workload, snapshot, label, unit) in zip(axes, workloads):
        whole.set_xscale("symlog", linthresh=0.001)
        whole.set_yscale("log")
        whole.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        whole.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        whole.tick_params(axis="y", which="minor", labelleft=False)
        whole.set_ylabel(f"{label}\n({unit})")
        means = []
        for ax in (whole, detail):
            ax.grid(axis="y", color="0.88", linewidth=0.6)
        whole.axvline(1, color="0.45", linestyle=":", linewidth=1)
        if focus_errors and xlim[0] <= 1 <= xlim[1]:
            detail.axvline(1, color="0.45", linestyle=":", linewidth=1)
        for r, setting, error in points:
            if (r["workload"], r["snapshot"]) != (workload, snapshot):
                continue
            solver, theta = setting
            _, color, marker = EVAL_METHODS[solver]
            if solver == "barnes-hut":
                color = mapping.to_rgba(theta)
            pilot = r["phase"] == "pilot"
            visible = focus_errors and error is not None and xlim[0] <= error <= xlim[1]
            for ax in ((whole, detail) if visible else (whole,)):
                x = error if error is not None else -0.001
                ax.scatter([x] * len(r["times"]), r["times"], marker=marker, color=color, s=14,
                           alpha=0.44 if pilot else 0.96, edgecolors="0.25", linewidths=0.3, zorder=2 if pilot else 3)
                if not pilot:
                    for purpose, (outline, area) in highlights.items():
                        if setting in picks[purpose]:
                            ax.scatter(x, float(r["mean_ms"]), marker=outline, s=area, facecolors="none",
                                       edgecolors="0.15", linewidths=0.75, zorder=4)
            if visible and not pilot and setting in selected:
                name = rf"BH $\theta={theta:g}$" if solver == "barnes-hut" else EVAL_METHODS[solver][0]
                means.append(f"{name} {float(r['mean_ms']):.2f}")
        if means:
            notes.append(f"{label} means ({unit}) were " + ", ".join(means) + ".")
        elif not focus_errors:
            detail.text(0.5, 0.5, "No qualified setting", transform=detail.transAxes,
                        ha="center", fontsize=8)
        detail.yaxis.set_major_locator(MaxNLocator(nbins=5))
        detail.margins(y=0.16)

    ticks = [0, 0.001, 0.01, 0.1, 1, 10]
    if any(error is None for _, _, error in points):
        ticks.insert(0, -0.001)
    axes[-1, 0].set_xticks(ticks, ["n/a" if t < 0 else f"{t:g}" for t in ticks])
    fig.supxlabel("Worst-snapshot 90th-percentile relative force error (%)", y=0.02)
    if ticks[0] < 0:
        notes.append("The n/a position denotes an undefined error.")
    return fig, " ".join(notes)


def matched_note(row):
    if not row or row["status"] != "qualified":
        return row["status"] if row else "unmeasured"
    return (rf"BH/FMM time ratio {row['bh_over_fmm']:.3g}, BH/FMM p90 errors "
            rf"{100 * row['worst_p90']:.3g}\% / {100 * row['partner_p90']:.3g}\%, and p99 errors "
            rf"{100 * row['worst_p99']:.3g}\% / {100 * row['partner_p99']:.3g}\%")


def draw_evaluation_force(plt, data):
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, 2.9), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.19, top=0.70, wspace=0.15)
    mapping = opening_angle_key(plt, fig, [0.63, 0.91, 0.27, 0.022])
    n = SIZES["force"][0]
    notes = [f"Force calibration for {n:,} bodies. The horizontal line shows direct evaluation time. "
             r"Dotted lines mark the 0.1\% and 1\% ceilings. Rings identify a measured match."]
    axes[0].set_ylabel("Initial force time (ms/evaluation)")
    fig.supxlabel("Worst-snapshot 90th-percentile relative force error (%)", y=0.03)
    handles = [Line2D([], [], color=color, marker=None if solver == "direct" else marker,
                      linestyle="--" if solver == "direct" else "none", label=label)
               for solver, (label, color, marker) in EVAL_METHODS.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.10, 0.95), ncol=3)
    for index, (ax, family) in enumerate(zip(axes, FAMILIES)):
        name = family[5:].capitalize()
        ax.set(title=name, xscale="log", yscale="log")
        panel_label(ax, index)
        # Establish both ceilings before autoscaling on the measured points.
        ax.update_datalim([(0.1, 1), (1, 1)], updatey=False)
        for ceiling in (0.1, 1):
            ax.axvline(ceiling, color="0.6", linestyle=":", linewidth=1)
        rows = data.get((family, SIZES["force"][0]), [])
        if not rows:
            ax.text(0.5, 0.5, "Unmeasured", transform=ax.transAxes, ha="center")
            notes.append(f"{name} was unmeasured.")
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
                value = "undefined" if error is None else r"0\%"
                notes.append(rf"{name} {label} $\theta={row['theta']:g}$ had p90 {value} at {ms:.3g} ms.")
                continue
            is_bh = solver == "barnes-hut"
            ax.scatter(100 * error, ms, marker=marker, s=24, zorder=3, edgecolors="0.2", linewidths=0.3,
                       color=mapping.to_rgba(row["theta"]) if is_bh else color,
                       label=None if is_bh else label)
            if match and match["status"] == "qualified" and (not is_bh or row["theta"] == match["theta"]):
                ax.scatter(100 * error, ms, facecolors="none", edgecolors="black", s=65, zorder=4)
        notes.append(f"{name} matched pair: {matched_note(match)}.")
    return fig, " ".join(notes)


def write_comparison_table(data):
    lines = []
    for family in DISTRIBUTIONS:
        for n in SIZES["comparison"]:
            prefix = [family[5:].capitalize(), f"{n:,}"]
            rows = data.get((family, n))
            if rows is None:
                cells = [r"\multicolumn{5}{c}{Unmeasured}"]
            else:
                times = {r["solver"]: r for r in rows if r["record"] == "measurement" and r["threads"] == 8}
                match = next((r for r in rows if r["record"] == "selection" and r["threads"] == 8
                              and r["purpose"] == "FMM-matched"), None)
                if match is None:
                    raise ValueError(f"Missing eight-core match outcome for {family}/n{n}")
                bh = match if match["status"] == "qualified" else None
                methods = [times["direct"], bh, times["fmm"]]
                fastest = min(row["mean_ms"] for row in methods if row is not None)
                cells = []
                for row in methods:
                    if row is None:
                        cells.append("---")
                    else:
                        value = f"{row['mean_ms']:,.2f}"
                        cells.append(rf"\textbf{{{value}}}" if row["mean_ms"] == fastest else value)
                for row in (bh, times["fmm"]):
                    cells.append("---" if row is None or row["worst_p90"] is None
                                 else rf"{100 * row['worst_p90']:.3f}\%")
            lines.append(" & ".join(prefix + cells) + r" \\")
        if family != DISTRIBUTIONS[-1]:
            lines.append(r"\addlinespace")
    write_table("evaluation-comparison", "tab:pbbs-comparison",
                "Trajectory time and matched force error on eight physical cores.", "lrrrrrr", [
                    r"& & \multicolumn{3}{c}{Time (ms/step)} & \multicolumn{2}{c}{Force error (\%)} \\",
                    r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}", r"Family & $N$ & Direct & BH & FMM & BH & FMM \\",
                ], lines,
                r"Bold marks the lowest unrounded mean time. Relative error is the norm of the "
                r"acceleration difference divided by the nonzero direct acceleration norm at the same position. "
                r"We report the larger 90th percentile across the initial and final direct snapshots. "
                r"BH is matched within 10\% of FMM error. A dash indicates an unavailable value. "
                r"Unmeasured indicates a missing case.")


def write_scaling_table(data):
    teams = [team for team in Design().thread_counts if team != 1]
    width = len(EVAL_METHODS)
    columns = width * len(teams)
    headings = [rf"\multicolumn{{{width}}}{{c}}{{{team} cores}}" for team in teams]
    method_labels = [label for label, _, _ in EVAL_METHODS.values()]
    lines = []
    for family in DISTRIBUTIONS:
        for n in PARALLEL_SIZES:
            rows = data.get((family, n), [])
            cells = [family[5:].capitalize(), f"{n:,}"]
            if rows:
                measured = {(r["solver"], r["threads"]): r for r in rows if r["record"] == "measurement"}
                for previous, team in zip([1] + teams, teams):
                    pair = [measured.get((solver, team)) for solver in ("barnes-hut", "fmm")]
                    best_speedup = max(row["strong_speedup"] for row in pair) if all(pair) else None
                    for solver in EVAL_METHODS:
                        row = measured.get((solver, team))
                        if row is None:
                            cells.append("---")
                            continue
                        value = f"{row['strong_speedup']:.2f}"
                        if solver != "direct" and row["strong_speedup"] == best_speedup:
                            value = rf"\textbf{{{value}}}"
                        prior = measured.get((solver, previous))
                        if prior and row["mean_ms"] > prior["mean_ms"]:
                            value += r"$^{\dagger}$"
                        cells.append(value)
            else:
                cells.append(rf"\multicolumn{{{columns}}}{{c}}{{Unmeasured}}")
            lines.append(" & ".join(cells) + r" \\")
        if family != DISTRIBUTIONS[-1]:
            lines.append(r"\addlinespace")
    write_table("evaluation-comparison-scaling", "tab:pbbs-comparison-scaling",
                "Trajectory speedup relative to one physical core.", "lr" + "r" * columns, [
                    " & & " + " & ".join(headings) + r" \\",
                    "".join(rf"\cmidrule(lr){{{3+i*width}-{2+(i+1)*width}}}" for i in range(len(headings))),
                    "Family & $N$ & " + " & ".join(method_labels * len(teams)) + r" \\",
                ], lines,
                r"Speedup divides each solver's one-core mean time per step by its mean on the indicated cores. "
                r"For each input and core count, bold marks the higher unrounded speedup between BH and FMM. "
                r"$^{\dagger}$ marks a higher mean time than at the preceding core count. "
                r"A dash indicates an unavailable value. "
                r"Unmeasured indicates a missing case.")


def draw_comparison_scaling(plt, data):
    from matplotlib.lines import Line2D

    teams = Design().thread_counts
    fig, axes = plt.subplots(len(DISTRIBUTIONS), len(PARALLEL_SIZES), figsize=(FIGURE_WIDTH, 7.2),
                             sharex=True, sharey=True, squeeze=False)
    for i, family in enumerate(DISTRIBUTIONS):
        for j, n in enumerate(PARALLEL_SIZES):
            ax = axes[i, j]
            panel_label(ax, i * len(PARALLEL_SIZES) + j)
            if i == 0:
                ax.set_title(f"{n:,} bodies")
            if j == 0:
                ax.set_ylabel(family[5:].capitalize() + "\nSpeedup")
            if i == len(DISTRIBUTIONS) - 1:
                ax.set_xlabel("Physical cores")
            ax.set_xticks(teams)
            ax.plot(teams, teams, color="0.55", linestyle="--", linewidth=1)
            rows = data.get((family, n), [])
            if not rows:
                ax.text(0.08, 0.78, "Unmeasured", transform=ax.transAxes)
                continue
            for solver, (_, color, marker) in EVAL_METHODS.items():
                speeds = {r["threads"]: r["strong_speedup"] for r in rows
                          if r["record"] == "measurement" and r["solver"] == solver}
                if speeds:
                    ax.plot(teams, [speeds.get(t, math.nan) for t in teams], color=color, marker=marker)
                elif solver == "barnes-hut":
                    ax.text(0.04, 0.90, "No BH match", transform=ax.transAxes, va="top", fontsize=8)
    handles = [Line2D([], [], label=label, color=color, marker=marker) for label, color, marker in EVAL_METHODS.values()]
    handles.append(Line2D([], [], label="Ideal linear speedup", color="0.55", linestyle="--"))
    fig.legend(handles=handles, loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    measured = sum(bool(data.get((family, n))) for family in DISTRIBUTIONS for n in PARALLEL_SIZES)
    caption = (f"Trajectory speedup relative to one physical core for {measured} of {axes.size} inputs. "
               "Rows identify distributions and columns identify body counts. The dashed line shows "
               "ideal linear speedup. Gaps indicate unavailable timings. BH uses the FMM-matched setting.")
    return fig, caption



def timestep_data(root, phase, names):
    data = {}
    for name in names:
        path = root / phase / name / "summary.json"
        if not path.is_file():
            continue
        result = json.loads(path.read_text())
        if (result["experiment_id"], result["phase"], result["input"]) != (root.resolve().name, phase, name):
            raise ValueError(f"Timestep summary identity disagrees with {path}")
        data[name] = result
    return data


def timestep_table(data, names):
    import timesteps as ts

    # One float per family keeps the full catalog printable, including seed replicates.
    tables = []
    for family in dict.fromkeys(n.split("/")[0] for n in names):
        rows = []
        for name in (n for n in names if n.startswith(family + "/")):
            label = name.split("/")[1][1:].replace("_seed", " / ")
            if name not in data:
                rows.append(label + r" & \multicolumn{3}{c}{Pending} \\")
                continue
            picks = {(r["solver"], r["policy"]): r for r in data[name]["selected"]}
            cells = []
            for solver in ts.ev.SOLVERS:
                fixed, dynamic = (picks[solver, p] for p in ts.POLICIES)
                lines = []
                for row in (fixed, dynamic):
                    if row["status"] == "qualified":
                        mark = r"$^{*}$" if row["coarsest"] else ""
                        lines.append(f'{row["seconds"]:.3g} s / {100*row["error"]:.3g}' + r'\%' + mark)
                    else:
                        lines.append(row["status"].capitalize())
                if all(r["status"] == "qualified" for r in (fixed, dynamic)):
                    lines.append(f'{fixed["seconds"]/dynamic["seconds"]:.2f}' + r'$\times$')
                cells.append(r"\shortstack{" + r" \\ ".join(lines) + "}")
            rows.append(" & ".join([label, *cells]) + r" \\[2pt]")
        title = family.replace("_", " ").title().replace("Pbbs", "PBBS")
        tables.extend([r"\begin{table*}[tbp]", r"\centering\small",
                       rf"\caption{{{title}. Eight-core integration to $T=1$. Each cell gives fixed time and error, "
                       r"dynamic time and error, then fixed time divided by dynamic time.}",
                       r"\begin{tabular}{lccc}\toprule",
                       r"$N$ / seed & Direct & Barnes--Hut & FMM \\ \midrule",
                       *rows, r"\bottomrule\end{tabular}", r"\par\smallskip\footnotesize "
                       r"Errors are percentages of the initial half-mass radius. "
                       r"$^{*}$ denotes the coarsest tested setting.", r"\end{table*}"])
    write_fragment("evaluation-timestep-table", "\n".join(tables))


def draw_timesteps(plt, data):
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(len(data), 3, squeeze=False, sharex=True, sharey=True,
                             figsize=(FIGURE_WIDTH, 1.9*len(data)+1.15), layout="constrained")
    styles = {"fixed": ("o", "#0072B2"), "dynamic": ("^", "#D55E00")}
    for i, (name, result) in enumerate(data.items()):
        picks = {(r["solver"], r["policy"]): r for r in result["selected"]}
        for j, (solver, (title, _, _)) in enumerate(EVAL_METHODS.items()):
            ax = axes[i, j]
            ax.set_title(title if i == 0 else "")
            ax.axvline(100*result["budget"], color="0.35", ls=":", lw=.8)
            # symlog includes exact zero errors, which are possible for Direct.
            ax.set_xscale("symlog", linthresh=.0001, linscale=.4)
            ax.set_yscale("log")
            for policy, (marker, color) in styles.items():
                points = sorted((r for r in result["measurements"] if
                                 (r["solver"], r["policy"]) == (solver, policy)), key=lambda r: r["step"])
                ax.plot([100*r["error"] for r in points], [r["seconds"] for r in points],
                        color=color, lw=.6, alpha=.65)
                for r in points:
                    x, y = 100*r["error"], r["seconds"]
                    ax.errorbar(x, y, yerr=[[y-r["q1"]], [r["q3"]-y]], marker=marker,
                                color=color, capsize=2, linestyle="none", markersize=4)
                    if picks[solver, policy].get("step") == r["step"]:
                        ax.plot(x, y, marker=marker, markersize=8, markerfacecolor="none",
                                color=color, linestyle="none")
                    label = f'1/{round(1/r["step"])}' if policy == "fixed" else f'{r["step"]:g}'
                    ax.annotate(label, (x, y), xytext=(2, 4 if policy == "fixed" else -8),
                                textcoords="offset points", fontsize=6, color=color)
            if not any(r["solver"] == solver for r in result["measurements"]):
                ax.text(.5, .5, picks[solver,"fixed"]["status"], transform=ax.transAxes,
                        ha="center", va="center", fontsize=7)
            if j == 0:
                ax.set_ylabel(name.replace("pbbs_", "").replace("/", " / ") + "\nIntegration (s)")
            ax.margins(x=.22, y=.2)
    handles = [Line2D([], [], color=c, marker=m, label=p.capitalize()) for p,(m,c) in styles.items()]
    axes[0, 0].legend(handles=handles, loc="best", fontsize=7)
    fig.supxlabel("RMS position error (% of initial half-mass radius)")
    return fig, ("Integration to $T=1$ on eight physical cores. Labels give global step size or "
                 r"dynamic $\eta$. Bars span the timing interquartile range. The vertical line marks "
                 r"the 0.1\% ceiling. Outlines identify the fastest measured qualifying settings.")


def draw_timestep_scaling(plt, item):
    name, result = item
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(FIGURE_WIDTH, 2.65),
                             layout="constrained")
    for ax, (solver, (title, _, _)) in zip(axes, EVAL_METHODS.items()):
        ax.set_title(title)
        ax.plot([1,16], [1,16], ls=":", color="0.5", label="Ideal")
        for policy, color, marker in (("fixed","#0072B2","o"), ("dynamic","#D55E00","^")):
            points = sorted((r for r in result["measurements"] if
                             (r["solver"], r["policy"]) == (solver, policy)), key=lambda r:r["threads"])
            if not points:
                continue
            ax.plot([r["threads"] for r in points], [r["speedup"] for r in points],
                    marker=marker, color=color, label=policy.capitalize())
            for r in points:
                if not r["passes"]:
                    ax.plot(r["threads"], r["speedup"], marker="x", markersize=8, color="black")
        unavailable = [r for r in result["selected"] if r["solver"] == solver and r["status"] != "qualified"]
        if unavailable:
            note = "\n".join(f'{r["policy"].capitalize()}: {r["status"]}' for r in unavailable)
            ax.text(.02, .05, note, transform=ax.transAxes, fontsize=6)
        ax.set_xticks([1, 4, 8, 16])
        ax.legend(fontsize=6)
    fig.supxlabel("Physical cores")
    axes[0].set_ylabel("Speedup over one core")
    return fig, (name.replace("_", r"\_") + r". Settings selected on eight cores. Each curve uses its own "
                 r"one-core baseline. Crosses mark remeasurements above the trajectory-error ceiling.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path, metavar="ROOT",
                        help="fingerprinted results directory for the selected evaluation")
    parser.add_argument("--only", choices=("comparison", "winners", "scaling", "force", "distribution",
                                           "distribution-sweep", "timesteps", "timestep-table", "timestep-scaling"),
                        help="render one exhibit (distribution-sweep also reads per-run samples.csv)")
    parser.add_argument("--input", help="render a single timestep input, e.g. pbbs_plummer/n4096")
    args = parser.parse_args(argv)

    try:
        exhibits = ("comparison", "force", "distribution") if args.only is None else (args.only,)
        figures = []
        rendered = False
        if args.input and args.only not in ("timesteps", "timestep-table", "timestep-scaling"):
            parser.error("--input requires a timestep exhibit")
        for exhibit in exhibits:
            if exhibit in ("timesteps", "timestep-table", "timestep-scaling"):
                import timesteps as ts
                names = ts.catalog()
                if args.input:
                    if args.input not in names:
                        parser.error("unknown timestep input")
                    names = [args.input]
                phase = "scaling" if exhibit == "timestep-scaling" else "input"
                data = timestep_data(args.evaluation, phase, names)
                if not data:
                    continue
                rendered = True
                if exhibit == "timestep-table":
                    timestep_table(data, names)
                elif exhibit == "timestep-scaling":
                    for name, result in data.items():
                        stem = "evaluation-timestep-scaling-" + name.replace("/", "-")
                        figures.append((stem, draw_timestep_scaling, (name, result)))
                else:
                    pilot = {n: data[n] for n in ts.PILOT if n in data}
                    if pilot and not args.input:
                        figures.append(("evaluation-timesteps", draw_timesteps, pilot))
                    else:
                        for name, result in data.items():
                            stem = "evaluation-timesteps-" + name.replace("/", "-")
                            figures.append((stem, draw_timesteps, {name: result}))
                continue
            experiment = "comparison" if exhibit in ("winners", "scaling") else exhibit
            if exhibit == "distribution-sweep":
                experiment = "distribution"
            data = evaluation_data(args.evaluation, experiment)
            if not data:
                continue
            rendered = True
            if exhibit in ("comparison", "winners"):
                write_comparison_table(data)
            if exhibit in ("comparison", "scaling"):
                write_scaling_table(data)
                figures.append(("evaluation-comparison-scaling", draw_comparison_scaling, data))
            elif exhibit == "distribution":
                write_distribution_table(data)
            elif exhibit == "distribution-sweep":
                for (family, n), (rows, picks) in distribution_sweep_data(args.evaluation, data).items():
                    name = f"evaluation-distribution-sweep-{family[5:]}-n{n}"
                    figures.append((name, draw_distribution_sweep, (family, n, rows, picks)))
            elif exhibit == "force":
                figures.append(("evaluation-force", draw_evaluation_force, data))
        if not rendered:
            raise ValueError("No completed evaluation slices for the requested exhibits")
        if figures:
            with TemporaryDirectory(prefix="nbody-figures-") as cache:
                os.environ.setdefault("MPLCONFIGDIR", cache)
                os.environ.setdefault("XDG_CACHE_HOME", cache)
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                with plt.rc_context(STYLE):
                    for name, draw, data in figures:
                        fig, caption = draw(plt, data)
                        try:
                            save_figure(fig, name, caption)
                        finally:
                            plt.close(fig)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        parser.exit(1, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
