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
import textwrap

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "bench"))
from evaluate import Design, DISTRIBUTIONS, FAMILIES, FMM, PARALLEL_SIZES, SIZES, inputs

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


def save_figure(fig, name):
    # Preserve the chosen physical size; do not silently resize with a tight crop.
    path = OUTPUT / (name + ".png")
    fig.savefig(path, dpi=600)
    print("Saved " + str(path))


EVAL_METHODS = {"direct": ("Direct", "#333333", "o"), "barnes-hut": ("BH", "#0072B2", "^"),
                "fmm": ("FMM", "#D55E00", "s")}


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


def distribution_cells(row, fields):
    if row["status"] != "qualified":
        label = {"exceeds tolerance": "Over budget", "no measured match": "No match",
                 "outside matching band": "Outside matching band", "unmeasured": "Unmeasured"}[row["status"]]
        return [rf"\multicolumn{{{len(fields)}}}{{c}}{{{label}}}"]

    cells = []
    for field in fields:
        value = row[field]
        if field in ("direct_over_solver", "bh_over_fmm"):
            cells.append(rf"{value:.2f}$\times$")
        elif field == "theta":
            cells.append(f"{value:g}")
        else:
            cells.append(rf"{100 * value:.3g}\%")
    return cells


def write_distribution_table(data):
    (n,) = {size for _, size in data}
    (threads,) = {row["threads"] for rows in data.values() for row in rows}
    budget_rows, matched_rows = [], []
    for family in DISTRIBUTIONS:
        name = family.split("_")[1].capitalize()
        rows = data.get((family, n))
        if rows is None:
            budget = [r"\multicolumn{6}{c}{Unmeasured}"]
            matched = [r"\multicolumn{4}{c}{Unmeasured}"]
        else:
            selections = {(r["purpose"], r["solver"]): r for r in rows if r["record"] == "selection"}
            budget = distribution_cells(selections["1%", "direct"], ("direct_over_solver",))
            budget += distribution_cells(selections["1%", "barnes-hut"], ("direct_over_solver", "theta", "worst_p90"))
            budget += distribution_cells(selections["1%", "fmm"], ("direct_over_solver", "worst_p90"))
            matched = distribution_cells(selections["FMM-matched", "barnes-hut"],
                                         ("bh_over_fmm", "theta", "worst_p90", "partner_p90"))
        budget_rows.append(" & ".join([name, *budget]) + r" \\")
        matched_rows.append(" & ".join([name, *matched]) + r" \\")

    lines = [
        r"\begin{table}[tbp]", r"\centering\small",
        rf"\caption{{Gravity solver performance by distribution ({n:,} bodies, {threads} threads).}}",
        r"\label{tab:evaluation-distribution}", r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.18}", r"\begin{minipage}{\linewidth}",
        r"\smallskip\textbf{A. Speedup over direct at a 1\% force-error limit}\par",
        r"Each speedup is direct time divided by solver time. Larger is faster.\par\smallskip",
        r"\begin{tabular*}{\linewidth}{@{}l@{\extracolsep{\fill}}rrrrrr@{}}",
        r"\hline & \multicolumn{1}{c}{Direct} & \multicolumn{3}{c}{Barnes--Hut (BH)} "
        r"& \multicolumn{2}{c}{FMM} \\",
        r"\cline{2-2}\cline{3-5}\cline{6-7}",
        r"Family & Speedup & Speedup & BH angle & Error & Speedup & Error \\ \hline",
        *budget_rows, r"\hline\end{tabular*}\par\bigskip",
        r"\textbf{B. Barnes--Hut versus FMM at matched force error}\par",
        r"BH is faster below $1\times$. FMM is faster above $1\times$.\par\smallskip",
        r"\begin{tabular*}{\linewidth}{@{}l@{\extracolsep{\fill}}rrrr@{}}",
        r"\hline Family & BH time / FMM time & BH angle & BH error & FMM error \\ \hline",
        *matched_rows, r"\hline\end{tabular*}\par\smallskip",
        rf"\footnotesize FMM uses a fixed opening angle of {FMM.theta:g}. "
        r"Error is the larger 90th-percentile relative force error across the initial and final snapshots. "
        r"A match requires BH error within $\pm10\%$ of FMM error.",
        r"\end{minipage}", r"\end{table}",
    ]
    path = OUTPUT / "report/evaluation-distribution.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print(f"Saved {path}")


def evaluation_caption(fig, notes):
    # Reserve space in inches for the force calibration notes.
    lines = [line for note in notes for line in textwrap.wrap(note, width=105)]
    width, height = fig.get_size_inches()
    footer = 0.16 * len(lines) + 0.12
    fig.set_size_inches(width, height + footer)
    fig.tight_layout(rect=(0, footer / (height + footer), 1, 1))
    fig.text(0.045, 0.06 / (height + footer), "\n".join(lines), va="bottom", fontsize=7.5)


def matched_note(row):
    if not row or row["status"] != "qualified":
        return row["status"] if row else "unmeasured"
    note = (f"BH/FMM time {row['bh_over_fmm']:.3g}×, p90 "
            f"{100 * row['worst_p90']:.3g}% / {100 * row['partner_p90']:.3g}%")
    note += f", p99 {100 * row['worst_p99']:.3g}% / {100 * row['partner_p99']:.3g}%"
    return note


def draw_evaluation_force(plt, data):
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
        notes.append(f"{name} matched pair: {matched_note(match)}.")
    # Use a dedicated axis so the two plot panels retain equal widths.
    notes.append("Dotted lines mark the 0.1% and 1% ceilings. Rings identify a measured match.")
    evaluation_caption(fig, notes)
    fig.subplots_adjust(top=0.81)
    bar = fig.colorbar(ScalarMappable(norm=scale, cmap=palette),
                       cax=fig.add_axes([0.37, 0.94, 0.28, 0.018]), orientation="horizontal")
    bar.ax.set_title("Barnes–Hut opening angle θ", fontsize=8, pad=2)
    bar.ax.tick_params(labelsize=7)
    return fig


def write_comparison_table(data):
    lines = [
        r"\begin{table}[tbp]\centering\footnotesize",
        r"\caption{Eight-core trajectory time (ms/step) at matched BH and FMM force error.}",
        r"\label{tab:pbbs-comparison}\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular}{@{}lrrrrrrrrl@{}}\hline",
        r"& & \multicolumn{3}{c}{Time (ms/step)} & & \multicolumn{2}{c}{Force error} & & \\",
        r"\cline{3-5}\cline{7-8}",
        r"Family & $N$ & Direct & BH & FMM & $\theta_{\rm BH}$ & BH & FMM & BH/FMM & Fastest \\ \hline",
    ]
    for family in DISTRIBUTIONS:
        for n in SIZES["comparison"]:
            prefix = [family[5:].capitalize(), f"{n:,}"]
            rows = data.get((family, n))
            if rows is None:
                cells = [r"\multicolumn{8}{c}{Unmeasured}"]
            else:
                times = {r["solver"]: r for r in rows if r["record"] == "measurement" and r["threads"] == 8}
                match = next((r for r in rows if r["record"] == "selection" and r["threads"] == 8
                              and r["purpose"] == "FMM-matched"), None)
                if match is None:
                    raise ValueError(f"Missing eight-core match outcome for {family}/n{n}")
                fmm_error = times["fmm"]["worst_p90"]
                bh_time = theta = bh_error = ratio = "---"
                winner = "No match"
                if match["status"] == "qualified":
                    fastest = min(r["mean_ms"] for r in times.values())
                    bh_time = f"{match['mean_ms']:.3g}"
                    theta = f"{match['theta']:g}"
                    bh_error = rf"{100 * match['worst_p90']:.3g}\%"
                    ratio = f"{match['bh_over_fmm']:.3g}"
                    winner = "/".join(EVAL_METHODS[s][0] for s, r in times.items() if r["mean_ms"] == fastest)
                cells = [f"{times['direct']['mean_ms']:.3g}", bh_time, f"{times['fmm']['mean_ms']:.3g}", theta,
                         bh_error, "---" if fmm_error is None else rf"{100 * fmm_error:.3g}\%", ratio, winner]
            lines.append(" & ".join(prefix + cells) + r" \\")
        lines.append(r"\hline")
    lines.extend([r"\end{tabular}\par\smallskip", r"\begin{minipage}{\linewidth}\footnotesize",
                  r"Error is the larger p90 relative acceleration error on the initial and direct-final snapshots. "
                  r"BH is matched within $\pm10\%$ of FMM ($\theta=0.5$). Direct supplies the reference. "
                  r"BH/FMM divides their mean times. Fastest uses the unrounded means for complete matches.",
                  r"\end{minipage}\end{table}"])
    path = OUTPUT / "report/evaluation-comparison.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print(f"Saved {path}")


def draw_comparison_scaling(plt, data):
    from matplotlib.lines import Line2D

    teams = Design().thread_counts
    fig, axes = plt.subplots(len(DISTRIBUTIONS), len(PARALLEL_SIZES), figsize=(8, 9),
                             sharex=True, sharey=True, squeeze=False)
    for i, family in enumerate(DISTRIBUTIONS):
        for j, n in enumerate(PARALLEL_SIZES):
            ax = axes[i, j]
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
                ax.text(0.5, 0.5, "Unmeasured", transform=ax.transAxes, ha="center")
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
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path, metavar="ROOT",
                        help="directory containing comparison, force or distribution evaluation slices")
    parser.add_argument("--only", choices=("comparison", "winners", "scaling", "force", "distribution"),
                        help="render one exhibit (comparison includes both winners and scaling)")
    args = parser.parse_args(argv)

    try:
        exhibits = ("comparison", "force", "distribution") if args.only is None else (args.only,)
        figures = []
        rendered = False
        for exhibit in exhibits:
            experiment = "comparison" if exhibit in ("winners", "scaling") else exhibit
            data = evaluation_data(args.evaluation, experiment)
            if not data:
                continue
            rendered = True
            if exhibit in ("comparison", "winners"):
                write_comparison_table(data)
            if exhibit in ("comparison", "scaling"):
                figures.append(("evaluation-comparison-scaling", draw_comparison_scaling, data))
            elif exhibit == "distribution":
                write_distribution_table(data)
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
                        fig = draw(plt, data)
                        try:
                            save_figure(fig, name)
                        finally:
                            plt.close(fig)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        parser.exit(1, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
