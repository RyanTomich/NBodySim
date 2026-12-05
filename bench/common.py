"""Shared state-file, result-file, and distribution comparison helpers."""

import csv
import json
import math
from pathlib import Path
import re
import shutil


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def archive_input(source, destination):
    """Copy the scenario and its optional sibling provenance into a fresh run."""
    source = Path(source)
    shutil.copyfile(source, destination)
    provenance = source.with_suffix(".source.json")
    if provenance.is_file():
        shutil.copyfile(provenance, destination.with_suffix(".source.json"))


def read_state(path):
    """Read the saved instance format, rejecting malformed/nonfinite states."""
    tokens = path.read_text().split()
    if not tokens or not re.fullmatch(r"[0-9]+", tokens[0]):
        raise ValueError("Invalid body count in {}".format(path))
    count = int(tokens[0])
    if len(tokens) != 1 + 10 * count:
        raise ValueError("Incorrect state length in {}".format(path))
    if any(len(token) > 127 or not token.isascii() or "_" in token for token in tokens):
        raise ValueError("Invalid numeric token in {}".format(path))
    try:
        # strtod in the C reader also accepts hexadecimal floating-point tokens.
        values = [float.fromhex(token) if token.lstrip("+-").lower().startswith("0x")
                  else float(token) for token in tokens[1:]]
    except OverflowError as error:
        raise ValueError("Nonfinite state in {}".format(path)) from error
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Nonfinite state in {}".format(path))
    rows = [values[i:i + 10] for i in range(0, len(values), 10)]
    if any(row[0] <= 0 for row in rows):
        raise ValueError("Nonpositive mass in {}".format(path))
    return rows


def validate_bodies(actual, reference):
    if len(actual) != len(reference):
        raise ValueError("Body counts differ")
    if any(a[0] != b[0] for a, b in zip(actual, reference)):
        raise ValueError("Body masses changed")


# Columns in the saved w x y z vx vy vz ax ay az state format.
DISTRIBUTION_COMPONENTS = (("position", "x", 1), ("position", "y", 2),
                           ("position", "z", 3), ("acceleration", "ax", 7),
                           ("acceleration", "ay", 8), ("acceleration", "az", 9))


def ks_distance(actual, reference, column):
    """Two-sample KS distance for one column of equal-sized, nonempty finite states."""
    a = sorted(row[column] for row in actual)
    b = sorted(row[column] for row in reference)
    count = len(a)
    i = j = maximum = 0
    while i < count and j < count:
        value = min(a[i], b[j])
        # Both right-continuous CDFs must consume all ties together.
        while i < count and a[i] == value:
            i += 1
        while j < count and b[j] == value:
            j += 1
        maximum = max(maximum, abs(i - j))
    return maximum / count


def component_ks(actual, reference, field, components, first_column=0):
    """Unweighted marginal KS distances for consecutive columns and their maximum."""
    if not actual or len(actual) != len(reference):
        raise ValueError("Distribution comparison requires equal nonzero body counts")
    distances = {f"{field}_ks_{axis}": ks_distance(actual, reference, column)
                 for column, axis in enumerate(components, first_column)}
    distances[f"{field}_ks_max"] = max(distances.values())
    return distances


def distribution_errors(actual, reference):
    """Unweighted marginal CDF distances from two final states, ignoring body order."""
    if not actual or len(actual) != len(reference):
        raise ValueError("Distribution comparison requires equal nonzero body counts")
    for state in (actual, reference):
        if any(len(row) != 10 or any(not math.isfinite(value) for value in row)
               or row[0] <= 0 for row in state):
            raise ValueError("Distribution comparison requires finite states with positive masses")
    rows = []
    for field, component, column in DISTRIBUTION_COMPONENTS:
        rows.append({"field": field, "component": component,
                     "ks_distance": ks_distance(actual, reference, column)})
    return rows


def distribution_summary(rows):
    return {field + "_ks_max": max(row["ks_distance"] for row in rows if row["field"] == field)
            for field in ("position", "acceleration")}
