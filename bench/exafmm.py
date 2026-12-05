"""Time stock ExaFMM-t and Plummer-softened NBodySim against a common softened Direct endpoint."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import timesteps as ts
from common import ROOT, component_ks, read_state, validate_bodies, write_csv

ADAPTER = ROOT / "build/exafmm_force"
EPS = .002
BASE_SETTINGS = {
    "pbbs_plummer/n4096": (1 / 256, .01),
    "pbbs_shell/n4096": (1 / 128, .04),
    "pbbs_kuzmin/n4096": (1 / 512, .005),
    "galaxy_merger/n4096": (1 / 512, .01),
    "spiral_merger/n4096": (1 / 128, .02),
}
THREAD_COUNTS = (4, 8, 16)
METRICS = tuple(f"position_ks_{k}" for k in ("x", "y", "z", "max"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configurations(fixed, eta, scales, orders):
    grid = []
    for scale in scales:
        dt = fixed * scale
        for order in orders:
            grid.append(dict(method="exafmm", eps=0., dt=dt, eta=None, theta=None, order=order))
        grid.append(dict(method="global", eps=EPS, dt=dt, eta=None, theta=.5, order=None))
        grid.append(dict(method="per_particle", eps=EPS, dt=None, eta=eta * scale, theta=.5, order=None))
    return grid


def reference(cache, archives, spec, source, bodies, min_steps, threads):
    """Pin one verified softened Direct endpoint for all thread counts of this input."""
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache / "reference.json"
    endpoint = cache / "final.txt"
    with (cache / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if manifest.exists():
            info = json.loads(manifest.read_text())
            if (any(info.get(k) != v for k, v in spec.items()) or info["steps"] < min_steps
                    or info["sha256"] != digest(endpoint)):
                raise ValueError(f"Incompatible cached Direct endpoint in {cache}")
        else:
            for archive in archives:
                folder = archive / "input" / spec["input"]
                if not all((folder / f).is_file() for f in ("summary.json", "settings.json")):
                    continue
                settings = json.loads((folder / "settings.json").read_text())
                if any(settings.get(k) != v for k, v in spec.items()):
                    continue
                summary = json.loads((folder / "summary.json").read_text())
                steps = summary.get("reference_steps", settings.get("design", {}).get("reference_steps"))
                if not isinstance(steps, int) or steps < min_steps or summary.get("reference") != f"ref-{steps}.txt":
                    continue
                original = folder / summary["reference"]
                if original.is_file():
                    validate_bodies(read_state(original), bodies)
                    shutil.copyfile(original, endpoint)
                    origin = str(original)
                    break
            else:
                steps = min_steps
                with TemporaryDirectory(dir=cache) as tmp:
                    path, _, _ = ts.reference(Path(tmp), source, bodies, steps, threads=threads)
                    path.replace(endpoint)
                origin = "computed"
            info = dict(**spec, solver="direct", policy="fixed", steps=steps, origin=origin,
                        path=str(endpoint), sha256=digest(endpoint))
            ts.save(manifest, info)
        state = read_state(endpoint)
        validate_bodies(state, bodies)
    return [b[1:4] for b in state], info


def sample(source, bodies, truth, threads, output, method, eps, dt, eta, theta, order):
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if method == "exafmm":
            final = folder / "final.txt"
            env = ts.ev.thread_env(threads)
            env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                       BLIS_NUM_THREADS="1")
            command = [ADAPTER, source, final, str(order), str(dt), str(round(1 / dt))]
            seconds = float(subprocess.check_output(command, cwd=tmp, env=env, text=True).splitlines()[-1])
            state = read_state(final)
            validate_bodies(state, bodies)
            positions = [b[1:4] for b in state]
        else:
            # The standard timestep driver sets Plummer eps=0.002.
            if eps != EPS:
                raise ValueError("NBodySim requires its standard Plummer softening")
            policy = "fixed" if method == "global" else "dynamic"
            rows, stats = ts.trajectory(source, folder, len(bodies), "fmm", policy,
                                        dt if method == "global" else eta, theta,
                                        include_setup=True, threads=threads)
            seconds = stats["seconds"]
            positions = [b[:3] for b in rows]
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"Invalid elapsed time for {method}")
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("x", "y", "z"))
        writer.writerows(positions)
    return dict(seconds=seconds, **component_ks(positions, truth, "position", "xyz"))


def comparison(folder, name, grid, threads, measure):
    checkpoint = folder / "completed-pairs.json"
    pairs = json.loads(checkpoint.read_text()) if checkpoint.exists() else []
    (folder / "endpoints").mkdir(exist_ok=True)
    fields = ("input", "threads", *grid[0], "phase", "output", "seconds", *METRICS)
    with (folder / "samples.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, config in enumerate(grid):
            if index < len(pairs):
                if any(not (folder / row["output"]).is_file() for row in pairs[index]):
                    raise ValueError(f"Missing saved endpoint for configuration {index + 1}")
                writer.writerows(pairs[index])
                continue
            pair = []
            for phase in ("warmup", "measured"):
                output = f"endpoints/config-{index + 1:02d}-{phase}.csv"
                row = dict(input=name, threads=threads, **config, phase=phase, output=output,
                           **measure(folder / output, **config))
                writer.writerow(row)
                stream.flush()
                pair.append(row)
            pairs.append(pair)
            ts.save(checkpoint, pairs)
    return [pair[1] for pair in pairs]


def matched_accuracy(rows):
    matches = []
    for target in (r for r in rows if r["method"] == "exafmm"):
        for method in ("global", "per_particle"):
            eligible = (r for r in rows if r["method"] == method and
                        r["position_ks_max"] <= target["position_ks_max"])
            best = min(eligible, key=lambda r: r["seconds"], default=None)
            row = dict(input=target["input"], threads=target["threads"], reference_eps=EPS,
                       exafmm_eps=target["eps"], exafmm_order=target["order"], exafmm_dt=target["dt"],
                       exafmm_ks=target["position_ks_max"], exafmm_seconds=target["seconds"],
                       nbody_policy=method, nbody_eps=EPS, status="matched" if best else "unmet")
            for key in ("dt", "eta", "position_ks_max", "seconds", "output"):
                row["nbody_" + key] = best[key] if best else None
            matches.append(row)
    return matches


def run(folder, archives, name, grid, threads, min_steps):
    source = ts.CATALOG / (name + ".txt")
    bodies = read_state(source)
    if len(bodies) != ts.body_count(name):
        raise ValueError(f"Unexpected body count in {source}")
    spec = dict(input=name, input_sha256=digest(source), horizon=1, eps=EPS, recenter=False)
    settings = dict(input=name, input_sha256=spec["input_sha256"], horizon=1, recenter=False,
                    nbody_eps=EPS, exafmm_kernel="Laplace", exafmm_eps=0, reference_eps=EPS,
                    minimum_reference_steps=min_steps, warmups=1, repetitions=1, threads=threads,
                    grid=grid, leaf_capacity=400, metric="unweighted marginal position KS",
                    timing="force setup and integration",
                    build={p.name: digest(p) for p in (ADAPTER, ts.DRIVER)},
                    runner={p.name: digest(p) for p in (Path(__file__), Path(ts.__file__),
                            ROOT / "bench/common.py", ROOT / "bench/evaluate.py")})
    summary = folder / "summary.json"
    if summary.exists():
        old = json.loads(summary.read_text())["settings"]
        if any(old.get(k) != v for k, v in settings.items()):
            raise ValueError(f"Different sweep settings in {folder}; choose a fresh --data directory")
        print(f"Already complete: {summary}")
        return
    host = ts.ev.host_info()
    if host["available_physical_cores"] < threads:
        raise ValueError(f"This sweep requires {threads} physical cores")
    for binary in (ts.DRIVER, ADAPTER):
        if "OPENMP=1" not in binary.with_suffix(".build.txt").read_text().splitlines():
            raise ValueError(f"Rebuild {binary.name} with OPENMP=1")
    cache = folder.parent / "reference" / spec["input_sha256"] / settings["build"][ts.DRIVER.name]
    truth, ref = reference(cache, archives, spec, source, bodies, min_steps, threads)
    signature = dict(settings, reference_sha256=ref["sha256"])
    manifest = folder / "settings.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        old_host = saved.pop("host")
        if saved != signature:
            raise ValueError(f"Incompatible checkpoint in {folder}; choose a fresh --data root")
        if host["host"] != old_host:
            ts.save(folder / "completed-pairs.json", [])
    ts.save(manifest, dict(signature, host=host["host"]))
    ts.save(folder / "reference.json", ref)

    def measure(output, **config):
        print(f"{output.name} {config}", flush=True)
        return sample(source, bodies, truth, threads, output, **config)

    rows = comparison(folder, name, grid, threads, measure)
    matches = matched_accuracy(rows)
    write_csv(folder / "summary.csv", list(rows[0]), rows)
    write_csv(folder / "matched.csv", list(matches[0]), matches)
    settings.update(host=host, job=os.getenv("SLURM_JOB_ID"), revision=ts.ev.command_text(["git", "rev-parse", "HEAD"]))
    ts.save(summary, dict(settings=settings, reference=ref, configurations=rows, matches=matches))
    print(f"Published: {summary}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    worker = cmds.add_parser("run")
    worker.add_argument("input", choices=BASE_SETTINGS)
    worker.add_argument("--threads", type=int, choices=THREAD_COUNTS, default=4)
    worker.add_argument("--orders", nargs="+", type=int, default=[4, 6])
    for cmd in (worker, cmds.add_parser("summary")):
        cmd.add_argument("--data", type=Path, default=ROOT / "results/exafmm-distribution")
        cmd.add_argument("--smoke", action="store_true", help="use the smaller local verification grid")
    args = parser.parse_args()
    root = args.data.resolve() / "plummer-0.002"
    if args.smoke:
        root = root / "smoke"
    if args.command == "summary":
        writer = None
        for path in sorted(root.glob("*/n*/t*/summary.json")):
            matches = json.loads(path.read_text())["matches"]
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(matches[0]))
                writer.writeheader()
            writer.writerows(matches)
        return
    if len(set(args.orders)) != len(args.orders) or any(p < 2 or p > 16 for p in args.orders):
        parser.error("Specify distinct ExaFMM orders between 2 and 16")
    name = args.input
    fixed, eta = BASE_SETTINGS[name]
    scales, steps = (2, 1, .5, .25), 8192
    if args.smoke:
        name = name.replace("/n4096", "/n256")
        fixed, scales, steps = 1 / 32, (1,), 1024
    folder = root / name / f"t{args.threads}"
    folder.mkdir(parents=True, exist_ok=True)
    archives = sorted((ROOT / "results/timesteps").glob("*"))
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(folder, archives, name, configurations(fixed, eta, scales, args.orders), args.threads, steps)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"ExaFMM sweep failed: {error}")
