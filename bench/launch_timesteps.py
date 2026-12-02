"""Submit only dynamic-timestep jobs. Each input contains all three solvers."""
import argparse
import fcntl
import getpass
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys

import timesteps as ts


def active_jobs():
    lines = subprocess.check_output(["squeue", "--noheader", "--user", getpass.getuser(),
                                     "--format=%i|%j"], text=True).splitlines()
    return {name: job for job, name in (line.strip().split("|", 1) for line in lines)}


def dispatch(args, names, root, active):
    for name in names:
        folder = root / "input" / name
        if (folder / "summary.json").is_file():
            print(f"Complete: input {name}")
            continue
        suffix = hashlib.sha256(os.fsencode(folder)).hexdigest()[:16]
        job_name = f"ts-input-{name.replace('/', '-')}-{suffix}"
        if job_name in active:
            print(f"Already queued: {job_name} ({active[job_name]})")
            continue
        limit = args.time or ("24:00:00" if ts.body_count(name) >= 50000 else "04:00:00")
        cmd = ["sbatch", "--parsable", "--job-name=" + job_name, f"--cpus-per-task={ts.THREADS}",
               "--mem=4G", "--time=" + limit]
        if args.partition:
            cmd.append("--partition=" + args.partition)
        cmd.extend(["bench/timesteps.sbatch", name, "--root", str(root)])
        print(shlex.join(cmd), flush=True)
        if args.dry_run:
            continue
        job = subprocess.check_output(cmd, cwd=ts.ROOT, text=True).strip().split(";")[0]
        if not job.isdigit():
            raise ValueError(f"Unexpected sbatch response: {job}")
        print(f"Submitted input {name}: {job}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("input", "pilot", "table"))
    parser.add_argument("input", nargs="?", metavar="FAMILY/nSIZE")
    parser.add_argument("--dry-run", action="store_true", help="print commands without contacting Slurm")
    parser.add_argument("--data", type=Path, default=ts.ROOT / "results/timesteps")
    parser.add_argument("--time", help="Slurm wall-time limit per job")
    parser.add_argument("--partition")
    args = parser.parse_args(argv)
    catalog = ts.catalog()
    if args.input and args.input not in catalog:
        parser.error("unknown input; use a saved catalog identifier such as pbbs_cube/n4096")
    if args.action == "input" and not args.input:
        parser.error("input requires a catalog identifier")
    if args.action in ("pilot", "table") and args.input:
        parser.error(f"{args.action} takes no input identifier")
    names = ts.PILOT if args.action == "pilot" else catalog
    if args.input:
        names = [args.input]
    for binary in (ts.DRIVER, ts.FORCE):
        info = binary.with_suffix(".build.txt")
        if not os.access(binary, os.X_OK) or not info.is_file() or "OPENMP=1" not in info.read_text().splitlines():
            parser.error("build the two OpenMP targets: make OPENMP=1 build/timestep_bench build/nbody_force")
    root = args.data.resolve() / ts.fingerprint(ts.Design())
    print(f"Results: {root}", flush=True)
    if args.dry_run:
        dispatch(args, names, root, {})
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        dispatch(args, names, root, active_jobs())


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Timestep submission failed: {error}")
